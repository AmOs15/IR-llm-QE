#!/usr/bin/env python3
"""
GPT-OSS-20B Query Expansion with BM25 Search and Evaluation

Expands queries using GPT-OSS-20B LLM to generate similar words,
then performs BM25 search and evaluates results using Recall@K and nDCG@10 metrics.

Key features:
- LLM backend switch: ollama (Mac) / transformers (RTX), see llm_backend.py
- Every expansion is written to results/expansions_<run>.jsonl as it is produced
- --expansions-in replays a JSONL without calling the LLM, or resumes it
  (only missing queries go to the LLM and are appended to the same file)
- Skipped queries are tracked and saved

Usage:
    uv run python src/03_gpt_expand.py --prompt cot_agr
    uv run python src/03_gpt_expand.py --prompt simple --limit 5 --backend ollama
    uv run python src/03_gpt_expand.py --expansions-in results/expansions_<run>.jsonl
    uv run python src/03_gpt_expand.py --prompt cot_agr --backend ollama --seed 42
    uv run python src/03_gpt_expand.py --prompt doc --backend ollama --seed 42   # passage (prompt D)
    uv run python src/03_gpt_expand.py --prompt a_direct --backend ollama --model <tag> ...  # another Ollama model

    # Generation only (no index, no qrels, no pyserini): e.g. on the RTX server
    uv run python src/03_gpt_expand.py --generate-only --dataset miracl-ja-train --sample 500 \
        --prompt simple --backend ollama --seed 42 --reasoning-effort medium
    # ...then search and evaluate the ledger on the Mac
    uv run python src/03_gpt_expand.py --dataset miracl-ja-train --sample 500 --expansions-in <ledger>

Every ledger gets a sidecar <ledger>.meta.json with the generation settings and
the generating machine (Ollama version, model digest, host). A resume with
different settings or on another machine is refused: the same seed gives
different outputs there, so one run must not mix them.

Seeds (--seed): attempt k of every query uses seed*1000+k. Before generating,
the model is unloaded from Ollama so the run starts from an empty prompt cache.
With the same seed, a fresh load and the same query order, Ollama gives the same
outputs (verified 2026-12-08, results/2026-12-08/README.md). A resumed run
(--expansions-in with missing queries) does not reproduce a run from scratch.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from tqdm import tqdm

from llm_backend import (
    BACKEND_CHOICES, OLLAMA_MODEL, REASONING_EFFORTS, TRANSFORMERS_MODEL, LLMBackend, create_backend,
    ollama_model_tag,
)
from prompt import PROMPT_SCHEMAS, PROMPTS
from qe_common import (
    BM25_B, BM25_K1, PROJECT_ROOT, TOP_K,
    add_common_args, dataset_tag, ensure_results_dir, eval_data_from_args, make_run_name,
    open_searcher, print_section, resolve_common_args, run_meta, topic_ids_sha256,
)
from qe_eval import evaluate_and_save, trec_eval_command

# pyserini / Java are not needed for --generate-only (e.g. on the RTX server)
if TYPE_CHECKING:
    from pyserini.search.lucene import LuceneSearcher
from query_expansion import (
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_RETRIES, DEFAULT_TEMPERATURE, VALIDATION_VERSION,
    Expansion, ExpansionWriter, expand_query, load_expansions, load_meta, meta_path,
)


DEFAULT_PROMPT = 'cot_agr'
# Queries in a row whose every attempt was an API error before the run stops. That
# means Ollama is down (crash, restart for an update): without the stop, every
# remaining query would be recorded as failed within seconds.
DEFAULT_MAX_API_FAILURE_STREAK = 5


# ==========================================
# Phase 1: expansion (LLM)
# ==========================================
def needs_generation(qid: str, cached: Dict[str, Expansion], retry_failed: bool) -> bool:
    """A topic goes to the LLM when it is not cached, or failed and --retry-failed is set."""
    return qid not in cached or (retry_failed and not cached[qid].ok)


def all_api_errors(expansion: Expansion) -> bool:
    """Every attempt failed before the model answered (the server, not the output)."""
    return (not expansion.ok and bool(expansion.attempt_log)
            and all(a.get('status') == 'api_error' for a in expansion.attempt_log))


def expand_all(
    topics: Dict[str, str],
    cached: Dict[str, Expansion],
    backend: Optional[LLMBackend],
    prompt_name: str,
    writer: Optional[ExpansionWriter],
    max_retries: int,
    max_new_tokens: int,
    temperature: float,
    seed: Optional[int] = None,
    retry_failed: bool = False,
    reasoning_effort: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    max_api_failure_streak: int = DEFAULT_MAX_API_FAILURE_STREAK,
) -> Dict[str, Expansion]:
    """
    Expand every topic, reusing cached expansions and calling the LLM for the rest.

    A query whose every attempt was an API error is held back from the ledger until
    a later query reaches the model. After max_api_failure_streak such queries in a
    row (0 = never) the run stops without recording them, so a plain resume
    (--expansions-in, no --retry-failed) sends exactly those queries again.

    Args:
        topics: Dictionary of query_id to query text
        cached: Expansions loaded from --expansions-in (may be empty)
        backend: LLM backend (None when everything is cached)
        prompt_name: Key in prompt.PROMPTS
        writer: Where new expansions are appended
        max_retries: Maximum LLM attempts per query
        max_new_tokens: LLM generation budget (reasoning + output)
        temperature: Sampling temperature
        seed: Run seed passed to expand_query (None = no seed)
        retry_failed: Also send cached records with ok=False back to the LLM
        max_api_failure_streak: Stop after this many all-API-error queries in a row

    Returns:
        Dictionary mapping query_id to Expansion
    """
    pending = {qid: q for qid, q in topics.items() if needs_generation(qid, cached, retry_failed)}
    expansions = {qid: cached[qid] for qid in topics if qid in cached and qid not in pending}

    print(f"\nReusing {len(expansions)} cached expansions, expanding {len(pending)} with the LLM...")

    held: List[Expansion] = []
    for query_id, original_query in tqdm(pending.items(), desc="Expanding"):
        expansion = expand_query(
            query_id, original_query, backend, PROMPTS[prompt_name], prompt_name,
            max_retries, max_new_tokens, temperature, seed, reasoning_effort, json_schema)
        expansions[query_id] = expansion
        if max_api_failure_streak > 0 and all_api_errors(expansion):
            held.append(expansion)
            if len(held) >= max_api_failure_streak:
                raise SystemExit(
                    f"✗ {len(held)} queries in a row failed with API errors (is Ollama running?). "
                    f"Last error: {expansion.error}\n  Stopped without recording them. After fixing "
                    f"the server, resume with --expansions-in {writer.path}")
            continue
        for h in held:
            writer.write(h)
        held.clear()
        writer.write(expansion)
    for h in held:
        writer.write(h)

    return expansions


# ==========================================
# Phase 2: search (BM25)
# ==========================================
def search_expanded_queries(
    searcher: "LuceneSearcher",
    expansions: Dict[str, Expansion],
    top_k: int = TOP_K
) -> Tuple[Dict[str, List[Tuple[str, float]]], List[Tuple[str, str, str]]]:
    """
    Perform BM25 search for every successfully expanded query.

    Args:
        searcher: Pyserini LuceneSearcher
        expansions: Dictionary of query_id to Expansion
        top_k: Number of top documents to retrieve

    Returns:
        Tuple of (results dict, skipped queries list)
        - results: {query_id: [(doc_id, score), ...]}
        - skipped: [(query_id, query_text, error_msg), ...]
    """
    results = {}
    skipped_queries = []

    print(f"\nSearching {len(expansions)} queries...")

    for query_id, expansion in tqdm(expansions.items(), desc="Searching"):
        if not expansion.ok:
            # Skip this query
            skipped_queries.append((query_id, expansion.original, expansion.error))
            continue

        try:
            hits = searcher.search(expansion.expanded, k=top_k)
            results[query_id] = [(hit.docid, hit.score) for hit in hits]
        except Exception as e:
            # Unexpected error during search
            skipped_queries.append((query_id, expansion.original, f"Search error: {str(e)}"))

    return results, skipped_queries


# ==========================================
# Output
# ==========================================
def save_skipped_queries(
    skipped_queries: List[Tuple[str, str, str]],
    output_file: Path,
    run_name: str,
    timestamp: str,
    max_retries: int
) -> None:
    """
    Save skipped queries information to JSON file.

    Args:
        skipped_queries: List of (query_id, query_text, error_msg) tuples
        output_file: Path to output JSON file
        run_name: Name of the run
        timestamp: ISO format timestamp
        max_retries: Maximum LLM attempts per query
    """
    skipped_data = {
        'run_name': run_name,
        'timestamp': timestamp,
        'total_skipped': len(skipped_queries),
        'max_retries_per_query': max_retries,
        'skipped_details': [
            {
                'query_id': qid,
                'query_text': qtext,
                'error': error,
            }
            for qid, qtext, error in skipped_queries
        ]
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(skipped_data, f, indent=2, ensure_ascii=False)


def print_skipped_summary(
    num_total: int,
    num_processed: int,
    skipped_queries: List[Tuple[str, str, str]]
) -> None:
    """
    Print skipped queries summary to stdout.

    Args:
        num_total: Total number of queries
        num_processed: Number of queries processed
        skipped_queries: List of skipped query tuples
    """
    num_skipped = len(skipped_queries)

    print_section("Skipped Queries Summary")
    print(f"Total queries: {num_total}")
    print(f"Processed: {num_processed} ({100*num_processed/num_total:.2f}%)")
    print(f"Skipped: {num_skipped} ({100*num_skipped/num_total:.2f}%)")

    if num_skipped > 0:
        skipped_ids = [qid for qid, _, _ in skipped_queries[:20]]  # Show first 20
        if num_skipped <= 20:
            print(f"\nSkipped query IDs: {', '.join(skipped_ids)}")
        else:
            print(f"\nSkipped query IDs (first 20): {', '.join(skipped_ids)}, ...")


# ==========================================
# Main
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument(
        '--backend', choices=BACKEND_CHOICES, default='auto',
        help="LLM backend (default: auto = CUDA -> transformers, else ollama)")
    parser.add_argument(
        '--prompt', choices=sorted(PROMPTS), default=None,
        help=f"System prompt for expansion (default: {DEFAULT_PROMPT}, or the one in --expansions-in)")
    parser.add_argument(
        '--model', default=None,
        help=f"Ollama model tag (default: {OLLAMA_MODEL}). The transformers backend only runs "
             f"{TRANSFORMERS_MODEL} and refuses any other value. A replay takes the model from the "
             "ledger's .meta.json")
    parser.add_argument(
        '--max-retries', type=int, default=DEFAULT_MAX_RETRIES,
        help=f"Maximum LLM attempts per query (default: {DEFAULT_MAX_RETRIES})")
    parser.add_argument(
        '--max-new-tokens', type=int, default=DEFAULT_MAX_NEW_TOKENS,
        help=f"LLM generation budget incl. reasoning (default: {DEFAULT_MAX_NEW_TOKENS})")
    parser.add_argument(
        '--temperature', type=float, default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature, 0 = greedy (default: {DEFAULT_TEMPERATURE}, as in the 2025 runs)")
    parser.add_argument(
        '--seed', type=int, default=None,
        help="Run seed; attempt k uses seed*1000+k (default: none, as in the 11/19 run)")
    parser.add_argument(
        '--reasoning-effort', choices=REASONING_EFFORTS, default=None,
        help="gpt-oss reasoning level, fixed for every prompt in a comparison "
             "(default: not sent = the model's default, as in E1)")
    parser.add_argument(
        '--json-schema', action='store_true',
        help="Constrain the final answer to the prompt's schema in prompt.PROMPT_SCHEMAS")
    parser.add_argument(
        '--generate-only', action='store_true',
        help="Only write the ledger: no index, qrels, search or evaluation (no pyserini / Java needed)")
    parser.add_argument(
        '--retry-failed', action='store_true',
        help="With --expansions-in, also regenerate cached queries that failed every attempt "
             "(e.g. after Ollama went down mid-run). Off by default so a finished ledger replays as is")
    parser.add_argument(
        '--max-api-failure-streak', type=int, default=DEFAULT_MAX_API_FAILURE_STREAK,
        help="Stop after this many queries in a row whose every attempt was an API error "
             f"(Ollama down), without recording them (default: {DEFAULT_MAX_API_FAILURE_STREAK}, 0 = never)")
    parser.add_argument(
        '--no-unload', action='store_true',
        help="Do not unload the model before generating (breaks run-level reproducibility)")
    parser.add_argument(
        '--k1', type=float, default=BM25_K1,
        help=f"BM25 k1 (default: {BM25_K1}, the official MIRACL setting)")
    parser.add_argument(
        '--b', type=float, default=BM25_B,
        help=f"BM25 b (default: {BM25_B}, the official MIRACL setting)")
    parser.add_argument(
        '--expansions-in', type=Path, default=None,
        help="Reuse expansions from this JSONL; missing queries are expanded and appended to it")
    return parser.parse_args()


def resolve_prompt(requested: Optional[str], cached: Dict[str, Expansion]) -> str:
    """Pick the prompt, refusing to mix prompts within one expansions file."""
    cached_prompts = {e.prompt for e in cached.values()}
    if len(cached_prompts) > 1:
        raise SystemExit(f"✗ --expansions-in mixes prompts: {sorted(cached_prompts)}")
    if cached_prompts:
        (cached_prompt,) = cached_prompts
        if requested is not None and requested != cached_prompt:
            raise SystemExit(f"✗ --prompt {requested} does not match --expansions-in ({cached_prompt})")
        return cached_prompt
    return requested or DEFAULT_PROMPT


def server_host(backend_info: Dict[str, Any]) -> Optional[str]:
    """The machine that runs the model: the Ollama server, or this host for local runs."""
    base_url = backend_info.get('base_url')
    host = urlparse(base_url).hostname if base_url else None
    if host in (None, 'localhost', '127.0.0.1', '::1'):
        return backend_info.get('client_host')
    return host


def generation_settings(args, prompt_name: str, seed: Optional[int], json_schema,
                        backend_info: Dict[str, Any]) -> Dict[str, Any]:
    """Everything that changes what the LLM outputs. Must match to resume a ledger."""
    return {
        'prompt': prompt_name,
        'prompt_sha256': hashlib.sha256(PROMPTS[prompt_name].encode('utf-8')).hexdigest()[:16],
        'json_schema_sha256': None if json_schema is None else
            hashlib.sha256(json.dumps(json_schema, sort_keys=True).encode('utf-8')).hexdigest()[:16],
        'temperature': args.temperature,
        'max_new_tokens': args.max_new_tokens,
        'max_retries': args.max_retries,
        'reasoning_effort': args.reasoning_effort,
        'seed': seed,
        'attempt_seed_rule': None if seed is None else 'seed*1000+attempt',
        # Which attempts count as failures (and get retried) depends on the parse /
        # contamination rules: a ledger must not mix records validated differently.
        # Absent in meta written before 2026-12-19's contamination checks (version 1)
        'validation_version': VALIDATION_VERSION,
        'backend': backend_info.get('backend'),
        'model': backend_info.get('model'),
        'model_digest': backend_info.get('model_digest'),
        'ollama_version': backend_info.get('ollama_version'),
        'server_host': server_host(backend_info),
    }


def topic_set(args, topics: Dict[str, str]) -> Dict[str, Any]:
    """Which topics the ledger is for (--limit may grow on resume; the rest must match)."""
    return {'dataset': args.dataset, 'sample': args.sample,
            'sample_seed': args.sample_seed if args.sample is not None else None}


# Filled by a quick HTTP probe that may fail for a moment: None there means "unknown"
PROBED_SETTINGS = ('model_digest', 'ollama_version')


def check_resume(meta: Optional[Dict[str, Any]], settings: Dict[str, Any], topics_info: Dict[str, Any]) -> None:
    """Refuse to append to a ledger made with other settings, topics or on another machine."""
    if meta is None:
        print("⚠ The ledger has no .meta.json (made before 2026-12-19): settings cannot be checked")
        return
    diffs = [f"{k}: ledger={meta['topics'].get(k)!r}, now={v!r}"
             for k, v in topics_info.items() if meta['topics'].get(k) != v]
    old = meta.get('generation')
    if old is None:
        print("⚠ The ledger has records with unknown settings (made before 2026-12-19): "
              "generation settings cannot be checked")
    else:
        diffs += [f"{k}: ledger={old.get(k)!r}, now={v!r}" for k, v in settings.items()
                  if old.get(k) != v and not (k in PROBED_SETTINGS and None in (old.get(k), v))]
    if diffs:
        raise SystemExit("✗ Cannot resume this ledger: it was generated differently\n  "
                         + "\n  ".join(diffs) + "\n  Start a new ledger instead")


def write_meta(ledger: Path, meta: Dict[str, Any]) -> None:
    meta_path(ledger).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')


def resolve_seed(requested: Optional[int], cached: Dict[str, Expansion]) -> Optional[int]:
    """Pick the run seed, refusing to mix seeds within one expansions file."""
    if not cached:
        return requested
    cached_seeds = {e.seed for e in cached.values()}
    if len(cached_seeds) > 1:
        raise SystemExit(f"✗ --expansions-in mixes seeds: {sorted(cached_seeds, key=str)}")
    (cached_seed,) = cached_seeds
    if requested is not None and requested != cached_seed:
        raise SystemExit(f"✗ --seed {requested} does not match --expansions-in (seed {cached_seed})")
    return cached_seed


def main():
    """Main function to run LLM-based query expansion, search, and evaluation."""
    args = parse_args()
    dataset = resolve_common_args(args)

    print("=" * 60)
    print("LLM Query Expansion" + ("" if args.generate_only else " with BM25 Search"))
    print("=" * 60)

    results_dir = ensure_results_dir(args.results_dir)

    print_section("Loading Data")
    topics, qrels = eval_data_from_args(args, need_qrels=not args.generate_only)

    cached = {}
    if args.expansions_in is not None:
        cached = load_expansions(args.expansions_in)
        print(f"✓ Loaded {len(cached)} expansions from {args.expansions_in}")
    prompt_name = resolve_prompt(args.prompt, cached)
    # The ledger's seed wins: replays and resumes are named and recorded with it
    seed = resolve_seed(args.seed, cached)
    needs_llm = any(needs_generation(qid, cached, args.retry_failed) for qid in topics)
    json_schema = None
    if args.json_schema:
        if prompt_name not in PROMPT_SCHEMAS:
            raise SystemExit(f"✗ --json-schema: prompt.PROMPT_SCHEMAS has no schema for '{prompt_name}'")
        json_schema = PROMPT_SCHEMAS[prompt_name]
    if args.generate_only and not needs_llm:
        raise SystemExit("✗ --generate-only: every query is already in the ledger (nothing to generate)")

    # Resolve the backend first: it is part of the run name
    print_section("Initializing LLM")
    backend = None
    if needs_llm:
        backend = create_backend(args.backend, args.model)
        backend_name = backend.name
        # Check here, before any .meta.json is written (transformers would only fail at the first query)
        if backend_name != 'ollama' and (args.reasoning_effort is not None or args.json_schema):
            raise SystemExit("✗ --reasoning-effort and --json-schema need --backend ollama "
                             f"(resolved backend: {backend_name}). On the RTX server pass --backend ollama")
        backend_info = backend.describe()
    else:
        cached_backends = sorted({cached[qid].backend for qid in topics})
        backend_name = "+".join(cached_backends)
        backend_info = {'backend': backend_name, 'model': None, 'replayed': True}
        print(f"All queries are cached: replaying without the LLM (backend: {backend_name})")

    seed_tag = "" if seed is None else f"_seed{seed}"
    run_name, timestamp = make_run_name(
        f"gpt_expand_{dataset_tag(args)}{prompt_name}_{backend_name}{seed_tag}", args.run_name)
    expansions_file = args.expansions_in or results_dir / f"expansions_{run_name}.jsonl"
    # ExpansionWriter appends: a fixed --run-name would silently add a second run's
    # records to an old ledger. Appending is only allowed through --expansions-in.
    if args.expansions_in is None and expansions_file.exists():
        raise SystemExit(f"✗ {expansions_file} already exists. Pass it via --expansions-in to "
                         f"resume or replay it, or choose another --run-name")

    meta = load_meta(expansions_file) if args.expansions_in else None
    if not needs_llm and meta and meta.get('generation'):
        backend_info['model'] = meta['generation'].get('model')
    # A replay never calls the LLM, so --model is only a claim about the ledger: refuse a
    # wrong one rather than record it (a resume is checked by check_resume instead)
    if (not needs_llm and args.model is not None
            and backend_info.get('model') not in (None, args.model, ollama_model_tag(args.model))):
        raise SystemExit(f"✗ --model {args.model} does not match the ledger's model "
                         f"({backend_info['model']}, from its .meta.json)")
    topics_info = topic_set(args, topics)
    settings = None
    if needs_llm:
        settings = generation_settings(args, prompt_name, seed, json_schema, backend_info)
        # A meta without records (crash before the first query) is checked too
        if cached or meta is not None:
            check_resume(meta, settings, topics_info)
        if meta is None:
            # Records made before .meta.json existed have unknown settings: do not
            # claim today's settings for them (generation stays null)
            meta = {'generation': None if cached else settings, 'topics': topics_info,
                    'legacy_records': len(cached), 'sessions': []}
        meta['sessions'].append({
            'started': timestamp.isoformat(), 'finished': None, 'generation': settings,
            'client_host': backend_info.get('client_host'), 'base_url': backend_info.get('base_url'),
            'topics': len(topics), 'topic_ids_sha256': topic_ids_sha256(topics),
            'limit': args.limit, 'retry_failed': args.retry_failed,
            'unloaded_before_generation': not args.no_unload,
        })
        # Written before the long loop, so a crash still leaves the settings next to the ledger
        write_meta(expansions_file, meta)

    print(f"\nRun name: {run_name}")
    print(f"Timestamp: {timestamp.isoformat()}")
    print(f"Model: {backend_info.get('model')}")
    print(f"Prompt: {prompt_name}")
    print(f"Max retries per query: {args.max_retries}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Seed: {seed}")
    print(f"Reasoning effort: {args.reasoning_effort or 'model default'}")
    print(f"JSON schema: {'yes' if json_schema else 'no'}")
    print(f"Dataset: {dataset.name}" + (f" (--sample {args.sample}, seed {args.sample_seed})" if args.sample is not None else ""))
    if not args.generate_only:
        print(f"BM25: k1={args.k1}, b={args.b}")
    print(f"Expansions: {expansions_file}")

    searcher = None
    if not args.generate_only:
        print_section("Initializing BM25 Searcher")
        searcher = open_searcher(args.index, k1=args.k1, b=args.b)

    if needs_llm:
        if cached and seed is not None:
            print("⚠ Resuming a seeded run: the new outputs will differ from a run from scratch")
        if args.no_unload:
            print("⚠ --no-unload: the prompt cache keeps earlier requests; outputs are not reproducible")
        else:
            print_section("Reloading the Model")
            backend.unload()

    print_section("Expanding Queries")
    with ExpansionWriter(expansions_file) as writer:
        expansions = expand_all(
            topics, cached, backend, prompt_name, writer,
            args.max_retries, args.max_new_tokens, args.temperature, seed, args.retry_failed,
            args.reasoning_effort, json_schema, args.max_api_failure_streak)

    if needs_llm:
        session = meta['sessions'][-1]
        session['finished'] = datetime.now().isoformat()
        # The Ollama app can update itself (and restart the server) during a long run:
        # outputs before and after would not come from the same build
        after = backend.describe()
        changed = {k: {'start': settings.get(k), 'end': after.get(k)} for k in PROBED_SETTINGS
                   if None not in (settings.get(k), after.get(k)) and settings.get(k) != after.get(k)}
        session['changed_during_session'] = changed or None
        if changed:
            print(f"⚠ The server changed during generation: {changed}. "
                  "Records before and after come from different builds")
        write_meta(expansions_file, meta)

    if args.generate_only:
        n_ok = sum(1 for qid in topics if expansions[qid].ok)
        print_section("Generation Complete")
        print(f"  Expanded: {n_ok}/{len(topics)} queries (failed every attempt: {len(topics) - n_ok})")
        print(f"  Ledger  : {expansions_file}")
        print(f"  Meta    : {meta_path(expansions_file)}")
        print("\nSearch and evaluate it where the index is (same --dataset / --sample):")
        print(f"  uv run python src/03_gpt_expand.py --dataset {args.dataset}"
              + (f" --sample {args.sample} --sample-seed {args.sample_seed}" if args.sample is not None else "")
              + f" --expansions-in {expansions_file}")
        return 0

    print_section("Searching")
    results, skipped_queries = search_expanded_queries(searcher, expansions, top_k=TOP_K)

    print(f"\n✓ Search completed")
    print(f"  Retrieved top-{TOP_K} documents for {len(results)} queries")
    print(f"  Skipped {len(skipped_queries)} queries")

    print_skipped_summary(len(topics), len(results), skipped_queries)

    skipped_file = None
    if len(skipped_queries) > 0:
        print_section("Saving Skipped Queries")
        skipped_file = results_dir / f"skipped_{run_name}.json"
        print(f"Saving skipped queries to {skipped_file}...")
        save_skipped_queries(skipped_queries, skipped_file, run_name, timestamp.isoformat(), args.max_retries)
        print(f"✓ Skipped queries saved")

    print_section("Saving and Evaluating Results")
    files = evaluate_and_save(
        results, qrels, results_dir, run_name, timestamp.isoformat(),
        parameters={'bm25_k1': args.k1, 'bm25_b': args.b, 'top_k': TOP_K},
        model=backend_info.get('model'),
        query_expansion=prompt_name,
        max_retries=args.max_retries if needs_llm else ((meta or {}).get('generation') or {}).get('max_retries'),
        num_queries_total=len(topics),
        num_queries_processed=len(results),
        num_queries_skipped=len(skipped_queries),
        skipped_queries=[qid for qid, _, _ in skipped_queries],
        expansions_file=str(expansions_file),
        environment={
            **run_meta(args),
            **backend_info,
            'prompt': prompt_name,
            # Generation settings: this run's when it generated, else the ledger's
            # .meta.json. Older ledgers have no meta: then null, not today's CLI values
            **{k: v for k, v in (settings or (meta or {}).get('generation')
                                 or {'prompt_sha256': None, 'temperature': None,
                                     'max_new_tokens': None, 'max_retries': None}).items()
               if k not in ('prompt', 'backend', 'model')},
            'seed': seed,
            'attempt_seed_rule': None if seed is None else 'seed*1000+attempt',
            'topic_ids_sha256': topic_ids_sha256(topics),
            'retry_failed': bool(needs_llm and args.retry_failed),
            'unloaded_before_generation': bool(needs_llm and not args.no_unload),
            'resumed': bool(needs_llm and cached),
        },
    )
    files['expansions'] = expansions_file
    if skipped_file is not None:
        files['skipped'] = skipped_file

    print_section("Files Saved")
    for kind, path in files.items():
        print(f"  {kind:10s}: {path}")

    print("\nOfficial evaluation (run from project root):")
    print(f"  {trec_eval_command(files['trec'], dataset.qrels, PROJECT_ROOT)}")

    print_section("GPT Query Expansion Run Complete!")
    return 0


if __name__ == "__main__":
    exit(main())
