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

Seeds (--seed): attempt k of every query uses seed*1000+k. Before generating,
the model is unloaded from Ollama so the run starts from an empty prompt cache.
With the same seed, a fresh load and the same query order, Ollama gives the same
outputs (verified 2026-12-08, results/2026-12-08/README.md). A resumed run
(--expansions-in with missing queries) does not reproduce a run from scratch.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pyserini.search.lucene import LuceneSearcher
from tqdm import tqdm

from llm_backend import BACKEND_CHOICES, LLMBackend, create_backend
from prompt import PROMPTS
from qe_common import (
    BM25_B, BM25_K1, PROJECT_ROOT, QRELS_FILE, TOP_K,
    add_common_args, ensure_results_dir, load_eval_data, make_run_name,
    open_searcher, print_section, run_meta,
)
from qe_eval import evaluate_and_save, trec_eval_command
from query_expansion import (
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_RETRIES, DEFAULT_TEMPERATURE,
    Expansion, ExpansionWriter, expand_query, load_expansions,
)


DEFAULT_PROMPT = 'cot_agr'


# ==========================================
# Phase 1: expansion (LLM)
# ==========================================
def needs_generation(qid: str, cached: Dict[str, Expansion], retry_failed: bool) -> bool:
    """A topic goes to the LLM when it is not cached, or failed and --retry-failed is set."""
    return qid not in cached or (retry_failed and not cached[qid].ok)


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
    retry_failed: bool = False
) -> Dict[str, Expansion]:
    """
    Expand every topic, reusing cached expansions and calling the LLM for the rest.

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

    Returns:
        Dictionary mapping query_id to Expansion
    """
    pending = {qid: q for qid, q in topics.items() if needs_generation(qid, cached, retry_failed)}
    expansions = {qid: cached[qid] for qid in topics if qid in cached and qid not in pending}

    print(f"\nReusing {len(expansions)} cached expansions, expanding {len(pending)} with the LLM...")

    for query_id, original_query in tqdm(pending.items(), desc="Expanding"):
        expansion = expand_query(
            query_id, original_query, backend, PROMPTS[prompt_name], prompt_name,
            max_retries, max_new_tokens, temperature, seed)
        writer.write(expansion)
        expansions[query_id] = expansion

    return expansions


# ==========================================
# Phase 2: search (BM25)
# ==========================================
def search_expanded_queries(
    searcher: LuceneSearcher,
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
        '--retry-failed', action='store_true',
        help="With --expansions-in, also regenerate cached queries that failed every attempt "
             "(e.g. after Ollama went down mid-run). Off by default so a finished ledger replays as is")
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

    print("=" * 60)
    print("GPT-OSS-20B Query Expansion with BM25 Search")
    print("=" * 60)

    results_dir = ensure_results_dir(args.results_dir)

    print_section("Loading Data")
    topics, qrels = load_eval_data(args.limit)

    cached = {}
    if args.expansions_in is not None:
        cached = load_expansions(args.expansions_in)
        print(f"✓ Loaded {len(cached)} expansions from {args.expansions_in}")
    prompt_name = resolve_prompt(args.prompt, cached)
    # The ledger's seed wins: replays and resumes are named and recorded with it
    seed = resolve_seed(args.seed, cached)
    needs_llm = any(needs_generation(qid, cached, args.retry_failed) for qid in topics)

    # Resolve the backend first: it is part of the run name
    print_section("Initializing LLM")
    backend = None
    if needs_llm:
        backend = create_backend(args.backend)
        backend_name = backend.name
        backend_info = backend.describe()
    else:
        cached_backends = sorted({cached[qid].backend for qid in topics})
        backend_name = "+".join(cached_backends)
        backend_info = {'backend': backend_name, 'model': None, 'replayed': True}
        print(f"All queries are cached: replaying without the LLM (backend: {backend_name})")

    seed_tag = "" if seed is None else f"_seed{seed}"
    run_name, timestamp = make_run_name(f"gpt_expand_{prompt_name}_{backend_name}{seed_tag}", args.run_name)
    expansions_file = args.expansions_in or results_dir / f"expansions_{run_name}.jsonl"

    print(f"\nRun name: {run_name}")
    print(f"Timestamp: {timestamp.isoformat()}")
    print(f"Model: {backend_info.get('model')}")
    print(f"Prompt: {prompt_name}")
    print(f"Max retries per query: {args.max_retries}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Seed: {seed}")
    print(f"BM25: k1={args.k1}, b={args.b}")
    print(f"Expansions: {expansions_file}")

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
            args.max_retries, args.max_new_tokens, args.temperature, seed, args.retry_failed)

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
        max_retries=args.max_retries if needs_llm else None,
        num_queries_total=len(topics),
        num_queries_processed=len(results),
        num_queries_skipped=len(skipped_queries),
        skipped_queries=[qid for qid, _, _ in skipped_queries],
        expansions_file=str(expansions_file),
        environment={
            **run_meta(args),
            **backend_info,
            'prompt': prompt_name,
            # On a replay the ledger does not record these, and today's CLI values
            # and prompt text may differ from the ones that produced it: leave them null
            **({'prompt_sha256': hashlib.sha256(PROMPTS[prompt_name].encode('utf-8')).hexdigest()[:16],
                'temperature': args.temperature,
                'max_new_tokens': args.max_new_tokens,
                'max_retries': args.max_retries}
               if needs_llm else
               {'prompt_sha256': None, 'temperature': None, 'max_new_tokens': None, 'max_retries': None}),
            'seed': seed,
            'attempt_seed_rule': None if seed is None else 'seed*1000+attempt',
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
    print(f"  {trec_eval_command(files['trec'], QRELS_FILE, PROJECT_ROOT)}")

    print_section("GPT Query Expansion Run Complete!")
    return 0


if __name__ == "__main__":
    exit(main())
