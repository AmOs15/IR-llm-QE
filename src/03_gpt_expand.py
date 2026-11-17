#!/usr/bin/env python3
"""
GPT-OSS-20B Query Expansion with BM25 Search and Evaluation

Expands queries using GPT-OSS-20B LLM to generate similar words,
then performs BM25 search and evaluates results using Recall@K and nDCG@10 metrics.

Key features:
- LLM backend switch: ollama (Mac) / transformers (RTX), see llm_backend.py
- Retry mechanism (--max-retries) for LLM failures
- Skipped queries are tracked and saved
- Results saved with timestamps

Usage:
    uv run python src/03_gpt_expand.py --prompt cot_agr
    uv run python src/03_gpt_expand.py --prompt simple --limit 5 --backend ollama
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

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
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_RETRIES, GREEDY_TEMPERATURE, expand_query,
)


# ==========================================
# Search
# ==========================================
def search_queries_with_llm(
    searcher: LuceneSearcher,
    topics: Dict[str, str],
    backend: LLMBackend,
    system_prompt: str,
    max_retries: int,
    max_new_tokens: int,
    top_k: int = TOP_K
) -> Tuple[Dict[str, List[Tuple[str, float]]], List[Tuple[str, str, str]]]:
    """
    Perform BM25 search for all queries with LLM expansion.

    Args:
        searcher: Pyserini LuceneSearcher
        topics: Dictionary of query_id to query text
        backend: LLM backend
        system_prompt: System prompt text
        max_retries: Maximum LLM attempts per query
        max_new_tokens: LLM generation budget (reasoning + output)
        top_k: Number of top documents to retrieve

    Returns:
        Tuple of (results dict, skipped queries list)
        - results: {query_id: [(doc_id, score), ...]}
        - skipped: [(query_id, query_text, error_msg), ...]
    """
    results = {}
    skipped_queries = []

    print(f"\nExpanding and searching {len(topics)} queries...")

    for query_id, original_query in tqdm(topics.items(), desc="Processing"):
        expansion = expand_query(
            query_id, original_query, backend, system_prompt, max_retries, max_new_tokens)

        if not expansion.ok:
            # Skip this query
            skipped_queries.append((query_id, original_query, expansion.error))
            continue

        try:
            hits = searcher.search(expansion.expanded, k=top_k)
            results[query_id] = [(hit.docid, hit.score) for hit in hits]
        except Exception as e:
            # Unexpected error during search
            skipped_queries.append((query_id, original_query, f"Search error: {str(e)}"))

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
        '--prompt', choices=sorted(PROMPTS), default='cot_agr',
        help="System prompt for expansion (default: cot_agr)")
    parser.add_argument(
        '--max-retries', type=int, default=DEFAULT_MAX_RETRIES,
        help=f"Maximum LLM attempts per query (default: {DEFAULT_MAX_RETRIES})")
    parser.add_argument(
        '--max-new-tokens', type=int, default=DEFAULT_MAX_NEW_TOKENS,
        help=f"LLM generation budget incl. reasoning (default: {DEFAULT_MAX_NEW_TOKENS})")
    return parser.parse_args()


def main():
    """Main function to run LLM-based query expansion, search, and evaluation."""
    args = parse_args()
    system_prompt = PROMPTS[args.prompt]

    print("=" * 60)
    print("GPT-OSS-20B Query Expansion with BM25 Search")
    print("=" * 60)

    # Resolve the backend first: it is part of the run name
    print_section("Initializing LLM")
    backend = create_backend(args.backend)

    run_name, timestamp = make_run_name(f"gpt_expand_{args.prompt}_{backend.name}", args.run_name)
    results_dir = ensure_results_dir()

    print(f"\nRun name: {run_name}")
    print(f"Timestamp: {timestamp.isoformat()}")
    print(f"Model: {backend.model}")
    print(f"Prompt: {args.prompt}")
    print(f"Max retries per query: {args.max_retries}")
    print(f"Max new tokens: {args.max_new_tokens}")

    print_section("Loading Data")
    topics, qrels = load_eval_data(args.limit)

    print_section("Initializing BM25 Searcher")
    searcher = open_searcher(args.index)

    print_section("Expanding Queries and Searching")
    results, skipped_queries = search_queries_with_llm(
        searcher, topics, backend, system_prompt, args.max_retries, args.max_new_tokens, top_k=TOP_K)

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
        parameters={'bm25_k1': BM25_K1, 'bm25_b': BM25_B, 'top_k': TOP_K},
        model=backend.model,
        query_expansion=args.prompt,
        max_retries=args.max_retries,
        num_queries_total=len(topics),
        num_queries_processed=len(results),
        num_queries_skipped=len(skipped_queries),
        skipped_queries=[qid for qid, _, _ in skipped_queries],
        environment={
            **run_meta(args),
            **backend.describe(),
            'prompt': args.prompt,
            'temperature': GREEDY_TEMPERATURE,
            'max_new_tokens': args.max_new_tokens,
            'max_retries': args.max_retries,
        },
    )
    if skipped_file is not None:
        files['skipped'] = skipped_file

    print_section("Files Saved")
    for kind, path in files.items():
        print(f"  {kind:7s}: {path}")

    print("\nOfficial evaluation (run from project root):")
    print(f"  {trec_eval_command(files['trec'].relative_to(PROJECT_ROOT), QRELS_FILE.relative_to(PROJECT_ROOT))}")

    print_section("GPT Query Expansion Run Complete!")
    return 0


if __name__ == "__main__":
    exit(main())
