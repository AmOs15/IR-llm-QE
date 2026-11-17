#!/usr/bin/env python3
"""
Baseline Search and Evaluation for MIRACL Japanese

Performs BM25 search on dev queries without any query modification,
then evaluates the results using Recall@K and nDCG@10 metrics.

Results are saved with timestamps to enable multiple runs.

Usage:
    uv run python src/03_baseline.py              # all 860 queries
    uv run python src/03_baseline.py --limit 20   # smoke test
"""

import argparse

from qe_common import (
    BM25_B, BM25_K1, PROJECT_ROOT, QRELS_FILE, TOP_K,
    add_common_args, ensure_results_dir, load_eval_data, make_run_name,
    open_searcher, print_section, run_meta, search_queries,
)
from qe_eval import evaluate_and_save, trec_eval_command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    return parser.parse_args()


def main():
    """Main function to run baseline search and evaluation."""
    args = parse_args()

    print("=" * 60)
    print("Baseline Search and Evaluation")
    print("=" * 60)

    run_name, timestamp = make_run_name("baseline", args.run_name)
    results_dir = ensure_results_dir()

    print(f"\nRun name: {run_name}")
    print(f"Timestamp: {timestamp.isoformat()}")

    print_section("Loading Data")
    topics, qrels = load_eval_data(args.limit)

    print_section("Initializing BM25 Searcher")
    searcher = open_searcher(args.index)

    print_section("Performing Search")
    results = search_queries(searcher, topics, top_k=TOP_K)

    print(f"✓ Search completed")
    print(f"  Retrieved top-{TOP_K} documents for {len(results)} queries")

    print_section("Saving and Evaluating Results")
    files = evaluate_and_save(
        results, qrels, results_dir, run_name, timestamp.isoformat(),
        parameters={'bm25_k1': BM25_K1, 'bm25_b': BM25_B, 'top_k': TOP_K},
        query_expansion='none',
        num_queries=len(topics),
        environment=run_meta(args),
    )

    print_section("Files Saved")
    for kind, path in files.items():
        print(f"  {kind:5s}: {path}")

    print("\nOfficial evaluation (run from project root):")
    print(f"  {trec_eval_command(files['trec'].relative_to(PROJECT_ROOT), QRELS_FILE.relative_to(PROJECT_ROOT))}")

    print_section("Baseline Run Complete!")
    return 0


if __name__ == "__main__":
    exit(main())
