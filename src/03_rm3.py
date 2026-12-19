#!/usr/bin/env python3
"""
RM3 Pseudo-Relevance Feedback Search and Evaluation for MIRACL Japanese

Performs BM25 search with RM3 query expansion on dev queries,
then evaluates the results using Recall@K and nDCG@10 metrics.

RM3 (Relevance Model 3) uses pseudo-relevance feedback to expand queries
by extracting terms from top-ranked documents and interpolating them
with the original query. Requires an index built with docvectors.

Results are saved with timestamps to enable multiple runs.

Usage:
    uv run python src/03_rm3.py
    uv run python src/03_rm3.py --limit 20
"""

import argparse

from qe_common import (
    BM25_B, BM25_K1, PROJECT_ROOT, TOP_K,
    add_common_args, dataset_tag, ensure_results_dir, eval_data_from_args, make_run_name,
    open_searcher, print_section, resolve_common_args, run_meta, search_queries,
)
from qe_eval import evaluate_and_save, trec_eval_command


# RM3 parameters (standard conservative settings)
RM3_FB_DOCS = 10              # Number of feedback documents
RM3_FB_TERMS = 10             # Number of expansion terms
RM3_ORIGINAL_QUERY_WEIGHT = 0.5  # Interpolation coefficient (0.0-1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    return parser.parse_args()


def main():
    """Main function to run RM3 query expansion search and evaluation."""
    args = parse_args()
    dataset = resolve_common_args(args)

    print("=" * 60)
    print("RM3 Pseudo-Relevance Feedback Search and Evaluation")
    print("=" * 60)

    run_name, timestamp = make_run_name(f"{dataset_tag(args)}rm3", args.run_name)
    results_dir = ensure_results_dir(args.results_dir)

    print(f"\nRun name: {run_name}")
    print(f"Timestamp: {timestamp.isoformat()}")
    print(f"Query expansion: RM3 (Relevance Model 3)")

    print_section("Loading Data")
    topics, qrels = eval_data_from_args(args)

    print_section("Initializing BM25 Searcher with RM3")
    searcher = open_searcher(args.index)
    searcher.set_rm3(
        fb_terms=RM3_FB_TERMS,
        fb_docs=RM3_FB_DOCS,
        original_query_weight=RM3_ORIGINAL_QUERY_WEIGHT
    )
    print(f"  RM3 parameters: fb_docs={RM3_FB_DOCS}, fb_terms={RM3_FB_TERMS}, original_query_weight={RM3_ORIGINAL_QUERY_WEIGHT}")

    print_section("Performing Search with RM3 Query Expansion")
    results = search_queries(searcher, topics, top_k=TOP_K)

    print(f"✓ Search completed")
    print(f"  Retrieved top-{TOP_K} documents for {len(results)} queries")

    print_section("Saving and Evaluating Results")
    files = evaluate_and_save(
        results, qrels, results_dir, run_name, timestamp.isoformat(),
        parameters={
            'bm25_k1': BM25_K1,
            'bm25_b': BM25_B,
            'top_k': TOP_K,
            'rm3_fb_docs': RM3_FB_DOCS,
            'rm3_fb_terms': RM3_FB_TERMS,
            'rm3_original_query_weight': RM3_ORIGINAL_QUERY_WEIGHT,
        },
        query_expansion='rm3',
        num_queries=len(topics),
        environment=run_meta(args),
    )

    print_section("Files Saved")
    for kind, path in files.items():
        print(f"  {kind:5s}: {path}")

    print("\nOfficial evaluation (run from project root):")
    print(f"  {trec_eval_command(files['trec'], dataset.qrels, PROJECT_ROOT)}")

    print_section("RM3 Query Expansion Run Complete!")
    return 0


if __name__ == "__main__":
    exit(main())
