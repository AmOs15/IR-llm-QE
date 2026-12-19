"""
Evaluation metrics and TREC run output shared by the 03_* experiment scripts.
"""

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple


# BM25 scores reported in the MIRACL paper (reference only)
OFFICIAL_MIRACL_BM25_JA = {
    'recall_100': 0.8048,
    'ndcg_10': 0.3689,
}

# BM25 (k1=0.9, b=0.4) measured with the prebuilt index (trec_eval -c, 860 queries);
# all diffs are taken against this. Same values as the MIRACL paper.
# The 2025 runs used k1=1.2, b=0.75: recall_10 0.4055, recall_100 0.7501, ndcg_10 0.2934.
MEASURED_BASELINE = {
    'recall_10': 0.4928,
    'recall_100': 0.8048,
    'ndcg_10': 0.3689,
}


def save_trec_results(
    results: Dict[str, List[Tuple[str, float]]],
    output_file: Path,
    run_name: str
) -> None:
    """
    Save search results in TREC format.

    Format: query_id Q0 doc_id rank score run_name

    Args:
        results: Dictionary of query_id to list of (doc_id, score) tuples
        output_file: Path to output file
        run_name: Name of the run
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        for query_id, doc_scores in sorted(results.items()):
            for rank, (doc_id, score) in enumerate(doc_scores, start=1):
                f.write(f"{query_id}\tQ0\t{doc_id}\t{rank}\t{score}\t{run_name}\n")


def calculate_recall_at_k(
    results: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
    k: int
) -> float:
    """
    Calculate Recall@K metric.

    Args:
        results: Dictionary of query_id to list of (doc_id, score) tuples
        qrels: Dictionary of query_id to dict of doc_id to relevance
        k: Cutoff position

    Returns:
        Recall@K score (macro-averaged across queries)
    """
    recall_scores = []

    for query_id, doc_scores in results.items():
        # Get relevant documents for this query
        relevant_docs = qrels.get(query_id, {})
        if not relevant_docs:
            continue

        # Get top-k retrieved documents
        retrieved_docs = set(doc_id for doc_id, _ in doc_scores[:k])

        # Count how many relevant documents were retrieved
        relevant_retrieved = sum(
            1 for doc_id in relevant_docs
            if doc_id in retrieved_docs and relevant_docs[doc_id] > 0
        )

        # Calculate recall for this query
        num_relevant = sum(1 for rel in relevant_docs.values() if rel > 0)
        if num_relevant > 0:
            recall = relevant_retrieved / num_relevant
            recall_scores.append(recall)

    # Return macro-averaged recall
    return sum(recall_scores) / len(recall_scores) if recall_scores else 0.0


def calculate_ndcg_at_k(
    results: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
    k: int
) -> float:
    """
    Calculate nDCG@K (Normalized Discounted Cumulative Gain).

    Args:
        results: Dictionary of query_id to list of (doc_id, score) tuples
        qrels: Dictionary of query_id to dict of doc_id to relevance
        k: Cutoff position

    Returns:
        nDCG@K score (macro-averaged across queries)
    """
    import math

    ndcg_scores = []

    for query_id, doc_scores in results.items():
        # Get relevant documents for this query
        relevant_docs = qrels.get(query_id, {})
        if not relevant_docs:
            continue

        # Calculate DCG@K
        dcg = 0.0
        for i, (doc_id, _) in enumerate(doc_scores[:k], start=1):
            relevance = relevant_docs.get(doc_id, 0)
            dcg += relevance / math.log2(i + 1)

        # Calculate IDCG@K (ideal DCG)
        ideal_relevances = sorted(relevant_docs.values(), reverse=True)
        idcg = 0.0
        for i, rel in enumerate(ideal_relevances[:k], start=1):
            idcg += rel / math.log2(i + 1)

        # Calculate nDCG
        if idcg > 0:
            ndcg = dcg / idcg
            ndcg_scores.append(ndcg)

    # Return macro-averaged nDCG
    return sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0


def evaluate_results(
    results: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]]
) -> Dict[str, float]:
    """
    Calculate all evaluation metrics.

    Args:
        results: Dictionary of query_id to list of (doc_id, score) tuples
        qrels: Dictionary of query_id to dict of doc_id to relevance

    Returns:
        Dictionary of metric names to values
    """
    print("\nCalculating evaluation metrics...")

    metrics = {}

    # Calculate Recall@K
    print("  Computing Recall@10...")
    metrics['recall_10'] = calculate_recall_at_k(results, qrels, k=10)

    print("  Computing Recall@100...")
    metrics['recall_100'] = calculate_recall_at_k(results, qrels, k=100)

    # Calculate nDCG@K
    print("  Computing nDCG@10...")
    metrics['ndcg_10'] = calculate_ndcg_at_k(results, qrels, k=10)

    return metrics


def baseline_comparison(metrics: Dict[str, float], compare: bool = True) -> Dict[str, float]:
    """Differences from MEASURED_BASELINE, keyed as <metric>_diff ({} when not comparable)."""
    if not compare:
        return {}
    return {
        f"{metric_name}_diff": metrics[metric_name] - baseline_value
        for metric_name, baseline_value in MEASURED_BASELINE.items()
        if metric_name in metrics
    }


def save_evaluation_json(
    metrics: Dict[str, float],
    output_file: Path,
    run_name: str,
    timestamp: str,
    parameters: Dict[str, Any],
    compare: bool = True,
    **extra: Any
) -> None:
    """
    Save evaluation results in JSON format.

    Args:
        metrics: Dictionary of metric names to values
        output_file: Path to output JSON file
        run_name: Name of the run
        timestamp: ISO format timestamp
        parameters: Search parameters (BM25, RM3, ...) used
        compare: Whether the MIRACL-ja dev baseline applies (False for other datasets)
        **extra: Script-specific fields (num_queries, environment, ...)
    """
    report = {
        'run_name': run_name,
        'timestamp': timestamp,
        'metrics': metrics,
        'baseline_comparison': baseline_comparison(metrics, compare),
        'parameters': parameters,
        **extra,
        'measured_baseline': MEASURED_BASELINE if compare else None,
        'official_miracl_baseline': OFFICIAL_MIRACL_BM25_JA,
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def save_evaluation_csv(
    metrics: Dict[str, float],
    output_file: Path,
    compare: bool = True
) -> None:
    """
    Save evaluation results in CSV format.

    Args:
        metrics: Dictionary of metric names to values
        output_file: Path to output CSV file
    """
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)

        # Write header
        writer.writerow(['metric', 'value', 'baseline', 'difference'])

        # Write metrics
        for metric_name, value in sorted(metrics.items()):
            baseline_value = MEASURED_BASELINE.get(metric_name, None) if compare else None

            if baseline_value is not None:
                diff = value - baseline_value
                writer.writerow([metric_name, f"{value:.4f}", f"{baseline_value:.4f}", f"{diff:+.4f}"])
            else:
                writer.writerow([metric_name, f"{value:.4f}", '-', '-'])


def print_evaluation_summary(metrics: Dict[str, float], compare: bool = True) -> None:
    """
    Print evaluation results to stdout.

    Args:
        metrics: Dictionary of metric names to values
        compare: Show the difference from the MIRACL-ja dev baseline
    """
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    for metric_name, value in sorted(metrics.items()):
        baseline_value = MEASURED_BASELINE.get(metric_name) if compare else None

        if baseline_value is not None:
            diff = value - baseline_value
            status = "✓" if diff >= 0 else "✗"
            print(f"  {status} {metric_name:12s}: {value:.4f}  (baseline: {baseline_value:.4f}, diff: {diff:+.4f})")
        else:
            print(f"    {metric_name:12s}: {value:.4f}")

    print("\n  Note: metrics average over queries with results only.")
    print("  Use trec_eval -c for numbers over all judged queries.")


def trec_eval_command(trec_file: Path, qrels_file: Path, cwd: Path) -> str:
    """
    Shell command for Anserini's bundled trec_eval, with paths relative to cwd.

    -c averages over every query in qrels (missing queries count as 0),
    which is the correct denominator when some queries were skipped.
    """
    return (
        'JAR=$(ls .venv/lib/python3.*/site-packages/pyserini/resources/jars/*.jar | head -1) && '
        'java -cp "$JAR" trec_eval -c -m recall.10,100 -m ndcg_cut.10 '
        f'{os.path.relpath(qrels_file, cwd)} {os.path.relpath(trec_file, cwd)}'
    )


def evaluate_and_save(
    results: Dict[str, List[Tuple[str, float]]],
    qrels: Dict[str, Dict[str, int]],
    results_dir: Path,
    run_name: str,
    timestamp: str,
    parameters: Dict[str, Any],
    **extra: Any
) -> Dict[str, Path]:
    """
    Write the TREC run, evaluate it, and write eval JSON / CSV.

    Args:
        results: Dictionary of query_id to list of (doc_id, score) tuples
        qrels: Dictionary of query_id to dict of doc_id to relevance
        results_dir: Output directory (must already exist)
        run_name: Name of the run
        timestamp: ISO format timestamp
        parameters: Search parameters recorded in the JSON
        **extra: Extra JSON fields passed to save_evaluation_json

    Returns:
        Dictionary of output kind to file path
    """
    files = {
        'trec': results_dir / f"{run_name}.trec",
        'json': results_dir / f"eval_{run_name}.json",
        'csv': results_dir / f"eval_{run_name}.csv",
    }

    print(f"Saving TREC results to {files['trec']}...")
    save_trec_results(results, files['trec'], run_name)

    metrics = evaluate_results(results, qrels)
    # The baseline numbers are MIRACL-ja dev's: on another dataset the comparison means nothing
    env = extra.get('environment') or {}
    compare = (env.get('dataset') == 'miracl-ja-dev' and env.get('limit') is None
               and env.get('sample') is None and env.get('index') == 'miracl-v1.0-ja')

    print(f"Saving JSON to {files['json']}...")
    save_evaluation_json(metrics, files['json'], run_name, timestamp, parameters, compare, **extra)

    print(f"Saving CSV to {files['csv']}...")
    save_evaluation_csv(metrics, files['csv'], compare)

    print_evaluation_summary(metrics, compare)
    return files
