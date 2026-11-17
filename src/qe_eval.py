"""
Evaluation metrics and TREC run output shared by the 03_* experiment scripts.
"""

from pathlib import Path
from typing import Dict, List, Tuple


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
