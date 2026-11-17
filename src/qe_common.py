"""
Shared data loading helpers for the 03_* experiment scripts.
"""

from pathlib import Path
from typing import Dict


def load_topics(topics_file: Path) -> Dict[str, str]:
    """
    Load dev topics (queries) from TSV file.

    Args:
        topics_file: Path to topics.dev.tsv

    Returns:
        Dictionary mapping query_id to query text
    """
    topics = {}

    with open(topics_file, 'r', encoding='utf-8') as f:
        # Skip header
        next(f)

        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                query_id = parts[0]
                query_text = parts[1]
                topics[query_id] = query_text

    return topics


def load_qrels(qrels_file: Path) -> Dict[str, Dict[str, int]]:
    """
    Load qrels (relevance judgments) from TSV file.

    Args:
        qrels_file: Path to qrels.dev.tsv

    Returns:
        Nested dictionary: {query_id: {doc_id: relevance}}
    """
    qrels = {}

    with open(qrels_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                query_id = parts[0]
                doc_id = parts[2]
                relevance = int(parts[3])

                if query_id not in qrels:
                    qrels[query_id] = {}

                qrels[query_id][doc_id] = relevance

    return qrels
