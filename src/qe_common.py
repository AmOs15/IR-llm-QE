"""
Shared paths, data loading, searcher setup and CLI helpers
for the 03_* experiment scripts.
"""

import argparse
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from pyserini.search.lucene import LuceneSearcher
from tqdm import tqdm


# ==========================================
# Paths & defaults
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TOPICS_FILE = DATA_DIR / "topics" / "topics.dev.tsv"
QRELS_FILE = DATA_DIR / "qrels" / "qrels.dev.tsv"
RESULTS_DIR = PROJECT_ROOT / "results"
LOCAL_INDEX_DIR = PROJECT_ROOT / "indexes" / "miracl-ja-bm25"

# Pyserini prebuilt index (same contents as 02_index.py, plus docvectors / raw)
DEFAULT_INDEX = "miracl-v1.0-ja"

# Official MIRACL BM25 setting (R@100 0.8048 on ja dev). The 2025 runs used
# Pyserini's defaults k1=1.2, b=0.75 (R@100 0.7501).
BM25_K1 = 0.9
BM25_B = 0.4
TOP_K = 100


# ==========================================
# Console output
# ==========================================
def print_section(title: str) -> None:
    """Print a section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ==========================================
# Data loading
# ==========================================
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


def load_eval_data(limit: int = None) -> Tuple[Dict[str, str], Dict[str, Dict[str, int]]]:
    """
    Check that topics / qrels exist, then load them.

    Args:
        limit: If given, keep only the first N topics (smoke tests)

    Returns:
        Tuple of (topics, qrels)

    Raises:
        SystemExit: If the data files are missing
    """
    for path in (TOPICS_FILE, QRELS_FILE):
        if not path.exists():
            print(f"✗ Not found: {path}")
            print("\nPlease download the data first:")
            print("  uv run python src/01_download.py --skip-corpus")
            raise SystemExit(1)

    print("Loading topics...")
    topics = load_topics(TOPICS_FILE)
    if limit is not None:
        topics = dict(list(topics.items())[:limit])
        print(f"✓ Loaded {len(topics)} queries (--limit {limit})")
    else:
        print(f"✓ Loaded {len(topics)} queries")

    print("Loading qrels...")
    qrels = load_qrels(QRELS_FILE)
    num_qrels = sum(len(docs) for docs in qrels.values())
    print(f"✓ Loaded {num_qrels} relevance judgments for {len(qrels)} queries")

    return topics, qrels


# ==========================================
# Searcher
# ==========================================
def open_searcher(index: str, k1: float = BM25_K1, b: float = BM25_B) -> LuceneSearcher:
    """
    Open a BM25 searcher from a local index path or a Pyserini prebuilt index name.

    The query analyzer is always set to Japanese; forgetting this silently
    degrades scores because queries are not tokenized like the documents.

    Args:
        index: Local index directory, or prebuilt index name (e.g. miracl-v1.0-ja)
        k1: BM25 k1
        b: BM25 b

    Returns:
        Configured LuceneSearcher

    Raises:
        SystemExit: If the index cannot be opened
    """
    if Path(index).exists():
        print(f"Loading local index from {index}...")
        searcher = LuceneSearcher(str(index))
    else:
        print(f"Loading prebuilt index '{index}' (downloads on first use)...")
        searcher = LuceneSearcher.from_prebuilt_index(index)
        if searcher is None:
            print(f"✗ Could not open index '{index}'")
            print("  Pass a local index directory or a valid prebuilt index name via --index")
            raise SystemExit(1)

    searcher.set_language('ja')
    searcher.set_bm25(k1=k1, b=b)

    print(f"✓ Searcher initialized")
    print(f"  BM25 parameters: k1={k1}, b={b}")
    return searcher


def search_queries(
    searcher: LuceneSearcher,
    topics: Dict[str, str],
    top_k: int = TOP_K
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Perform search for all queries as-is (any RM3 config on the searcher applies).

    Failed queries get an empty result list so they still count as 0.

    Args:
        searcher: Pyserini LuceneSearcher
        topics: Dictionary of query_id to query text
        top_k: Number of top documents to retrieve

    Returns:
        Dictionary mapping query_id to list of (doc_id, score) tuples
    """
    results = {}

    print(f"\nSearching {len(topics)} queries...")

    for query_id, query_text in tqdm(topics.items(), desc="Searching"):
        try:
            hits = searcher.search(query_text, k=top_k)

            # Store results as list of (doc_id, score) tuples
            results[query_id] = [(hit.docid, hit.score) for hit in hits]

        except Exception as e:
            print(f"\n⚠ Error searching query {query_id}: {e}")
            results[query_id] = []

    return results


# ==========================================
# Run setup
# ==========================================
def default_results_dir() -> Path:
    """results/<YYYY-MM-DD>/ for today, so runs are grouped by date."""
    return RESULTS_DIR / datetime.now().strftime("%Y-%m-%d")


def ensure_results_dir(results_dir: Path = None) -> Path:
    """
    Create the results directory up front (default: results/<today>/).

    Must be called before any expensive work so that the first write
    after a long run cannot fail with FileNotFoundError.
    """
    if results_dir is None:
        results_dir = default_results_dir()
    results_dir = Path(results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add --index / --limit / --run-name / --results-dir to a parser."""
    parser.add_argument(
        '--index', default=DEFAULT_INDEX,
        help=f"Prebuilt index name or local index path (default: {DEFAULT_INDEX})")
    parser.add_argument(
        '--limit', type=int, default=None,
        help="Use only the first N queries (smoke test)")
    parser.add_argument(
        '--run-name', default=None,
        help="Override the run name (default: <prefix>_<timestamp>)")
    parser.add_argument(
        '--results-dir', type=Path, default=None,
        help="Output directory (default: results/<YYYY-MM-DD>/)")
    return parser


def make_run_name(prefix: str, run_name: str = None) -> Tuple[str, datetime]:
    """
    Build a timestamped run name.

    Returns:
        Tuple of (run_name, timestamp)
    """
    timestamp = datetime.now()
    if run_name is None:
        run_name = f"{prefix}_{timestamp.strftime('%Y%m%d_%H%M%S')}"
    return run_name, timestamp


def run_meta(args: argparse.Namespace) -> Dict[str, object]:
    """Execution environment recorded in the evaluation JSON."""
    try:
        from importlib.metadata import version
        pyserini_version = version('pyserini')
    except Exception:
        pyserini_version = None

    return {
        'platform': platform.platform(),
        'python': sys.version.split()[0],
        'pyserini': pyserini_version,
        'index': args.index,
        'limit': args.limit,
    }
