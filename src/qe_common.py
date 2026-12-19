"""
Shared paths, data loading, searcher setup and CLI helpers
for the 03_* experiment scripts.
"""

import argparse
import hashlib
import os
import platform
import random
import re
import socket
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from tqdm import tqdm

# pyserini starts a JVM on import: load it only when a searcher is opened, so
# generation-only runs (e.g. on the RTX server) need neither pyserini nor Java
if TYPE_CHECKING:
    from pyserini.search.lucene import LuceneSearcher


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


@dataclass(frozen=True)
class Dataset:
    """Topics, qrels and index of one evaluation set."""
    name: str
    topics: Path   # TSV with a header line: query_id <tab> query
    qrels: Path    # TREC qrels as TSV: query_id 0 doc_id relevance
    index: str     # Prebuilt index name or local index directory
    note: str = ""


# --dataset choices. Every script defaults to miracl-ja-dev, so E1 commands keep working.
DATASETS = {
    'miracl-ja-dev': Dataset(
        'miracl-ja-dev', DATA_DIR / "topics" / "topics.dev.tsv", DATA_DIR / "qrels" / "qrels.dev.tsv",
        DEFAULT_INDEX, "Final evaluation (E1). Never tune on it"),
    'miracl-ja-train': Dataset(
        'miracl-ja-train', DATA_DIR / "topics" / "topics.train.tsv", DATA_DIR / "qrels" / "qrels.train.tsv",
        DEFAULT_INDEX, "Tuning (prompt pilot, n and RRF k). Same corpus and index as dev"),
    # JaGovFaqs-22k from JMTEB (src/01_download_jagovfaqs.py, index: 02_index.py --collection jagovfaqs).
    # One relevant answer per query; query_id = doc_id of that answer.
    'jagovfaqs-test': Dataset(
        'jagovfaqs-test', DATA_DIR / "jagovfaqs" / "topics.test.tsv", DATA_DIR / "jagovfaqs" / "qrels.test.tsv",
        str(PROJECT_ROOT / "indexes" / "jagovfaqs-bm25"),
        "Second dataset (RQ4), final evaluation: JMTEB test split (3,420). "
        "Evaluated once with settings fixed on MIRACL train. Never tune on it"),
    'jagovfaqs-dev': Dataset(
        'jagovfaqs-dev', DATA_DIR / "jagovfaqs" / "topics.dev.tsv", DATA_DIR / "jagovfaqs" / "qrels.dev.tsv",
        str(PROJECT_ROOT / "indexes" / "jagovfaqs-bm25"),
        "JMTEB validation split (3,419). Checks only (e.g. smoke tests); not for the reported numbers"),
    'jagovfaqs-train': Dataset(
        'jagovfaqs-train', DATA_DIR / "jagovfaqs" / "topics.train.tsv", DATA_DIR / "jagovfaqs" / "qrels.train.tsv",
        str(PROJECT_ROOT / "indexes" / "jagovfaqs-bm25"),
        "JMTEB train split (15,955). Not used in the plan (tuning is done on MIRACL train)"),
}
DEFAULT_DATASET = 'miracl-ja-dev'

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


def meta_path(ledger) -> Path:
    """Sidecar of a ledger: expansions_<run>.jsonl -> expansions_<run>.meta.json"""
    ledger = Path(ledger)
    return ledger.with_name(ledger.stem + ".meta.json")


def load_meta(ledger) -> Optional[dict]:
    """The ledger's .meta.json (generation settings, topic set, sessions), or None for older ledgers."""
    import json
    path = meta_path(ledger)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def machine_name() -> str:
    """
    Stable name of this machine for run records. macOS hostnames change with the
    network (Foo.local, Foo-2.local), so strip those suffixes; QE_MACHINE_NAME overrides.
    """
    name = os.environ.get("QE_MACHINE_NAME") or socket.gethostname()
    name = re.sub(r"\.(local|lan)$", "", name)
    return re.sub(r"-\d+$", "", name)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def sample_topics(topics: Dict[str, str], n: int, seed: int) -> Dict[str, str]:
    """
    Draw n topics at random, keeping the file order (so generation order is fixed too).

    The same (n, seed) on the same topics file always gives the same subset.
    """
    ids = list(topics)
    if n > len(ids):
        raise SystemExit(f"✗ --sample {n} is larger than the {len(ids)} topics")
    chosen = set(random.Random(seed).sample(ids, n))
    return {qid: topics[qid] for qid in ids if qid in chosen}


def topic_ids_sha256(topics: Dict[str, str]) -> str:
    """Short hash of the ordered topic IDs, to check two runs used the same subset."""
    return hashlib.sha256("\n".join(topics).encode('utf-8')).hexdigest()[:16]


def load_eval_data(
    limit: Optional[int] = None,
    *,
    dataset: str = DEFAULT_DATASET,
    sample: Optional[int] = None,
    sample_seed: int = 0,
    need_qrels: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, int]]]:
    """
    Check that topics / qrels exist, then load them.

    Args:
        limit: If given, keep only the first N topics (smoke tests)
        dataset: Key in DATASETS
        sample: If given, keep N topics drawn at random with sample_seed
        sample_seed: RNG seed for sample
        need_qrels: False for generation-only runs (qrels are then {})

    Returns:
        Tuple of (topics, qrels)

    Raises:
        SystemExit: If the data files are missing
    """
    ds = DATASETS[dataset]
    for path in (ds.topics, ds.qrels) if need_qrels else (ds.topics,):
        if not path.exists():
            print(f"✗ Not found: {path}")
            print("\nPlease prepare the data first (MIRACL: uv run python src/01_download.py --skip-corpus)")
            raise SystemExit(1)

    print(f"Loading topics ({ds.name})...")
    topics = load_topics(ds.topics)
    if sample is not None:
        topics = sample_topics(topics, sample, sample_seed)
        print(f"✓ Sampled {len(topics)} queries (--sample {sample} --sample-seed {sample_seed})")
    if limit is not None:
        topics = dict(list(topics.items())[:limit])
        print(f"✓ Loaded {len(topics)} queries (--limit {limit})")
    elif sample is None:
        print(f"✓ Loaded {len(topics)} queries")

    if not need_qrels:
        return topics, {}

    print("Loading qrels...")
    qrels = load_qrels(ds.qrels)
    num_qrels = sum(len(docs) for docs in qrels.values())
    print(f"✓ Loaded {num_qrels} relevance judgments for {len(qrels)} queries")

    return topics, qrels


# ==========================================
# Searcher
# ==========================================
def open_searcher(index: str, k1: float = BM25_K1, b: float = BM25_B) -> "LuceneSearcher":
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
    from pyserini.search.lucene import LuceneSearcher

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
    searcher: "LuceneSearcher",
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
    """Add --dataset / --index / --limit / --sample / --run-name / --results-dir to a parser.

    Call resolve_common_args(args) after parsing.
    """
    parser.add_argument(
        '--dataset', choices=sorted(DATASETS), default=DEFAULT_DATASET,
        help=f"Topics, qrels and default index (default: {DEFAULT_DATASET})")
    parser.add_argument(
        '--index', default=None,
        help="Prebuilt index name or local index path (default: the dataset's index)")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        '--limit', type=int, default=None,
        help="Use only the first N queries (smoke test)")
    subset.add_argument(
        '--sample', type=positive_int, default=None,
        help="Use N queries drawn at random (fixed by --sample-seed), e.g. 500 from MIRACL train")
    parser.add_argument(
        '--sample-seed', type=int, default=0,
        help="RNG seed for --sample (default: 0). Not the LLM seed")
    parser.add_argument(
        '--run-name', default=None,
        help="Override the run name (default: <prefix>_<timestamp>)")
    parser.add_argument(
        '--results-dir', type=Path, default=None,
        help="Output directory (default: results/<YYYY-MM-DD>/)")
    return parser


def resolve_common_args(args: argparse.Namespace) -> Dataset:
    """Fill in the dataset's index when --index is not given; return the dataset."""
    ds = DATASETS[args.dataset]
    if args.index is None:
        args.index = ds.index
    return ds


def dataset_tag(args: argparse.Namespace) -> str:
    """Run-name prefix for the topic set: '' for the full MIRACL dev (E1 names unchanged)."""
    tag = "" if args.dataset == DEFAULT_DATASET else args.dataset
    if args.sample is not None:
        tag = f"{tag or args.dataset}_n{args.sample}s{args.sample_seed}"
    return f"{tag}_" if tag else ""


def eval_data_from_args(args: argparse.Namespace, need_qrels: bool = True):
    """load_eval_data with the --dataset / --limit / --sample options."""
    return load_eval_data(args.limit, dataset=args.dataset, sample=args.sample,
                          sample_seed=args.sample_seed, need_qrels=need_qrels)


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
        'host': machine_name(),
        'dataset': getattr(args, 'dataset', DEFAULT_DATASET),
        'index': args.index,
        'limit': args.limit,
        'sample': getattr(args, 'sample', None),
        'sample_seed': getattr(args, 'sample_seed', None) if getattr(args, 'sample', None) is not None else None,
    }
