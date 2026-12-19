#!/usr/bin/env python3
"""
MIRACL Japanese Dataset Downloader

Downloads MIRACL Japanese corpus and the queries / qrels of the chosen splits
and saves them locally for BM25 indexing and evaluation.

Dataset details (dev and train share the corpus and the prebuilt index miracl-v1.0-ja):
- Corpus: 6,953,614 passages from Japanese Wikipedia
- Dev:   860 queries,   8,354 relevance judgments  -> data/{topics,qrels}/*.dev.tsv
- Train: 3,477 queries, 34,387 relevance judgments -> data/{topics,qrels}/*.train.tsv

Usage:
    uv run python src/01_download.py --skip-corpus                      # dev topics / qrels only (prebuilt index)
    uv run python src/01_download.py --skip-corpus --split train        # train topics / qrels only
    uv run python src/01_download.py --skip-corpus --split dev train    # both
    uv run python src/01_download.py                                    # also corpus (for 02_index.py)
"""

import argparse
import json
from pathlib import Path

import ir_datasets
from tqdm import tqdm


def ensure_dir(path: Path) -> None:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_corpus(dataset, output_dir: Path) -> int:
    """
    Save corpus documents in JSONL format for Pyserini indexing.

    Each document is saved as a JSON object with 'id', 'title', and 'text' fields.

    Args:
        dataset: ir_datasets dataset object
        output_dir: Directory to save corpus files

    Returns:
        Number of documents saved
    """
    ensure_dir(output_dir)
    corpus_file = output_dir / "corpus.jsonl"

    # Check if corpus already exists
    if corpus_file.exists():
        print(f"✓ Corpus already exists at {corpus_file}")
        # Count existing documents
        with open(corpus_file, 'r', encoding='utf-8') as f:
            doc_count = sum(1 for _ in f)
        print(f"  Found {doc_count:,} documents")
        return doc_count

    print(f"Downloading and saving corpus to {corpus_file}...")
    doc_count = 0

    with open(corpus_file, 'w', encoding='utf-8') as f:
        for doc in tqdm(dataset.docs_iter(), desc="Processing documents", unit="docs"):
            # Convert to Pyserini-compatible JSON format
            doc_json = {
                'id': doc.doc_id,
                'title': doc.title if hasattr(doc, 'title') else '',
                'text': doc.text
            }
            f.write(json.dumps(doc_json, ensure_ascii=False) + '\n')
            doc_count += 1

    print(f"✓ Saved {doc_count:,} documents")
    return doc_count


# Expected sizes per split (ir_datasets metadata / MIRACL paper)
EXPECTED_DOCS = 6_953_614
EXPECTED_SPLIT_COUNTS = {
    'dev': {'queries': 860, 'qrels': 8_354},
    'train': {'queries': 3_477, 'qrels': 34_387},
}


def save_topics(dataset, output_dir: Path, split: str = 'dev') -> int:
    """
    Save the queries of one split to topics.<split>.tsv.

    Args:
        dataset: ir_datasets dataset object
        output_dir: Directory to save topics file
        split: 'dev' or 'train' (file name only)

    Returns:
        Number of queries saved
    """
    ensure_dir(output_dir)
    topics_file = output_dir / f"topics.{split}.tsv"

    # Check if topics already exist
    if topics_file.exists():
        print(f"✓ Topics already exist at {topics_file}")
        with open(topics_file, 'r', encoding='utf-8') as f:
            query_count = sum(1 for _ in f) - 1  # Subtract header
        print(f"  Found {query_count:,} queries")
        return query_count

    print(f"Downloading and saving topics to {topics_file}...")
    query_count = 0

    with open(topics_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write("query_id\tquery\n")

        for query in tqdm(dataset.queries_iter(), desc="Processing queries", unit="queries"):
            # Keep each query on one TSV line (load_topics splits on tabs)
            text = " ".join(query.text.split())
            f.write(f"{query.query_id}\t{text}\n")
            query_count += 1

    print(f"✓ Saved {query_count:,} queries")
    return query_count


def save_qrels(dataset, output_dir: Path, split: str = 'dev') -> int:
    """
    Save the qrels (relevance judgments) of one split to qrels.<split>.tsv.

    Args:
        dataset: ir_datasets dataset object
        output_dir: Directory to save qrels file
        split: 'dev' or 'train' (file name only)

    Returns:
        Number of qrels saved
    """
    ensure_dir(output_dir)
    qrels_file = output_dir / f"qrels.{split}.tsv"

    # Check if qrels already exist
    if qrels_file.exists():
        print(f"✓ Qrels already exist at {qrels_file}")
        with open(qrels_file, 'r', encoding='utf-8') as f:
            qrel_count = sum(1 for _ in f)
        print(f"  Found {qrel_count:,} relevance judgments")
        return qrel_count

    print(f"Downloading and saving qrels to {qrels_file}...")
    qrel_count = 0

    with open(qrels_file, 'w', encoding='utf-8') as f:
        for qrel in tqdm(dataset.qrels_iter(), desc="Processing qrels", unit="qrels"):
            # Format: query_id iteration doc_id relevance
            f.write(f"{qrel.query_id}\t0\t{qrel.doc_id}\t{qrel.relevance}\n")
            qrel_count += 1

    print(f"✓ Saved {qrel_count:,} relevance judgments")
    return qrel_count


def verify_dataset(doc_count: int, query_count: int, qrel_count: int, split: str = 'dev') -> bool:
    """
    Verify that downloaded dataset matches expected counts (EXPECTED_SPLIT_COUNTS).

    Args:
        doc_count: Number of documents downloaded
        query_count: Number of queries downloaded
        qrel_count: Number of qrels downloaded
        split: 'dev' or 'train'

    Returns:
        True if counts match expected values (with tolerance)
    """
    print(f"\nVerifying dataset integrity ({split})...")

    expected = {
        'documents': EXPECTED_DOCS,
        'queries': EXPECTED_SPLIT_COUNTS[split]['queries'],
        'qrels': EXPECTED_SPLIT_COUNTS[split]['qrels'],
    }

    actual = {
        'documents': doc_count,
        'queries': query_count,
        'qrels': qrel_count
    }

    all_match = True
    for key in expected:
        exp = expected[key]
        act = actual[key]
        match = abs(exp - act) / exp < 0.01  # Allow 1% tolerance
        status = "✓" if match else "✗"
        print(f"  {status} {key.capitalize()}: {act:,} (expected: {exp:,})")

        if not match:
            all_match = False

    return all_match


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--skip-corpus', action='store_true',
        help="Skip the 6.9M-document corpus (enough when using the prebuilt index)")
    parser.add_argument(
        '--split', nargs='+', choices=sorted(EXPECTED_SPLIT_COUNTS), default=['dev'],
        help="Splits whose topics / qrels to save (default: dev). Existing files are kept")
    return parser.parse_args()


def main():
    """Main function to download MIRACL Japanese dataset."""
    args = parse_args()

    print("=" * 60)
    print("MIRACL Japanese Dataset Downloader")
    print("=" * 60)

    # Define paths
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    corpus_dir = data_dir / "corpus"
    topics_dir = data_dir / "topics"
    qrels_dir = data_dir / "qrels"

    print(f"\nBase directory: {base_dir}")
    print(f"Data directory: {data_dir}")

    splits = list(dict.fromkeys(args.split))  # dedupe, keep order
    all_valid = True
    corpus_done = False

    for split in splits:
        print("\n" + "#" * 60)
        print(f"Split: {split}")
        print("#" * 60)

        print(f"\nLoading MIRACL Japanese {split} dataset...")
        try:
            dataset = ir_datasets.load(f"miracl/ja/{split}")
            print("✓ Dataset loaded successfully")
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            print("\nTroubleshooting:")
            print("1. Make sure ir-datasets is installed: uv sync")
            print("2. Check your internet connection")
            print("3. Try running: uv run python -c 'import ir_datasets; print(ir_datasets.__version__)'")
            return 1

        # The corpus is shared by all splits: save it at most once
        print("\n" + "=" * 60)
        print("Step 1: Downloading Corpus")
        print("=" * 60)
        if args.skip_corpus or corpus_done:
            # docs_count() reads dataset metadata only; docs_iter() is never called
            doc_count = dataset.docs_count()
            reason = "--skip-corpus" if args.skip_corpus else "already saved for an earlier split"
            print(f"Skipped ({reason}). Corpus size from metadata: {doc_count:,}")
        else:
            doc_count = save_corpus(dataset, corpus_dir)
            corpus_done = True

        print("\n" + "=" * 60)
        print("Step 2: Downloading Topics (Queries)")
        print("=" * 60)
        query_count = save_topics(dataset, topics_dir, split)

        print("\n" + "=" * 60)
        print("Step 3: Downloading Qrels (Relevance Judgments)")
        print("=" * 60)
        qrel_count = save_qrels(dataset, qrels_dir, split)

        print("\n" + "=" * 60)
        print("Verification")
        print("=" * 60)
        is_valid = verify_dataset(doc_count, query_count, qrel_count, split)
        all_valid = all_valid and is_valid
        if not is_valid:
            print(f"\n⚠ Warning: {split} counts don't match expected values")
            print("  This might indicate an incomplete download or dataset update")

    # Print summary
    print("\n" + "=" * 60)
    print("Download Complete!")
    print("=" * 60)
    print(f"\nData saved to:")
    if not args.skip_corpus:
        print(f"  Corpus:  {corpus_dir / 'corpus.jsonl'}")
    for split in splits:
        print(f"  Topics:  {topics_dir / f'topics.{split}.tsv'}")
        print(f"  Qrels:   {qrels_dir / f'qrels.{split}.tsv'}")

    if all_valid:
        print("\n✓ Dataset integrity verified")
        print("\nNext steps:")
        if args.skip_corpus:
            print("  1. Run baseline (prebuilt index): uv run python src/03_baseline.py")
            if 'train' in splits:
                print("     on train:                     uv run python src/03_baseline.py --dataset miracl-ja-train")
        else:
            print("  1. Create BM25 index: uv run python src/02_index.py")
            print("  2. Run baseline: uv run python src/03_baseline.py --index indexes/miracl-ja-bm25")
    else:
        print("\n⚠ Warning: Dataset counts don't match expected values")

    return 0 if all_valid else 1


if __name__ == "__main__":
    exit(main())
