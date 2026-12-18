#!/usr/bin/env python3
"""
JaGovFaqs-22k (JMTEB) Downloader

Downloads the JaGovFaqs-22k retrieval task of JMTEB (FAQs from Japanese government
websites: the question is the query, its answer is the only relevant document) and
saves it in the same formats as MIRACL:

    data/jagovfaqs/topics.<split>.tsv   header line, then query_id <tab> query
    data/jagovfaqs/qrels.<split>.tsv    query_id <tab> 0 <tab> doc_id <tab> 1
    data/jagovfaqs/corpus/corpus.jsonl  Pyserini JsonCollection: {"id": ..., "contents": ...}
    data/jagovfaqs/manifest.json        source repo / revision / file hashes / counts

Source: https://huggingface.co/datasets/sbintuitions/JMTEB (pinned to REVISION below),
files data/jagovfaqs_22k-query/{train,validation,test}.parquet and
data/jagovfaqs_22k-corpus/corpus.parquet. The raw parquet files are kept under
data/jagovfaqs/raw/.

Splits (JMTEB name -> ours): train -> train (15,955), validation -> dev (3,419),
test -> test (3,420). Corpus: 22,794 answers. The final evaluation (RQ4) uses test.

IDs:
- doc_id: the corpus `docid` as is (1..22794, the row number of the original
  matsuxr/JaGovFaqs-22k + 1).
- query_id: the query rows have no ID. Every query has exactly one relevant document
  and every document is relevant to exactly one query (checked below), so the query
  takes the doc_id of its answer: query "123" is the question whose answer is doc "123"
  (the `idx` of JMTEB's original loader legacy/retrieval.py).

Text: documents are kept as is (newlines included). Tabs / newlines inside a query
(about 2% of them) are replaced by one space so the query fits on one TSV line.

Next step: uv run python src/02_index.py --collection jagovfaqs

Usage:
    uv run python src/01_download_jagovfaqs.py
    uv run python src/01_download_jagovfaqs.py --force   # rewrite existing outputs
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO_ID = "sbintuitions/JMTEB"
REVISION = "6064d6d00e3eccca0f9673621022b409f79d1a18"  # main as of 2026-03-16
CORPUS_FILE = "data/jagovfaqs_22k-corpus/corpus.parquet"
QUERY_FILES = {  # our split name -> file in the repo
    'train': "data/jagovfaqs_22k-query/train.parquet",
    'dev': "data/jagovfaqs_22k-query/validation.parquet",
    'test': "data/jagovfaqs_22k-query/test.parquet",
}
EXPECTED = {'corpus': 22_794, 'train': 15_955, 'dev': 3_419, 'test': 3_420}

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data" / "jagovfaqs"
RAW_DIR = OUT_DIR / "raw"
CORPUS_DIR = OUT_DIR / "corpus"  # JsonCollection input: holds only corpus.jsonl


def one_line(text: str) -> str:
    """Replace tabs / newlines (and runs of them) with one space for TSV."""
    return re.sub(r"[\t\r\n]+", " ", text).strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO_ID, filename, repo_type='dataset', revision=REVISION,
                           local_dir=RAW_DIR)
    print(f"✓ {filename} -> {Path(path).relative_to(BASE_DIR)}")
    return Path(path)


def read_rows(path: Path) -> list:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def check_one_to_one(corpus_ids: set, queries: dict) -> None:
    """Every query has one relevant doc in the corpus, and every doc belongs to one query."""
    seen = []
    for split, rows in queries.items():
        for row in rows:
            rel = row['relevant_docs']
            if len(rel) != 1:
                raise SystemExit(f"✗ {split}: a query has {len(rel)} relevant docs; query_id rule needs exactly 1")
            seen.append(rel[0])
    missing = [d for d in seen if d not in corpus_ids]
    if missing:
        raise SystemExit(f"✗ {len(missing)} relevant docs are not in the corpus, e.g. {missing[:5]}")
    if len(set(seen)) != len(seen) or set(seen) != corpus_ids:
        raise SystemExit("✗ queries and documents are not one-to-one; query_id rule does not hold")
    print(f"✓ One-to-one: {len(seen):,} queries <-> {len(corpus_ids):,} documents")


def write_corpus(rows: list, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps({'id': str(row['docid']), 'contents': row['text']}, ensure_ascii=False) + '\n')
    return len(rows)


def write_split(rows: list, topics_path: Path, qrels_path: Path) -> int:
    with open(topics_path, 'w', encoding='utf-8') as ft, open(qrels_path, 'w', encoding='utf-8') as fq:
        ft.write("query_id\tquery\n")
        for row in rows:
            doc_id = str(row['relevant_docs'][0])
            query = one_line(row['query'])
            if not query:  # load_topics would silently drop an empty query
                raise SystemExit(f"✗ empty query for doc {doc_id}")
            ft.write(f"{doc_id}\t{query}\n")
            fq.write(f"{doc_id}\t0\t{doc_id}\t1\n")
    return len(rows)


def count_lines(path: Path, header: bool = False) -> int:
    with open(path, encoding='utf-8') as f:
        return sum(1 for _ in f) - (1 if header else 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--force', action='store_true', help="Rewrite outputs that already exist")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("=" * 60)
    print("JaGovFaqs-22k (JMTEB) Downloader")
    print("=" * 60)
    print(f"Source: https://huggingface.co/datasets/{REPO_ID} @ {REVISION}")

    corpus_path = CORPUS_DIR / "corpus.jsonl"
    outputs = [corpus_path] + [OUT_DIR / f"{kind}.{s}.tsv" for s in QUERY_FILES for kind in ('topics', 'qrels')]
    if all(p.exists() for p in outputs) and not args.force:
        print("\n✓ Outputs already exist (use --force to rewrite)")
    else:
        print("\nDownloading parquet files...")
        raw = {'corpus': download(CORPUS_FILE)}
        raw.update({s: download(f) for s, f in QUERY_FILES.items()})

        corpus = read_rows(raw['corpus'])
        queries = {s: read_rows(raw[s]) for s in QUERY_FILES}
        corpus_ids = {row['docid'] for row in corpus}
        if len(corpus_ids) != len(corpus):
            raise SystemExit("✗ duplicate docid in the corpus")
        check_one_to_one(corpus_ids, queries)

        print("\nWriting files...")
        write_corpus(corpus, corpus_path)
        for s, rows in queries.items():
            write_split(rows, OUT_DIR / f"topics.{s}.tsv", OUT_DIR / f"qrels.{s}.tsv")

        manifest = {
            'source': f"https://huggingface.co/datasets/{REPO_ID}",
            'revision': REVISION,
            'files': {f: sha256(raw[s]) for s, f in [('corpus', CORPUS_FILE), *QUERY_FILES.items()]},
            'split_map': {'train': 'train', 'validation': 'dev', 'test': 'test'},
            'counts': {'corpus': len(corpus), **{s: len(r) for s, r in queries.items()}},
            'query_id_rule': "doc_id of the query's only relevant document",
            'query_text': "tabs / newlines replaced by one space",
        }
        with open(OUT_DIR / "manifest.json", 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.write('\n')

    # Verify from the written files
    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)
    actual = {'corpus': count_lines(corpus_path)}
    ok = actual['corpus'] == EXPECTED['corpus']
    print(f"  {'✓' if ok else '✗'} corpus: {actual['corpus']:,} (expected: {EXPECTED['corpus']:,})")
    for s in QUERY_FILES:
        nq = count_lines(OUT_DIR / f"topics.{s}.tsv", header=True)
        nr = count_lines(OUT_DIR / f"qrels.{s}.tsv")
        match = nq == nr == EXPECTED[s]
        ok = ok and match
        print(f"  {'✓' if match else '✗'} {s:5s}: {nq:,} queries, {nr:,} qrels (expected: {EXPECTED[s]:,})")

    print("\nData saved to:")
    print(f"  Corpus: {corpus_path}")
    print(f"  Topics / qrels: {OUT_DIR}/{{topics,qrels}}.{{train,dev,test}}.tsv")
    if not ok:
        print("\n⚠ Warning: counts don't match expected values (an interrupted run? rerun with --force)")
        return 1
    print("\n✓ Dataset integrity verified")
    print("\nNext step: uv run python src/02_index.py --collection jagovfaqs")
    return 0


if __name__ == "__main__":
    exit(main())
