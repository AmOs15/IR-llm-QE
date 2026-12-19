"""
Search and analysis parts shared by the scripts that re-search a saved
expansion ledger without calling the LLM (05_decompose.py, 06_e1_checks.py,
07_tune_fusion.py, 08_phrase_ablation.py) and by compare_prompts.py.

Queries are built as a BooleanQuery of per-token TermQuery clauses boosted by
the token count, which is exactly what LuceneSearcher.search(str) builds for a
bag-of-words query. Because BM25 is additive over query tokens, any subset of
the expansion tokens can then be searched by editing a Counter.

pyserini (and with it the JVM) is loaded only when a Lucene part is first
used, so the statistics helpers (paired_stats, holm, per_query_metrics) can be
imported by compare_prompts.py without Java.
"""

import gzip
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np

from qe_common import PROJECT_ROOT

DF_BINS = [(0, 100), (100, 1_000), (1_000, 10_000), (10_000, 100_000), (100_000, None)]
METRICS = ['recall_10', 'recall_100', 'recall_1000', 'ndcg_10']
EXPANSION_SOURCES = ('words', 'answer')

Run = Dict[str, List[Tuple[str, float]]]


# ==========================================
# Lucene (loaded on first use)
# ==========================================
@lru_cache(maxsize=None)
def _lucene() -> SimpleNamespace:
    from pyserini.pyclass import autoclass
    from pyserini.search.lucene import querybuilder
    return SimpleNamespace(
        Term=autoclass('org.apache.lucene.index.Term'),
        TermQuery=autoclass('org.apache.lucene.search.TermQuery'),
        BoostQuery=autoclass('org.apache.lucene.search.BoostQuery'),
        TermInSetQuery=autoclass('org.apache.lucene.search.TermInSetQuery'),
        BytesRef=autoclass('org.apache.lucene.util.BytesRef'),
        String=autoclass('java.lang.String'),
        ArrayList=autoclass('java.util.ArrayList'),
        builder=querybuilder.get_boolean_query_builder,
        SHOULD=querybuilder.JBooleanClauseOccur.should.value,
        FILTER=querybuilder.JBooleanClauseOccur.filter.value,
    )


def ja_analyzer():
    """The Japanese analyzer used for both the index and the queries."""
    from pyserini.analysis import Analyzer, get_lucene_analyzer
    return Analyzer(get_lucene_analyzer(language='ja'))


def open_reader(index: str):
    """LuceneIndexReader for a local index directory or a prebuilt index name."""
    from pyserini.index.lucene import LuceneIndexReader
    return LuceneIndexReader(index) if Path(index).exists() else LuceneIndexReader.from_prebuilt_index(index)


def jterm(token: str, field: str = 'contents'):
    return _lucene().Term(field, token)


# ==========================================
# Queries and runs
# ==========================================
def bow_query(counts: Counter, field: str = 'contents'):
    """Per-token TermQuery boosted by count, OR'ed together (Anserini's bag of words)."""
    L = _lucene()
    builder = L.builder()
    for token, count in counts.items():
        builder.add(L.BoostQuery(L.TermQuery(L.Term(field, token)), float(count)), L.SHOULD)
    return builder.build()


def anchored_query(counts: Counter, docids: List[str]):
    """bow_query restricted to a fixed candidate set (filter clauses do not score)."""
    L = _lucene()
    ids = L.ArrayList()
    for docid in docids:
        ids.add(L.BytesRef(L.String(docid)))
    builder = L.builder()
    builder.add(L.TermInSetQuery('id', ids), L.FILTER)
    for token, count in counts.items():
        builder.add(L.BoostQuery(L.TermQuery(L.Term('contents', token)), float(count)), L.SHOULD)
    return builder.build()


def search(searcher, query, depth: int) -> List[Tuple[str, float]]:
    if query is None:
        return []
    return [(hit.docid, hit.score) for hit in searcher.search(query, k=depth)]


def search_counts(searcher, counts: Counter, depth: int) -> List[Tuple[str, float]]:
    """Search a token Counter (an empty Counter returns no documents)."""
    return search(searcher, bow_query(counts) if counts else None, depth)


def repeat(q: Counter, n: int) -> Counter:
    """q×n: every original-query token count multiplied by n."""
    return Counter({t: c * n for t, c in q.items()})


def rrf(runs: List[List[Tuple[str, float]]], k: int, depth: int) -> List[Tuple[str, float]]:
    scores: Dict[str, float] = {}
    for run in runs:
        for rank, (docid, _) in enumerate(run, start=1):
            scores[docid] = scores.get(docid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:depth]


# ==========================================
# Tokens
# ==========================================
def char_type(token: str) -> str:
    if re.fullmatch(r'[ぁ-ゟ]+', token):
        return 'hiragana'
    if re.fullmatch(r'[゠-ヿｦ-ﾟ]+', token):
        return 'katakana'
    if re.fullmatch(r'[一-鿿々]+', token):
        return 'kanji'
    if re.fullmatch(r'[a-z]+', token):
        return 'latin'
    if re.fullmatch(r'[0-9０-９]+', token):
        return 'digit'
    return 'mixed'


def df_bin(df: int) -> str:
    for lo, hi in DF_BINS:
        if hi is None or df < hi:
            return f"{lo}-{hi - 1}" if hi else f"{lo}+"
    return '?'


# ==========================================
# Expansion ledger
# ==========================================
def load_ledger(path: Path) -> Dict[str, dict]:
    """Ledger records by query_id (later lines win, a truncated last line is skipped)."""
    ledger = {}
    with open(path, encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            # A crashed 03_gpt_expand run leaves a truncated last line; skip it
            # like query_expansion.load_expansions does (later lines win)
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"⚠ Ignoring malformed line {line_no} in {path}: {e}")
                continue
            ledger[rec['query_id']] = rec
    return ledger


def check_ledger_topics(path: Path, args, ledger: Dict[str, dict], qids: List[str]) -> None:
    """
    Refuse a ledger made for other topics. Without this, a forgotten --dataset or
    --sample turns most topics into q-only runs and only shows up as a count.
    """
    from qe_common import load_meta  # plain JSON reading: no LLM backend imports
    meta = load_meta(path)
    if meta is not None:
        want = {'dataset': args.dataset, 'sample': args.sample,
                'sample_seed': args.sample_seed if args.sample is not None else None}
        diffs = [f"{k}: ledger={meta['topics'].get(k)!r}, now={v!r}"
                 for k, v in want.items() if meta['topics'].get(k) != v]
        if diffs:
            raise SystemExit(f"✗ The ledger {path} was generated for other topics (pass the same "
                             "--dataset / --sample / --sample-seed):\n  " + "\n  ".join(diffs))
    absent = sum(1 for q in qids if q not in ledger)
    if absent > len(qids) / 2:
        raise SystemExit(f"✗ {absent} of {len(qids)} topics are not in the ledger {path}: wrong "
                         f"--dataset / --sample, or an unfinished generation?")


def expansion_phrases(rec: Optional[dict], source: str = 'words') -> Tuple[List[str], str]:
    """
    The texts whose tokens form the expansion e of one query, and a status.

    source='words'  : the LLM's keywords (rec['words']); E1 and every prompt.
    source='answer' : prompt C's pseudo document rec['fields']['answer'] as one
                      text (Query2doc-style q×n ⊕ answer). Older ledgers have no
                      'fields'.
    status is 'ok', 'failed' (no record or rec['ok'] false: generation failed
    three times) or 'no_answer' (answer missing or empty). Anything but 'ok'
    means the query is searched with q only.
    """
    if not rec or not rec.get('ok'):
        return [], 'failed'
    if source == 'words':
        return list(rec['words']), 'ok'
    if source == 'answer':
        answer = (rec.get('fields') or {}).get('answer')
        if not isinstance(answer, str) or not answer.strip():
            return [], 'no_answer'
        return [answer], 'ok'
    raise ValueError(f"unknown expansion source {source!r}")


def project_relative(path) -> str:
    """Path relative to the repo, or absolute when it lives elsewhere (e.g. copied from RTX)."""
    resolved = Path(path).resolve()
    return str(resolved.relative_to(PROJECT_ROOT)) if resolved.is_relative_to(PROJECT_ROOT) else str(resolved)


# ==========================================
# Evaluation and statistics
# ==========================================
def per_query_metrics(run: Run, qrels: Dict[str, Dict[str, int]], qids: List[str]) -> Dict[str, np.ndarray]:
    """Per-query metrics over all qids (missing run = 0, as trec_eval -c)."""
    out = {m: np.zeros(len(qids)) for m in METRICS}
    for i, qid in enumerate(qids):
        rel = {d: r for d, r in qrels.get(qid, {}).items() if r > 0}
        if not rel:
            continue
        docs = [d for d, _ in run.get(qid, [])]
        for k in (10, 100, 1000):
            out[f'recall_{k}'][i] = len(rel.keys() & set(docs[:k])) / len(rel)
        dcg = sum(rel.get(d, 0) / math.log2(r + 1) for r, d in enumerate(docs[:10], start=1))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal, start=1))
        out['ndcg_10'][i] = dcg / idcg
    return out


def first_gold_rank(docs: List[Tuple[str, float]], rel: Dict[str, int]) -> Optional[int]:
    """1-based rank of the highest relevant document, or None if none is retrieved."""
    for rank, (docid, _) in enumerate(docs, start=1):
        if rel.get(docid, 0) > 0:
            return rank
    return None


def paired_stats(base: np.ndarray, sys_: np.ndarray, rng: np.random.Generator, n_boot: int) -> Dict[str, float]:
    diff = sys_ - base
    n = len(diff)
    boots = diff[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    flips = rng.choice([-1.0, 1.0], size=(n_boot * 5, n))
    perm = np.abs((flips * diff).mean(axis=1))
    return {
        'mean': float(sys_.mean()),
        'diff': float(diff.mean()),
        'ci_lo': float(np.percentile(boots, 2.5)),
        'ci_hi': float(np.percentile(boots, 97.5)),
        'p_perm': float((np.sum(perm >= abs(diff.mean()) - 1e-12) + 1) / (len(perm) + 1)),
        'wins': int(np.sum(diff > 1e-9)),
        'ties': int(np.sum(np.abs(diff) <= 1e-9)),
        'losses': int(np.sum(diff < -1e-9)),
        'mean_loss': float(np.maximum(0.0, -diff).mean()),
        'dropouts': int(np.sum((base > 0) & (sys_ == 0))),
    }


def holm(ps: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p values (same order as ps)."""
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


# ==========================================
# TREC runs
# ==========================================
def write_trec_gz(run: Run, path: Path, name: str) -> None:
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for qid in sorted(run):
            for rank, (docid, score) in enumerate(run[qid], start=1):
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{name}\n")


def read_trec_gz(path: Path) -> Run:
    run: Run = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            qid, _, docid, _, score, _ = line.split()
            run.setdefault(qid, []).append((docid, float(score)))
    return run
