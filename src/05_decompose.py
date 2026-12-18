#!/usr/bin/env python3
"""
Token-level decomposition of a saved LLM expansion run (E2) and
composition comparison with the generation held fixed (E3).

No LLM is called. The expansion ledger (JSONL) written by 03_gpt_expand.py is
re-analyzed with the Japanese analyzer, and every condition is searched as a
BooleanQuery of per-token TermQuery clauses boosted by token count. This is
exactly what LuceneSearcher.search(str) builds for a bag-of-words query, so
the "full" condition reproduces the original concatenated run.

Conditions (q = original query tokens, e = expansion tokens):
    bm25          q
    full          q ⊕ e                         (I0, concatenation)
    dup_only      q ⊕ (e ∩ q)                   reweighting only
    new_only      q ⊕ (e ∖ q)                   new vocabulary only
    new_gold      q ⊕ (e ∖ q, in a gold passage)     analysis only (uses qrels)
    new_nongold   q ⊕ (e ∖ q, not in any gold passage)
    full_minus_nongold  full without the non-gold new tokens
    full_minus_gold     full without the gold new tokens
    exp_only      e
    rep{n}        q×n ⊕ e                       (I1)
    rrf           RRF(bm25, full)               (I2)
    anchor        bm25 top-depth reranked by full score (I3)
    oracle_*      per-query best of runs        (I4, analysis only)

Usage:
    uv run python src/05_decompose.py --expansions results/<date>/expansions_<run>.jsonl
    uv run python src/05_decompose.py --expansions <ledger> --limit 30   # smoke test
    uv run python src/05_decompose.py --dataset jagovfaqs --expansions <ledger>
"""

import argparse
import csv
import gzip
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from pyserini.analysis import Analyzer, get_lucene_analyzer
from pyserini.index.lucene import LuceneIndexReader
from pyserini.pyclass import autoclass
from pyserini.search.lucene import querybuilder
from tqdm import tqdm

from query_expansion import load_meta
from qe_common import (
    BM25_B, BM25_K1, PROJECT_ROOT,
    add_common_args, dataset_tag, ensure_results_dir, eval_data_from_args, make_run_name,
    open_searcher, print_section, resolve_common_args, run_meta,
)

JTerm = autoclass('org.apache.lucene.index.Term')
JTermQuery = autoclass('org.apache.lucene.search.TermQuery')
JBoostQuery = autoclass('org.apache.lucene.search.BoostQuery')
JTermInSetQuery = autoclass('org.apache.lucene.search.TermInSetQuery')
JBytesRef = autoclass('org.apache.lucene.util.BytesRef')
JString = autoclass('java.lang.String')
JArrayList = autoclass('java.util.ArrayList')

SHOULD = querybuilder.JBooleanClauseOccur.should.value
FILTER = querybuilder.JBooleanClauseOccur.filter.value

DF_BINS = [(0, 100), (100, 1_000), (1_000, 10_000), (10_000, 100_000), (100_000, None)]
METRICS = ['recall_10', 'recall_100', 'recall_1000', 'ndcg_10']

Run = Dict[str, List[Tuple[str, float]]]


# ==========================================
# Queries
# ==========================================
def bow_query(counts: Counter, field: str = 'contents'):
    """Per-token TermQuery boosted by count, OR'ed together (Anserini's bag of words)."""
    builder = querybuilder.get_boolean_query_builder()
    for token, count in counts.items():
        builder.add(JBoostQuery(JTermQuery(JTerm(field, token)), float(count)), SHOULD)
    return builder.build()


def anchored_query(counts: Counter, docids: List[str]):
    """bow_query restricted to a fixed candidate set (filter clauses do not score)."""
    ids = JArrayList()
    for docid in docids:
        ids.add(JBytesRef(JString(docid)))
    builder = querybuilder.get_boolean_query_builder()
    builder.add(JTermInSetQuery('id', ids), FILTER)
    for token, count in counts.items():
        builder.add(JBoostQuery(JTermQuery(JTerm('contents', token)), float(count)), SHOULD)
    return builder.build()


def search(searcher, query, depth: int) -> List[Tuple[str, float]]:
    if query is None:
        return []
    return [(hit.docid, hit.score) for hit in searcher.search(query, k=depth)]


def rrf(runs: List[List[Tuple[str, float]]], k: int, depth: int) -> List[Tuple[str, float]]:
    scores: Dict[str, float] = {}
    for run in runs:
        for rank, (docid, _) in enumerate(run, start=1):
            scores[docid] = scores.get(docid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:depth]


# ==========================================
# Token ledger (E2(a))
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
# Evaluation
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


def write_trec_gz(run: Run, path: Path, name: str) -> None:
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for qid in sorted(run):
            for rank, (docid, score) in enumerate(run[qid], start=1):
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{name}\n")


# ==========================================
# Main
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    # Required: the old default pointed at a preliminary (11/19) ledger
    parser.add_argument('--expansions', type=Path, required=True,
                        help="Expansion ledger JSONL written by 03_gpt_expand.py")
    parser.add_argument('--k1', type=float, default=BM25_K1)
    parser.add_argument('--b', type=float, default=BM25_B)
    parser.add_argument('--depth', type=int, default=1000)
    parser.add_argument('--repeats', type=int, nargs='+', default=[3, 5])
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-trec', action='store_true', help="Do not write .trec.gz runs")
    return parser.parse_args()


def check_ledger_topics(args, ledger: Dict[str, dict], qids: List[str]) -> None:
    """
    Refuse a ledger made for other topics. Without this, a forgotten --dataset or
    --sample turns most topics into q-only runs and only shows up as a count.
    """
    meta = load_meta(args.expansions)
    if meta is not None:
        want = {'dataset': args.dataset, 'sample': args.sample,
                'sample_seed': args.sample_seed if args.sample is not None else None}
        diffs = [f"{k}: ledger={meta['topics'].get(k)!r}, now={v!r}"
                 for k, v in want.items() if meta['topics'].get(k) != v]
        if diffs:
            raise SystemExit("✗ The ledger was generated for other topics (pass the same "
                             "--dataset / --sample / --sample-seed):\n  " + "\n  ".join(diffs))
    absent = sum(1 for q in qids if q not in ledger)
    if absent > len(qids) / 2:
        raise SystemExit(f"✗ {absent} of {len(qids)} topics are not in the ledger: wrong "
                         f"--dataset / --sample, or an unfinished generation?")


def project_relative(path) -> str:
    """Path relative to the repo, or absolute when it lives elsewhere (e.g. copied from RTX)."""
    resolved = Path(path).resolve()
    return str(resolved.relative_to(PROJECT_ROOT)) if resolved.is_relative_to(PROJECT_ROOT) else str(resolved)


def main():
    args = parse_args()
    resolve_common_args(args)
    run_name, timestamp = make_run_name(f"{dataset_tag(args)}decompose", args.run_name)
    results_dir = ensure_results_dir(args.results_dir)
    runs_dir = results_dir / f"{run_name}_runs"
    runs_dir.mkdir(exist_ok=True)

    print_section("Loading Data")
    topics, qrels = eval_data_from_args(args)
    ledger = {}
    with open(args.expansions, encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            # A crashed 03_gpt_expand run leaves a truncated last line; skip it
            # like query_expansion.load_expansions does (later lines win)
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"⚠ Ignoring malformed line {line_no} in {args.expansions}: {e}")
                continue
            ledger[rec['query_id']] = rec
    qids = list(topics)
    check_ledger_topics(args, ledger, qids)
    missing = [q for q in qids if q not in ledger or not ledger[q].get('ok')]
    print(f"✓ Ledger: {len(ledger)} records, {len(missing)} topics without a usable expansion (use q only)")

    print_section("Initializing")
    searcher = open_searcher(args.index, k1=args.k1, b=args.b)
    reader = LuceneIndexReader(args.index) if Path(args.index).exists() \
        else LuceneIndexReader.from_prebuilt_index(args.index)
    num_docs = reader.stats()['documents']
    analyzer = Analyzer(get_lucene_analyzer(language='ja'))
    jreader = searcher.object.reader

    df_cache: Dict[str, int] = {}
    gold_docs_total = 0
    gold_docs_without_vector = 0

    def doc_vocab(docid: str) -> set:
        """Terms of one document; counts documents the index has no vector for."""
        nonlocal gold_docs_total, gold_docs_without_vector
        gold_docs_total += 1
        try:
            vec = reader.get_document_vector(docid)
        except Exception:
            vec = None
        if not vec:
            gold_docs_without_vector += 1
            return set()
        return set(vec)

    def doc_freq(token: str) -> int:
        if token not in df_cache:
            df_cache[token] = int(jreader.docFreq(JTerm('contents', token)))
        return df_cache[token]

    print_section("Building token ledger (E2(a))")
    conditions: Dict[str, Dict[str, Counter]] = {}
    mass: Dict[str, Dict[str, int]] = {}
    token_rows = []
    phrase_stats = Counter()
    concat_mismatch = 0
    t0 = time.time()
    for qid in tqdm(qids, desc="Analyzing"):
        q = Counter(analyzer.analyze(topics[qid]))
        rec = ledger.get(qid)
        words = rec['words'] if rec and rec.get('ok') else []
        e = Counter(analyzer.analyze(' '.join(words))) if words else Counter()
        if rec and rec.get('ok') and q + e != Counter(analyzer.analyze(rec['expanded'])):
            concat_mismatch += 1

        gold_ids = [d for d, r in qrels.get(qid, {}).items() if r > 0]
        gold_vocab = set()
        for d in gold_ids:
            gold_vocab.update(doc_vocab(d))

        dup = Counter({t: c for t, c in e.items() if t in q})
        new = Counter({t: c for t, c in e.items() if t not in q})
        new_gold = Counter({t: c for t, c in new.items() if t in gold_vocab})
        new_nongold = new - new_gold

        conds = {
            'bm25': q,
            'full': q + e,
            'dup_only': q + dup,
            'new_only': q + new,
            'new_gold': q + new_gold,
            'new_nongold': q + new_nongold,
            'full_minus_nongold': q + dup + new_gold,
            'full_minus_gold': q + dup + new_nongold,
            'exp_only': e if e else q,
        }
        for n in args.repeats:
            conds[f'rep{n}'] = Counter({t: c * n for t, c in q.items()}) + e
        conditions[qid] = conds
        mass[qid] = {
            'q': sum(q.values()), 'dup': sum(dup.values()),
            'new_gold': sum(new_gold.values()), 'new_nongold': sum(new_nongold.values()),
        }

        seen = set(q)
        for w in words:
            toks = analyzer.analyze(w)
            phrase_stats['phrases'] += 1
            if not toks:
                phrase_stats['no_tokens'] += 1
            if not (set(toks) - set(q)):
                phrase_stats['no_new_vs_q'] += 1
            if not (set(toks) - seen):
                phrase_stats['no_new_vs_q_and_prev'] += 1
            seen.update(toks)

        for t, c in e.items():
            df = doc_freq(t)
            token_rows.append({
                'query_id': qid, 'token': t, 'count': c, 'kind': 'dup' if t in q else 'new',
                'in_gold': t in gold_vocab, 'df': df, 'char_type': char_type(t),
                'n_gold': len(gold_ids),
                'chance_in_gold': 1.0 - (1.0 - df / num_docs) ** len(gold_ids),
            })
    print(f"✓ {len(token_rows)} (query, token) rows in {time.time() - t0:.1f}s; "
          f"concat mismatches: {concat_mismatch}")
    # Without document vectors every new token silently counts as non-gold,
    # which would make the new_gold / new_nongold split meaningless
    if gold_docs_total and gold_docs_without_vector == gold_docs_total:
        raise SystemExit(f"✗ No document vectors for any of the {gold_docs_total} gold passages: "
                         f"build the index with --storeDocvectors ({args.index})")
    if gold_docs_without_vector:
        print(f"⚠ {gold_docs_without_vector}/{gold_docs_total} gold passages have no document vector "
              f"(treated as empty vocabulary)")

    print_section(f"Searching (depth {args.depth})")
    cond_names = list(next(iter(conditions.values())).keys())
    runs: Dict[str, Run] = {name: {} for name in cond_names + ['rrf', 'anchor']}
    t0 = time.time()
    for qid in tqdm(qids, desc="Searching"):
        for name in cond_names:
            counts = conditions[qid][name]
            runs[name][qid] = search(searcher, bow_query(counts) if counts else None, args.depth)
        runs['rrf'][qid] = rrf([runs['bm25'][qid], runs['full'][qid]], args.rrf_k, args.depth)
        cands = [d for d, _ in runs['bm25'][qid]]
        runs['anchor'][qid] = search(searcher, anchored_query(conditions[qid]['full'], cands), args.depth) \
            if cands else []
    print(f"✓ {len(runs)} runs in {time.time() - t0:.1f}s")

    print_section("Evaluating")
    pq = {name: per_query_metrics(run, qrels, qids) for name, run in runs.items()}
    real = ['full'] + [f'rep{n}' for n in args.repeats] + ['rrf', 'anchor']
    pq['oracle_bm25_full'] = {m: np.maximum(pq['bm25'][m], pq['full'][m]) for m in METRICS}
    pq['oracle_all'] = {m: np.max([pq['bm25'][m]] + [pq[r][m] for r in real], axis=0) for m in METRICS}

    rng = np.random.default_rng(args.seed)
    summary = {}
    for name, metrics in pq.items():
        summary[name] = {m: paired_stats(pq['bm25'][m], metrics[m], rng, args.bootstrap) for m in METRICS}

    # Losses of the full run: does each component alone reproduce them?
    r100 = {n: pq[n]['recall_100'] for n in pq}
    full_loss = r100['full'] < r100['bm25'] - 1e-9
    loss_overlap = {
        n: {
            'also_lose': int(np.sum(full_loss & (r100[n] < r100['bm25'] - 1e-9))),
            'of': int(full_loss.sum()),
            'mean_loss_on_full_losers': float(np.maximum(0, r100['bm25'] - r100[n])[full_loss].mean())
            if full_loss.any() else 0.0,
        }
        for n in ['full', 'dup_only', 'new_only', 'new_gold', 'new_nongold']
    }

    # Full gain split by whether any new token hits a gold passage
    has_gold_new = np.array([bool(conditions[q]['new_gold'] - conditions[q]['bm25']) for q in qids])
    diff_full = r100['full'] - r100['bm25']
    by_gold_new = {
        label: {
            'n': int(mask.sum()),
            'diff': float(diff_full[mask].mean()) if mask.any() else 0.0,
            'wins': int(np.sum(diff_full[mask] > 1e-9)),
            'losses': int(np.sum(diff_full[mask] < -1e-9)),
        }
        for label, mask in [('has_new_gold', has_gold_new), ('no_new_gold', ~has_gold_new)]
    }

    # Share of query weight on original-query tokens (q + dup) in the full run, by quintile
    # A query with no tokens at all has no expansion weight either: share 1.0
    orig_share = np.array([(m['q'] + m['dup']) / total if (total := sum(m.values())) else 1.0
                           for m in (mass[q] for q in qids)])
    edges = np.quantile(orig_share, [0, .2, .4, .6, .8, 1])
    by_orig_share = []
    for i in range(5):
        mask = (orig_share >= edges[i]) & ((orig_share < edges[i + 1]) if i < 4 else (orig_share <= edges[i + 1]))
        by_orig_share.append({
            'lo': float(edges[i]), 'hi': float(edges[i + 1]), 'n': int(mask.sum()),
            # Tied quantile edges (many queries at share 1.0) leave a bin empty:
            # null, not NaN, so the summary stays valid JSON
            'diff': float(diff_full[mask].mean()) if mask.any() else None,
            'wins': int(np.sum(diff_full[mask] > 1e-9)), 'losses': int(np.sum(diff_full[mask] < -1e-9)),
        })
    mean_orig_share = {}
    for name in ['full', 'new_only', 'exp_only'] + [f'rep{n}' for n in args.repeats]:
        shares = []
        for q in qids:
            c = conditions[q][name]
            total = sum(c.values())
            shares.append(sum(v for t, v in c.items() if t in conditions[q]['bm25']) / total if total else 0.0)
        mean_orig_share[name] = float(np.mean(shares))

    # Token-level aggregates
    def agg(rows):
        n = len(rows)
        return {
            'types': n,
            'occurrences': int(sum(r['count'] for r in rows)),
            'in_gold_rate': float(np.mean([r['in_gold'] for r in rows])) if n else 0.0,
            'chance_rate': float(np.mean([r['chance_in_gold'] for r in rows])) if n else 0.0,
            'median_df': float(np.median([r['df'] for r in rows])) if n else 0.0,
        }

    new_rows = [r for r in token_rows if r['kind'] == 'new']
    tokens = {
        'by_kind': {k: agg([r for r in token_rows if r['kind'] == k]) for k in ('dup', 'new')},
        'new_by_char_type': {c: agg([r for r in new_rows if r['char_type'] == c])
                             for c in sorted({r['char_type'] for r in new_rows})},
        'new_by_df_bin': {b: agg([r for r in new_rows if df_bin(r['df']) == b])
                          for b in [df_bin(lo) for lo, _ in DF_BINS]},
        'new_oov': agg([r for r in new_rows if r['df'] == 0]),
        'phrases': dict(phrase_stats),
    }

    print_section("Saving")
    report = {
        'run_name': run_name,
        'timestamp': timestamp.isoformat(),
        'parameters': {'bm25_k1': args.k1, 'bm25_b': args.b, 'depth': args.depth,
                       'repeats': args.repeats, 'rrf_k': args.rrf_k,
                       'bootstrap': args.bootstrap, 'seed': args.seed,
                       'expansions': project_relative(args.expansions)},
        'num_queries': len(qids),
        'num_docs': num_docs,
        'gold_docs_without_vector': gold_docs_without_vector,
        'concat_mismatch': concat_mismatch,
        'environment': run_meta(args),
        'vs_bm25': summary,
        'full_loss_overlap_recall_100': loss_overlap,
        'full_gain_by_new_gold_recall_100': by_gold_new,
        'full_gain_by_orig_share_recall_100': by_orig_share,
        'mean_orig_share': mean_orig_share,
        'tokens': tokens,
    }
    with open(results_dir / f"{run_name}_summary.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with open(results_dir / f"{run_name}_per_query.csv", 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        names = list(pq)
        w.writerow(['query_id'] + [f'{n}.{m}' for n in names for m in METRICS]
                   + ['n_new', 'n_new_gold', 'n_dup', 'mass_q', 'mass_dup', 'mass_new_gold',
                      'mass_new_nongold', 'orig_share_full'])
        for i, qid in enumerate(qids):
            c = conditions[qid]
            n_new = len(c['new_only'] - c['bm25'])
            n_new_gold = len(c['new_gold'] - c['bm25'])
            n_dup = len(c['dup_only'] - c['bm25'])
            w.writerow([qid] + [f"{pq[n][m][i]:.6f}" for n in names for m in METRICS]
                       + [n_new, n_new_gold, n_dup] + list(mass[qid].values()) + [f"{orig_share[i]:.4f}"])

    with open(results_dir / f"{run_name}_token_ledger.jsonl", 'w', encoding='utf-8') as f:
        for r in token_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    if not args.no_trec:
        for name, run in runs.items():
            write_trec_gz(run, runs_dir / f"{name}.trec.gz", f"{run_name}_{name}")

    print_section("Recall@100 vs BM25")
    print(f"{'condition':18s} {'R@100':>7s} {'diff':>8s} {'95% CI':>20s} {'W/T/L':>12s} {'loss':>6s} {'drop':>5s} {'nDCG@10':>8s}")
    for name, s in summary.items():
        r = s['recall_100']
        print(f"{name:18s} {r['mean']:7.4f} {r['diff']:+8.4f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] "
              f"{r['wins']:4d}/{r['ties']:3d}/{r['losses']:3d} {r['mean_loss']:6.3f} {r['dropouts']:5d} "
              f"{s['ndcg_10']['mean']:8.4f}")
    print(f"\n✓ Saved to {results_dir}")
    return 0


if __name__ == "__main__":
    exit(main())
