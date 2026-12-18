#!/usr/bin/env python3
"""
Phrase-level ablation of a saved expansion ledger (methods §7.3; no LLM call).

For every query and every phrase p of the LLM's keywords (rec['words']):

    minus  base with p's tokens taken out   (marginal contribution, in context)
    plus   q×n ⊕ p                          (standalone contribution)

base is --base: full = q ⊕ e (default, n = 1) or rep{n} = q×n ⊕ e. "Taking p
out" subtracts the token occurrences p brings from e (minus = q×n ⊕ (e − p)),
so the occurrences the same token has in q or in other phrases stay (BM25 is
additive over query tokens, methods §2).

p's tokens are p analyzed on its own, while e is the joined keywords analyzed
at once. The Japanese analyzer (Kuromoji) is context-dependent, so in a few
queries the two differ (E1 A seed 42: 13 of the first 200 queries, e.g.
'テレワーク' alone vs 'テレ' 'ワーク' in the joined text). Subtracting from e
(not from the whole query) keeps such a token from eating into q's own
occurrences; tokens of p that e does not have are listed per phrase
(tokens_not_in_e), and the e tokens no phrase accounts for stay in every minus
run (the query's leftover_e column / split check). plus uses the same q weight n as the base, so with --base full it
is q ⊕ p; q×n alone ranks exactly like q, so plus is compared with BM25(q).

Each search records Recall@100, nDCG@10 and the rank of the highest gold
passage (empty when none is retrieved within --depth), and its difference from
the reference (minus − base, plus − bm25). A phrase hurt the run when its
removal raises R@100 (d_minus_recall_100 > 0), and hurts on its own when
d_plus_recall_100 < 0.

Phrase properties: its tokens; how many are in q (dup) or new; new tokens not
in q nor in an earlier phrase; † whether a new token occurs in a gold passage
(bridge = some new token in gold, push = new tokens, none in gold, as methods
§7.1); document frequencies; Latin-only.

Consistency checks written to the summary:
    remove_all   base minus every phrase = q×n, which must rank exactly as bm25
                 (checked on the queries where the phrases account for all of e)
    split        the phrases' tokens analyzed one by one add up to e

Usage:
    uv run python src/08_phrase_ablation.py --expansions results/2026-12-09/expansions_gpt_expand_simple_ollama_seed42.jsonl
    uv run python src/08_phrase_ablation.py --expansions <ledger> --base rep5 --limit 10   # smoke test
"""

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from qe_common import (
    BM25_B, BM25_K1,
    add_common_args, dataset_tag, ensure_results_dir, eval_data_from_args, make_run_name,
    open_searcher, print_section, resolve_common_args, run_meta,
)
from qe_search import (
    DF_BINS, char_type, check_ledger_topics, df_bin, expansion_phrases, first_gold_rank, ja_analyzer,
    jterm, load_ledger, open_reader, per_query_metrics, project_relative, repeat, search_counts,
)

ABL_METRICS = ('recall_100', 'ndcg_10')
EPS = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument('--expansions', type=Path, required=True,
                        help="Expansion ledger JSONL written by 03_gpt_expand.py")
    parser.add_argument('--base', default='full',
                        help="Reference run the phrases are removed from: full (q ⊕ e) or rep{n} (q×n ⊕ e)")
    parser.add_argument('--depth', type=int, default=1000,
                        help="Search depth (also how far the gold rank is looked for)")
    parser.add_argument('--k1', type=float, default=BM25_K1)
    parser.add_argument('--b', type=float, default=BM25_B)
    args = parser.parse_args()
    m = re.fullmatch(r'full|rep([1-9][0-9]*)', args.base)
    if not m:
        parser.error("--base must be full or rep{n} (e.g. rep5)")
    args.base_n = int(m.group(1)) if m.group(1) else 1
    if args.depth < 100:
        parser.error("--depth must be >= 100 (R@100)")
    return args


def sign(x: float) -> str:
    return 'up' if x > EPS else 'down' if x < -EPS else 'same'


def rate_block(rows: List[dict], key: str) -> dict:
    """Counts of up / same / down and the mean of one difference column."""
    vals = np.array([r[key] for r in rows], dtype=float)
    n = len(vals)
    return {
        'n': n,
        'up': int(np.sum(vals > EPS)), 'same': int(np.sum(np.abs(vals) <= EPS)), 'down': int(np.sum(vals < -EPS)),
        'up_rate': float(np.mean(vals > EPS)) if n else None,
        'down_rate': float(np.mean(vals < -EPS)) if n else None,
        'mean': float(vals.mean()) if n else None,
    }


def rank_block(rows: List[dict], prefix: str) -> dict:
    """Change of the highest gold rank (negative d = the gold passage moved up)."""
    d = [r[f'd_{prefix}_rank'] for r in rows if r[f'd_{prefix}_rank'] != '']
    ref = 'base' if prefix == 'minus' else 'bm25'
    return {
        'both_ranked': len(d),
        'moved_up': sum(x < 0 for x in d), 'same': sum(x == 0 for x in d), 'moved_down': sum(x > 0 for x in d),
        # The gold passage drops out of / enters the top --depth
        'lost': sum(1 for r in rows if r[f'{ref}_rank'] != '' and r[f'{prefix}_rank'] == ''),
        'gained': sum(1 for r in rows if r[f'{ref}_rank'] == '' and r[f'{prefix}_rank'] != ''),
        'median_change': float(np.median(d)) if d else None,
    }


def phrase_summary(rows: List[dict]) -> dict:
    """Marginal (minus − base) and standalone (plus − bm25) effects of a group of phrases."""
    return {
        'n': len(rows),
        'minus': {m: rate_block(rows, f'd_minus_{m}') for m in ABL_METRICS},
        'plus': {m: rate_block(rows, f'd_plus_{m}') for m in ABL_METRICS},
        'minus_rank': rank_block(rows, 'minus'),
        'plus_rank': rank_block(rows, 'plus'),
    }


def main() -> int:
    args = parse_args()
    resolve_common_args(args)
    run_name, timestamp = make_run_name(f"{dataset_tag(args)}phrase_ablation_{args.base}", args.run_name)
    results_dir = ensure_results_dir(args.results_dir)

    print_section("Loading Data")
    topics, qrels = eval_data_from_args(args)
    qids = list(topics)
    ledger = load_ledger(args.expansions)
    check_ledger_topics(args.expansions, args, ledger, qids)
    status = Counter(expansion_phrases(ledger.get(q), 'words')[1] for q in qids)
    print(f"✓ Ledger: {len(ledger)} records, {len(qids) - status['ok']} topics without a usable expansion (skipped)")

    print_section("Initializing")
    searcher = open_searcher(args.index, k1=args.k1, b=args.b)
    reader = open_reader(args.index)
    num_docs = reader.stats()['documents']
    analyzer = ja_analyzer()
    jreader = searcher.object.reader
    df_cache: Dict[str, int] = {}
    gold_docs_total = gold_docs_without_vector = 0

    def doc_freq(token: str) -> int:
        if token not in df_cache:
            df_cache[token] = int(jreader.docFreq(jterm(token)))
        return df_cache[token]

    def doc_vocab(docid: str) -> set:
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

    def measure(qid: str, docs) -> dict:
        pq = per_query_metrics({qid: docs}, qrels, [qid])
        rel = qrels.get(qid, {})
        return {'recall_100': float(pq['recall_100'][0]), 'ndcg_10': float(pq['ndcg_10'][0]),
                'rank': first_gold_rank(docs, rel)}

    print_section(f"Searching (base {args.base}, depth {args.depth})")
    rows: List[dict] = []
    per_query: List[dict] = []
    remove_all_mismatch: List[str] = []
    remove_all_checked = 0
    split_mismatch = 0
    t0 = time.time()
    for qid in tqdm(qids, desc="Phrases"):
        words, st = expansion_phrases(ledger.get(qid), 'words')
        if st != 'ok' or not words:
            continue
        q = Counter(analyzer.analyze(topics[qid]))
        qn = repeat(q, args.base_n)
        e = Counter(analyzer.analyze(' '.join(words)))
        base_counts = qn + e
        toks = [Counter(analyzer.analyze(w)) for w in words]
        leftover_e = e - sum(toks, Counter())  # e tokens no phrase analyzed alone produces
        if sum(toks, Counter()) != e:
            split_mismatch += 1

        gold_vocab = set()
        for d in (d for d, r in qrels.get(qid, {}).items() if r > 0):
            gold_vocab.update(doc_vocab(d))

        cache: Dict[frozenset, dict] = {}

        def run(counts: Counter) -> dict:
            key = frozenset(counts.items())
            if key not in cache:
                cache[key] = measure(qid, search_counts(searcher, counts, args.depth))
            return cache[key]

        bm25 = run(q)
        base = run(base_counts)
        # With --base full, q ⊕ (e − every phrase) is literally q and hits the cache:
        # the check would test nothing, so it runs only for rep{n} (n ≥ 2)
        if not leftover_e and args.base_n > 1:
            # Every e token is accounted for, so removing all phrases leaves q×n,
            # which must rank exactly like q
            removed_all = run(qn + (e - sum(toks, Counter())))
            remove_all_checked += 1
            if (removed_all['recall_100'], removed_all['ndcg_10'], removed_all['rank']) != \
                    (bm25['recall_100'], bm25['ndcg_10'], bm25['rank']):
                remove_all_mismatch.append(qid)

        seen = set(q)
        q_rows = []
        for i, (w, tc) in enumerate(zip(words, toks)):
            minus = run(qn + (e - tc))  # Counter subtraction floors at 0
            plus = run(qn + tc)
            types = list(tc)
            new = [t for t in types if t not in q]
            new_gold = [t for t in new if t in gold_vocab]
            new_dfs = [doc_freq(t) for t in new]
            if not types:
                kind = 'empty'
            elif not new:
                kind = 'dup_only'
            elif len(new) == len(types):
                kind = 'new_only'
            else:
                kind = 'mixed'
            group = 'empty' if not types else 'dup_only' if not new else 'bridge' if new_gold else 'push'
            row = {
                'query_id': qid, 'phrase_index': i, 'phrase': w,
                'tokens': ' '.join(f"{t}×{c}" if c > 1 else t for t, c in tc.items()),
                'n_occurrences': sum(tc.values()), 'n_types': len(types),
                'n_dup': len(types) - len(new), 'n_new': len(new),
                'n_new_vs_prev': len(set(types) - seen),
                'tokens_not_in_e': ' '.join(sorted(tc - e)),
                'leftover_e': ' '.join(sorted(leftover_e)),
                'kind': kind, 'group': group,
                'n_new_gold': len(new_gold), 'n_new_nongold': len(new) - len(new_gold),
                'min_df_new': min(new_dfs) if new_dfs else '',
                'max_df_new': max(new_dfs) if new_dfs else '',
                'min_df_new_bin': df_bin(min(new_dfs)) if new_dfs else '',
                'oov_new': any(df == 0 for df in new_dfs),
                'latin_only': bool(types) and all(char_type(t) == 'latin' for t in types),
                'has_latin_new': any(char_type(t) == 'latin' for t in new),
                'chance_new_in_gold': (1.0 - float(np.prod([(1.0 - df / num_docs) ** len(
                    [d for d, r in qrels.get(qid, {}).items() if r > 0]) for df in new_dfs])))
                if new_dfs else '',
            }
            seen.update(types)
            for prefix, res, ref in (('bm25', bm25, None), ('base', base, None),
                                     ('minus', minus, base), ('plus', plus, bm25)):
                for m in ABL_METRICS:
                    row[f'{prefix}_{m}'] = res[m]
                row[f'{prefix}_rank'] = res['rank'] if res['rank'] is not None else ''
                if ref is not None:
                    for m in ABL_METRICS:
                        row[f'd_{prefix}_{m}'] = res[m] - ref[m]
                    row[f'd_{prefix}_rank'] = res['rank'] - ref['rank'] \
                        if res['rank'] is not None and ref['rank'] is not None else ''
            q_rows.append(row)
        rows.extend(q_rows)
        per_query.append({'query_id': qid, 'bm25': bm25, 'base': base, 'rows': q_rows})
    print(f"✓ {len(rows)} phrases of {len(per_query)} queries in {time.time() - t0:.1f}s")
    if gold_docs_total and gold_docs_without_vector == gold_docs_total:
        raise SystemExit(f"✗ No document vectors for any of the {gold_docs_total} gold passages: "
                         f"build the index with --storeDocvectors ({args.index})")
    if not rows:
        raise SystemExit("✗ No phrases to analyze")

    print_section("Summarizing")
    by = {}
    for col, values in (('kind', ['dup_only', 'new_only', 'mixed', 'empty']),
                        ('group', ['dup_only', 'bridge', 'push', 'empty']),
                        ('latin_only', [True, False]),
                        ('has_latin_new', [True, False]),
                        ('oov_new', [True, False]),
                        ('min_df_new_bin', [df_bin(lo) for lo, _ in DF_BINS])):
        by[col] = {str(v): phrase_summary([r for r in rows if r[col] == v]) for v in values}
    by['n_new_vs_prev'] = {'0': phrase_summary([r for r in rows if r['n_new_vs_prev'] == 0]),
                           '1+': phrase_summary([r for r in rows if r['n_new_vs_prev'] > 0])}

    # Marginal vs standalone effect on R@100 (does a phrase that hurts in context also hurt alone?)
    cross = Counter((sign(r['d_minus_recall_100']), sign(r['d_plus_recall_100'])) for r in rows)
    cross = {f"minus_{a}|plus_{b}": cross[(a, b)] for a in ('up', 'same', 'down') for b in ('up', 'same', 'down')}

    # Queries the base run loses against BM25: can one phrase's removal recover the loss?
    losers = [pq for pq in per_query if pq['base']['recall_100'] < pq['bm25']['recall_100'] - EPS]
    loser_stats = {
        'queries': len(losers),
        'some_removal_helps': sum(1 for pq in losers if any(r['d_minus_recall_100'] > EPS for r in pq['rows'])),
        'some_removal_reaches_bm25': sum(1 for pq in losers
                                         if any(r['minus_recall_100'] >= pq['bm25']['recall_100'] - EPS
                                                for r in pq['rows'])),
        'helping_removals_by_group': dict(Counter(r['group'] for pq in losers for r in pq['rows']
                                                  if r['d_minus_recall_100'] > EPS)),
    }
    phrases_per_query = [len(pq['rows']) for pq in per_query]
    hurting_per_query = [sum(r['d_minus_recall_100'] > EPS for r in pq['rows']) for pq in per_query]

    summary = {
        'run_name': run_name,
        'timestamp': timestamp.isoformat(),
        'parameters': {'bm25_k1': args.k1, 'bm25_b': args.b, 'depth': args.depth, 'base': args.base,
                       'expansions': project_relative(args.expansions)},
        'num_queries': len(qids),
        'queries_with_phrases': len(per_query),
        'expansion_status': dict(status),
        'num_phrases': len(rows),
        'phrases_per_query_mean': float(np.mean(phrases_per_query)),
        'environment': run_meta(args),
        'checks': {
            'remove_all_checked_queries': remove_all_checked,
            'remove_all_vs_bm25_mismatch': len(remove_all_mismatch),
            'remove_all_vs_bm25_mismatch_qids': remove_all_mismatch[:50],
            'phrase_split_mismatch_queries': split_mismatch,
            'gold_docs_without_vector': gold_docs_without_vector,
        },
        'all': phrase_summary(rows),
        'hurting_phrases_per_query': {
            'mean': float(np.mean(hurting_per_query)),
            'queries_with_any': int(sum(h > 0 for h in hurting_per_query)),
        },
        'by': by,
        'minus_vs_plus_recall_100': cross,
        'base_losers_recall_100': loser_stats,
    }
    out_json = results_dir / f"{run_name}_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    out_csv = results_dir / f"{run_name}_phrases.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    def line(label: str, s: dict) -> str:
        mi, pl = s['minus']['recall_100'], s['plus']['recall_100']
        if not s['n']:
            return f"| {label} | 0 | | | | | |"
        return (f"| {label} | {s['n']} | {mi['up']} ({mi['up_rate']:.1%}) | {mi['down']} ({mi['down_rate']:.1%}) | "
                f"{mi['mean']:+.4f} | {pl['down']} ({pl['down_rate']:.1%}) | {pl['mean']:+.4f} |")

    header = ["| 語句 | 数 | 除くと R@100 が上がる（悪化させた） | 除くと下がる（役立った） | 除いた差の平均 "
              "| 単独で BM25 より下がる | 単独の差の平均 |", "|---|---|---|---|---|---|---|"]
    labels_ja = {'kind': '語の重なり', 'group': '橋渡し・押し出し †', 'latin_only': '英字だけの語句',
                 'has_latin_new': '英字の新規語を含む', 'oov_new': '索引にない新規語を含む',
                 'min_df_new_bin': '新規語の最小文書頻度', 'n_new_vs_prev': 'q と前の語句にない語の数'}
    md = [f"# 語句ごとに除く・足す分析（基準 {args.base}、{len(per_query)} クエリ、{len(rows)} 語句）", "",
          f"- 台帳：`{project_relative(args.expansions)}`",
          f"- 除く：基準 {args.base} からその語句の語の出現回数を引く。足す：q×{args.base_n} ⊕ 語句（BM25 と比べる）",
          f"- 整合性：全語句を除いた検索と BM25 の不一致 {len(remove_all_mismatch)} / {remove_all_checked} クエリ"
          f"（語句ごとの解析の和が e と一致するクエリで確認）、"
          f"語句ごとの解析の和と e の不一致 {split_mismatch} クエリ（解析器の文脈依存）", "",
          "## 全体（R@100）", ""] + header + [line('全語句', summary['all']), ""]
    a = summary['all']
    md += ["## 全体（nDCG@10 と正解の最上位の順位）", "",
           "| | nDCG@10 上がる | 同じ | 下がる | 差の平均 | 順位が上がる | 同じ | 下がる | 圏外へ | 圏内へ |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for prefix, ja in (('minus', f'除く（{args.base} と比べる）'), ('plus', '足す（BM25 と比べる）')):
        nb, rb = a[prefix]['ndcg_10'], a[f'{prefix}_rank']
        md.append(f"| {ja} | {nb['up']} | {nb['same']} | {nb['down']} | {nb['mean']:+.4f} | {rb['moved_up']} | "
                  f"{rb['same']} | {rb['moved_down']} | {rb['lost']} | {rb['gained']} |")
    md.append("")
    md += [f"- 悪化させた語句が 1 つ以上あるクエリ：{summary['hurting_phrases_per_query']['queries_with_any']}"
           f" / {len(per_query)}（1 クエリあたり平均 {summary['hurting_phrases_per_query']['mean']:.2f} 語句）",
           f"- 基準が BM25 に負けたクエリ {loser_stats['queries']} 件のうち、1 語句を除くと R@100 が上がる："
           f"{loser_stats['some_removal_helps']} 件、BM25 以上に戻る：{loser_stats['some_removal_reaches_bm25']} 件"
           f"（上げた語句の内訳 {loser_stats['helping_removals_by_group']}）", ""]
    for col, title in labels_ja.items():
        md += [f"## {title}", ""] + header + [line(k, v) for k, v in by[col].items()] + [""]
    md += ["## 除いたときと単独のときの R@100 の変化（語句の数）", "",
           "| 除く ＼ 単独 | 上がる | 同じ | 下がる |", "|---|---|---|---|"]
    for a, ja in (('up', '上がる'), ('same', '同じ'), ('down', '下がる')):
        md.append(f"| {ja} | " + " | ".join(str(cross[f'minus_{a}|plus_{b}']) for b in ('up', 'same', 'down')) + " |")
    md += ["", "† は正解を参照する分析専用の分類（橋渡し：新規語のいずれかが正解パッセージに出る、"
           "押し出し：新規語はあるがどれも正解に出ない）。", ""]
    out_md = results_dir / f"{run_name}.md"
    out_md.write_text("\n".join(md), encoding='utf-8')
    print("\n".join(md[:14]))
    print(f"✓ Wrote {out_csv}, {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
