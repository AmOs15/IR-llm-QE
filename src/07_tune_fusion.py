#!/usr/bin/env python3
"""
Grid search of the fusion parameters on saved expansion ledgers (no LLM call):

    rep n   q×n ⊕ e                 n in --repeats (default 1 2 3 5 8 10; n=1 is full)
    RRF k   RRF(BM25(q), BM25(q ⊕ e)) k in --rrf-k  (default 10 30 60 100)

For every candidate the mean Recall@100, nDCG@10 and Recall@10 over the topics
are computed per ledger and averaged over the ledgers (e.g. three seeds, or
several prompts). The candidate with the highest ledger-averaged mean of
--select-metric (default nDCG@10, the primary metric) is chosen, separately for
rep n and RRF k. The values the other metrics would choose are reported too, so
a reader can see whether the choice depends on the metric. Ties (within 1e-9)
go to the smaller n, and to the k closest to 60 (the 05_decompose.py default,
from Cormack et al. 2009), then to the smaller k. The chosen values are printed as options for
05_decompose.py (--repeats N --rrf-k K).

Tune on MIRACL-ja train (methods §6.2), never on dev.

Usage:
    uv run python src/07_tune_fusion.py --dataset miracl-ja-train --sample 500 \\
        --expansions results/<date>/expansions_<A>_seed42.jsonl results/<date>/expansions_<A>_seed43.jsonl
    uv run python src/07_tune_fusion.py --limit 50 \\
        --expansions results/2026-12-09/expansions_gpt_expand_simple_ollama_seed42.jsonl \\
        --results-dir /tmp/tune   # smoke test on E1 (dev)
"""

import argparse
import csv
import json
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
    EXPANSION_SOURCES, check_ledger_topics, expansion_phrases, ja_analyzer, load_ledger,
    per_query_metrics, project_relative, repeat, rrf, search_counts,
)

# Metrics reported for every candidate. R@1000 is left out: rep n is only
# searched to EVAL_DEPTH.
TUNE_METRICS = ('recall_100', 'ndcg_10', 'recall_10')
# Primary metric (methods §8): nDCG@10, official for MIRACL and for JMTEB's JaGovFaqs
DEFAULT_SELECT_METRIC = 'ndcg_10'
METRIC_LABELS = {'recall_100': 'R@100', 'ndcg_10': 'nDCG@10', 'recall_10': 'R@10'}
EVAL_DEPTH = 100
TIE = 1e-9
DEFAULT_RRF_K = 60

# Depths:
# - rep n (n >= 2) is a plain ranking, so its top 100 (all R@100 and nDCG@10
#   need) is the same whether it is searched to 100 or to 1000: EVAL_DEPTH.
# - RRF needs deeper inputs. A document's fused score is 1/(k + rank) summed over
#   BM25(q) and BM25(q ⊕ e), so a document ranked 150th in one list and 600th in
#   the other gets part of its score from below rank 100. Truncating the inputs at
#   D drops contributions of up to 1/(k + D) and can reorder the fused top 100.
#   (Only documents ranked below D in *both* lists are surely harmless: their
#   fused score is < 2/(k + D) <= 1/(k + 100), the score of BM25's 100th document,
#   once D >= k + 200.) 05_decompose.py fuses depth-1000 lists, so BM25(q) and
#   BM25(q ⊕ e) are searched to --rrf-depth (default 1000) to make the tuned RRF
#   values exactly the ones 05_decompose.py reports. These are two searches per
#   query (BM25(q) once for all ledgers); the cost is dominated by scoring, not
#   by the depth, so the shallower bound k_max + 200 would save little.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument('--expansions', type=Path, nargs='+', required=True,
                        help="One or more expansion ledgers (seeds / prompts); the choice uses their average")
    parser.add_argument('--labels', nargs='+', default=None,
                        help="Labels of the ledgers (default: the file names without 'expansions_')")
    parser.add_argument('--repeats', type=int, nargs='+', default=[1, 2, 3, 5, 8, 10])
    parser.add_argument('--rrf-k', type=int, nargs='+', default=[10, 30, 60, 100])
    parser.add_argument('--rrf-depth', type=int, default=1000,
                        help="Depth of the two lists RRF fuses (default 1000, as 05_decompose.py)")
    parser.add_argument('--k1', type=float, default=BM25_K1)
    parser.add_argument('--b', type=float, default=BM25_B)
    parser.add_argument('--expansion-source', choices=EXPANSION_SOURCES, default='words',
                        help="'answer' tunes q×n ⊕ answer (prompt C's pseudo document) instead")
    parser.add_argument('--select-metric', choices=TUNE_METRICS, default=DEFAULT_SELECT_METRIC,
                        help=f"Metric that chooses n and k (default {DEFAULT_SELECT_METRIC})")
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.expansions):
        parser.error("--labels needs one label per --expansions file")
    if min(args.repeats) < 1 or min(args.rrf_k) < 1:
        parser.error("--repeats and --rrf-k must be >= 1")
    if args.rrf_depth < EVAL_DEPTH:
        parser.error(f"--rrf-depth must be >= {EVAL_DEPTH}")
    return args


def ledger_label(path: Path) -> str:
    stem = path.name.removesuffix('.jsonl')
    return stem.removeprefix('expansions_')


def choose(cands: List[int], score: Dict[int, float], tie_key) -> int:
    """Highest score; candidates within TIE of the best are ordered by tie_key."""
    best = max(score[c] for c in cands)
    return min((c for c in cands if score[c] >= best - TIE), key=tie_key)


def main() -> int:
    args = parse_args()
    if args.dataset.endswith(('-dev', '-test')):
        print(f"⚠ Tuning on {args.dataset}: dev / test are for the final evaluation only. "
              f"Tune on miracl-ja-train (methods §6.2)")
    resolve_common_args(args)
    prefix = 'tune_fusion' if args.expansion_source == 'words' else f'tune_fusion_{args.expansion_source}'
    run_name, timestamp = make_run_name(f"{dataset_tag(args)}{prefix}", args.run_name)
    results_dir = ensure_results_dir(args.results_dir)
    labels = args.labels or [ledger_label(p) for p in args.expansions]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"✗ Duplicate ledger labels {labels}: pass --labels")
    repeats = sorted(set(args.repeats))
    ks = sorted(set(args.rrf_k))

    print_section("Loading Data")
    topics, qrels = eval_data_from_args(args)
    qids = list(topics)
    ledgers = {}
    status = {}
    for label, path in zip(labels, args.expansions):
        ledgers[label] = load_ledger(path)
        check_ledger_topics(path, args, ledgers[label], qids)
        status[label] = dict(Counter(expansion_phrases(ledgers[label].get(q), args.expansion_source)[1]
                                     for q in qids))
        print(f"✓ {label}: {len(ledgers[label])} records, expansion status {status[label]}")

    print_section("Initializing")
    searcher = open_searcher(args.index, k1=args.k1, b=args.b)
    analyzer = ja_analyzer()
    q_tokens = {qid: Counter(analyzer.analyze(topics[qid])) for qid in qids}

    print_section(f"Searching (RRF inputs to depth {args.rrf_depth}, rep n to depth {EVAL_DEPTH})")
    t0 = time.time()
    bm25_run = {qid: search_counts(searcher, q_tokens[qid], args.rrf_depth) for qid in tqdm(qids, desc="bm25")}
    bm25_pq = per_query_metrics(bm25_run, qrels, qids)

    # per_ledger[label][candidate][metric] = mean over topics
    per_ledger: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_query: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}  # label -> candidate -> metric -> values
    for label in labels:
        runs: Dict[str, Dict[str, list]] = {f'rep{n}': {} for n in repeats}
        runs.update({f'rrf_k{k}': {} for k in ks})
        for qid in tqdm(qids, desc=label):
            q = q_tokens[qid]
            words, _ = expansion_phrases(ledgers[label].get(qid), args.expansion_source)
            e = Counter(analyzer.analyze(' '.join(words))) if words else Counter()
            full = search_counts(searcher, q + e, args.rrf_depth)
            for n in repeats:
                # rep1 is full itself; its top EVAL_DEPTH is all the metrics read
                runs[f'rep{n}'][qid] = full[:EVAL_DEPTH] if n == 1 else \
                    search_counts(searcher, repeat(q, n) + e, EVAL_DEPTH)
            for k in ks:
                runs[f'rrf_k{k}'][qid] = rrf([bm25_run[qid], full], k, args.rrf_depth)[:EVAL_DEPTH]
        per_query[label] = {'bm25': bm25_pq}
        per_query[label].update({name: per_query_metrics(run, qrels, qids) for name, run in runs.items()})
        per_ledger[label] = {name: {m: float(pq[m].mean()) for m in TUNE_METRICS}
                             for name, pq in per_query[label].items()}
    print(f"✓ Searched in {time.time() - t0:.1f}s")

    names = list(per_ledger[labels[0]])
    table = {}
    for name in names:
        table[name] = {}
        for m in TUNE_METRICS:
            vals = [per_ledger[label][name][m] for label in labels]
            table[name][m] = {
                'per_ledger': dict(zip(labels, vals)),
                'mean': float(np.mean(vals)),
                'sd': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                'diff_vs_bm25': float(np.mean(vals) - table['bm25'][m]['mean']) if name != 'bm25' else 0.0,
            }

    def select(metric: str):
        rep_score = {n: table[f'rep{n}'][metric]['mean'] for n in repeats}
        rrf_score = {k: table[f'rrf_k{k}'][metric]['mean'] for k in ks}
        n = choose(repeats, rep_score, tie_key=lambda n: n)
        k = choose(ks, rrf_score, tie_key=lambda k: (abs(k - DEFAULT_RRF_K), k))
        return (n, k, [c for c in repeats if rep_score[c] >= rep_score[n] - TIE],
                [c for c in ks if rrf_score[c] >= rrf_score[k] - TIE])

    select_metric = args.select_metric
    best_n, best_k, rep_ties, rrf_ties = select(select_metric)
    # What each metric would choose (robustness of the choice to the metric)
    by_metric = {m: dict(zip(('repeats', 'rrf_k'), select(m)[:2])) for m in TUNE_METRICS}
    decompose_options = f"--repeats {best_n} --rrf-k {best_k}"
    sel_label = METRIC_LABELS[select_metric]

    print_section("Saving")
    report = {
        'run_name': run_name,
        'timestamp': timestamp.isoformat(),
        'parameters': {
            'bm25_k1': args.k1, 'bm25_b': args.b, 'repeats': repeats, 'rrf_k': ks,
            'rrf_depth': args.rrf_depth, 'eval_depth': EVAL_DEPTH,
            'expansion_source': args.expansion_source,
            'select_metric': select_metric,
            'tie_rule': f"within {TIE}: smaller n; k closest to {DEFAULT_RRF_K}, then smaller k",
        },
        'ledgers': [{'label': label, 'path': project_relative(path), 'expansion_status': status[label]}
                    for label, path in zip(labels, args.expansions)],
        'num_queries': len(qids),
        'environment': run_meta(args),
        'table': table,
        'selected': {'dataset': args.dataset, 'repeats': best_n, 'rrf_k': best_k,
                     'repeats_tied': rep_ties, 'rrf_k_tied': rrf_ties,
                     'decompose_options': decompose_options,
                     'by_metric': by_metric},
    }
    out_json = results_dir / f"{run_name}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    # Per-query values, e.g. to check rep5 / rrf_k60 against 05_decompose.py's per_query.csv
    with open(results_dir / f"{run_name}_per_query.csv", 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['ledger', 'query_id'] + [f'{n}.{m}' for n in names for m in TUNE_METRICS])
        for label in labels:
            for i, qid in enumerate(qids):
                w.writerow([label, qid] + [f"{per_query[label][n][m][i]:.6f}" for n in names for m in TUNE_METRICS])

    lines = [f"# 統合方法のパラメータの格子探索（{len(qids)} 件、台帳 {len(labels)} 個）", "",
             f"- データセット：{args.dataset}"
             + (f"（無作為 {args.sample} 件、sample-seed {args.sample_seed}）" if args.sample else "")
             + (f"（先頭 {args.limit} 件）" if args.limit else ""),
             f"- 拡張 e：{'拡張語（words）' if args.expansion_source == 'words' else 'answer（擬似文書）'}",
             "- 台帳：" + "、".join(f"{label}（`{project_relative(p)}`）" for label, p in zip(labels, args.expansions)),
             f"- 選び方：台帳ごとの {sel_label} の平均を、台帳の間で平均した値が最大のもの。"
             f"同点（差 {TIE} 以内）は n が小さいもの、k が {DEFAULT_RRF_K} に近いもの（同じなら小さいもの）",
             f"- 深さ：RRF に入れる BM25(q)・BM25(q ⊕ e) は {args.rrf_depth}（05_decompose.py と同じ）、"
             f"rep n は {EVAL_DEPTH}", ""]
    for m in (select_metric,) + tuple(m for m in TUNE_METRICS if m != select_metric):
        lines += [f"## {m}" + ("（選ぶ指標）" if m == select_metric else ""), "",
                  "| 条件 | " + " | ".join(labels) + " | 平均 ± SD | BM25 との差 |",
                  "|---|" + "---|" * (len(labels) + 2)]
        for name in names:
            t = table[name][m]
            mark = " ◀" if name in (f'rep{best_n}', f'rrf_k{best_k}') else ""
            lines.append(f"| {name}{mark} | " + " | ".join(f"{t['per_ledger'][label]:.4f}" for label in labels)
                         + f" | {t['mean']:.4f} ± {t['sd']:.4f} | {t['diff_vs_bm25']:+.4f} |")
        lines.append("")
    lines += [f"**選んだ値**：n = {best_n}、k = {best_k}"
              + (f"（{sel_label} が同点の候補：n ∈ {rep_ties}）" if len(rep_ties) > 1 else "")
              + (f"（{sel_label} が同点の候補：k ∈ {rrf_ties}）" if len(rrf_ties) > 1 else ""), "",
              f"05_decompose.py に渡すとき：`{decompose_options}`", "",
              "指標ごとに選ぶと：" + "、".join(f"{METRIC_LABELS[m]} → n = {v['repeats']}、k = {v['rrf_k']}"
                                         for m, v in by_metric.items()), ""]
    out_md = results_dir / f"{run_name}.md"
    out_md.write_text("\n".join(lines), encoding='utf-8')
    print("\n".join(lines))
    print(f"✓ Wrote {out_md} and {out_json}")
    print(f"\nSelected: {decompose_options}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
