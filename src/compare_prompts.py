#!/usr/bin/env python3
"""
Compare two prompts (or any two generation settings) run with several seeds,
using the *_per_query.csv files written by 05_decompose.py.

Each query's score is first averaged over that setting's seeds, so the same query
is never counted once per seed; the paired difference (second - first) is then
bootstrapped over queries (95% CI) and tested with a sign-flip permutation test.
p values are Holm-corrected over every row of the output.

Usage:
    uv run python src/compare_prompts.py \
        --first  "A (simple)=results/2026-12-09/decompose_simple_seed4[234]_per_query.csv" \
        --second "B (cot_agr)=results/2026-12-09/decompose_cot_agr_seed4[234]_per_query.csv" \
        --out results/2026-12-09/compare_simple_vs_cot_agr
"""

import argparse
import csv
import glob
import importlib.util
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

_spec = importlib.util.spec_from_file_location("decompose", Path(__file__).with_name("05_decompose.py"))
_decompose = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_decompose)
paired_stats = _decompose.paired_stats

METRICS = ("recall_100", "ndcg_10", "recall_10", "recall_1000")
CONDITIONS = ("full", "rep5", "rrf")


def load(pattern: str) -> List[Dict[str, Dict[str, float]]]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"✗ No files match {pattern}")
    runs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            runs.append({r["query_id"]: {k: float(v) for k, v in r.items() if k != "query_id"}
                         for r in csv.DictReader(f)})
    return runs, paths


def seed_mean(runs, qids, key) -> np.ndarray:
    return np.array([np.mean([run[q][key] for run in runs]) for q in qids])


def holm(ps: List[float]) -> List[float]:
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", required=True, help="label=glob of *_per_query.csv (one per seed)")
    ap.add_argument("--second", required=True, help="label=glob of *_per_query.csv (one per seed)")
    ap.add_argument("--out", type=Path, required=True, help="Output prefix (.md and .json are written)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for bootstrap / permutation")
    args = ap.parse_args()

    (la, _, pa), (lb, _, pb) = args.first.partition("="), args.second.partition("=")
    ra, files_a = load(pa)
    rb, files_b = load(pb)
    qids = sorted(set.intersection(*(set(r) for r in ra + rb)), key=lambda q: int(q) if q.isdigit() else q)
    rng = np.random.default_rng(args.seed)

    rows = []
    for cond in CONDITIONS:
        for m in METRICS:
            key = f"{cond}.{m}"
            a, b = seed_mean(ra, qids, key), seed_mean(rb, qids, key)
            bm = seed_mean(ra, qids, f"bm25.{m}")
            rows.append({"condition": cond, "metric": m, "first_mean": float(a.mean()),
                         "first_vs_bm25": paired_stats(bm, a, rng, args.bootstrap),
                         "second_vs_bm25": paired_stats(bm, b, rng, args.bootstrap),
                         **{"second_vs_first": paired_stats(a, b, rng, args.bootstrap)}})
    for r, p in zip(rows, holm([r["second_vs_first"]["p_perm"] for r in rows])):
        r["second_vs_first"]["p_holm"] = p

    out = {"first": {"label": la, "files": files_a}, "second": {"label": lb, "files": files_b},
           "num_queries": len(qids), "bootstrap": args.bootstrap, "rows": rows}
    args.out.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# {lb} 対 {la}（クエリごとに seed 平均を取ってから比較、{len(qids)} 件）", "",
             f"- {la}：{len(files_a)} 回（" + ", ".join(Path(f).name for f in files_a) + "）",
             f"- {lb}：{len(files_b)} 回（" + ", ".join(Path(f).name for f in files_b) + "）", "",
             f"| 条件 | 指標 | {la} | {lb} | 差（{lb} − {la}）[95% CI] | 勝/分/負 | p（Holm） |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["second_vs_first"]
        lines.append(f"| {r['condition']} | {r['metric']} | {r['first_mean']:.4f} | {s['mean']:.4f} | "
                     f"{s['diff']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] | "
                     f"{s['wins']}/{s['ties']}/{s['losses']} | {s['p_holm']:.3f} |")
    lines += ["", "勝/分/負は、seed 平均したクエリごとのスコアで数えた（後者が勝ち）。"
              "p は符号反転の並べ替え検定で、表の全行に Holm の補正をかけた。", ""]
    args.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"✓ Wrote {args.out.with_suffix('.md')} and {args.out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
