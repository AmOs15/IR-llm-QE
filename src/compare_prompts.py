#!/usr/bin/env python3
"""
Compare prompts (or any generation settings) run with several seeds, using the
*_per_query.csv files written by 05_decompose.py.

Each query's score is first averaged over that setting's seeds, so the same query
is never counted once per seed; the paired difference (second - first) is then
bootstrapped over queries (95% CI) and tested with a sign-flip permutation test.
p values are Holm-corrected over every comparison row of the output.

Two settings (the E1 form; output format unchanged):
    uv run python src/compare_prompts.py \\
        --first  "A (simple)=results/2026-12-09/decompose_simple_seed4[234]_per_query.csv" \\
        --second "B (cot_agr)=results/2026-12-09/decompose_cot_agr_seed4[234]_per_query.csv" \\
        --out results/2026-12-09/compare_simple_vs_cot_agr

Two or more settings: every pair (A–B, A–C, B–C), Holm over all pairs ×
conditions × metrics together:
    uv run python src/compare_prompts.py \\
        --setting "A=results/<date>/decompose_A_seed4[234]_per_query.csv" \\
        --setting "B=results/<date>/decompose_B_seed4[234]_per_query.csv" \\
        --setting "C=results/<date>/decompose_C_seed4[234]_per_query.csv" \\
        --out results/<date>/compare_prompts_ABC
"""

import argparse
import csv
import glob
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from qe_search import holm, paired_stats

METRICS = ("recall_100", "ndcg_10", "recall_10", "recall_1000")
CONDITIONS = ("full", "rep5", "rrf")


def load(pattern: str) -> Tuple[List[Dict[str, Dict[str, float]]], List[str]]:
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


def parse_setting(text: str) -> Tuple[str, str]:
    label, sep, pattern = text.partition("=")
    if not sep or not label or not pattern:
        raise SystemExit(f"✗ Expected label=glob, got {text!r}")
    return label, pattern


def compare(settings: List[Tuple[str, list, list]], conditions, rng, n_boot: int):
    """
    settings: (label, runs, files) in order. Returns (qids, vs_bm25, rows).

    Statistics are drawn in the order condition → metric → (each setting vs BM25,
    then each pair), so with two settings the random draws, and hence the E1
    output, are exactly those of the original two-setting script.
    """
    for label, runs, files in settings:
        for run, f in zip(runs, files):
            if not run:
                raise SystemExit(f"✗ {f} ({label}) has no rows (an unfinished 05_decompose run?)")
    all_runs = [r for _, runs, _ in settings for r in runs]
    qids = sorted(set.intersection(*(set(r) for r in all_runs)), key=lambda q: int(q) if q.isdigit() else q)
    for label, runs, files in settings:
        for run, f in zip(runs, files):
            missing = [f"{c}.{m}" for c in conditions + ["bm25"] for m in METRICS
                       if f"{c}.{m}" not in next(iter(run.values()))]
            if missing:
                raise SystemExit(f"✗ {f} ({label}) has no column {missing[0]}")
    if not qids:
        raise SystemExit("✗ No query_id is shared by every per_query CSV: different datasets or subsets?")
    pairs = list(combinations(range(len(settings)), 2))
    vs_bm25: Dict[Tuple[str, str], Dict[str, dict]] = {}
    rows = []
    for cond in conditions:
        for m in METRICS:
            key = f"{cond}.{m}"
            means = [seed_mean(runs, qids, key) for _, runs, _ in settings]
            bm = seed_mean(settings[0][1], qids, f"bm25.{m}")
            stats = [paired_stats(bm, x, rng, n_boot) for x in means]
            vs_bm25[(cond, m)] = {settings[i][0]: s for i, s in enumerate(stats)}
            for i, j in pairs:
                rows.append({"first": settings[i][0], "second": settings[j][0],
                             "condition": cond, "metric": m, "first_mean": float(means[i].mean()),
                             "first_vs_bm25": stats[i], "second_vs_bm25": stats[j],
                             "second_vs_first": paired_stats(means[i], means[j], rng, n_boot)})
    for r, p in zip(rows, holm([r["second_vs_first"]["p_perm"] for r in rows])):
        r["second_vs_first"]["p_holm"] = p
    return qids, vs_bm25, rows


def write_two(args, settings, qids, rows) -> List[str]:
    """The original --first / --second output (JSON and Markdown unchanged)."""
    (la, _, files_a), (lb, _, files_b) = settings
    rows = [{k: v for k, v in r.items() if k not in ("first", "second")} for r in rows]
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
    return lines


def write_many(args, settings, conditions, qids, vs_bm25, rows) -> List[str]:
    """--setting output: each setting vs BM25, then every pair, Holm over all pair rows."""
    labels = [label for label, _, _ in settings]
    out = {"settings": [{"label": label, "files": files} for label, _, files in settings],
           "pairs": [[a, b] for a, b in combinations(labels, 2)],
           "conditions": conditions, "metrics": list(METRICS),
           "num_queries": len(qids), "bootstrap": args.bootstrap,
           "holm_family": "all pairs × conditions × metrics",
           "vs_bm25": [{"condition": c, "metric": m, "settings": s} for (c, m), s in vs_bm25.items()],
           "rows": rows}
    args.out.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# {' / '.join(labels)} の比較（クエリごとに seed 平均を取ってから比較、{len(qids)} 件）", ""]
    for label, _, files in settings:
        lines.append(f"- {label}：{len(files)} 回（" + ", ".join(Path(f).name for f in files) + "）")
    lines += ["", "## 各設定と BM25", "",
              "| 条件 | 指標 | BM25 | " + " | ".join(f"{l}（差 [95% CI]）" for l in labels) + " |",
              "|---|---|---|" + "---|" * len(labels)]
    for (c, m), s in vs_bm25.items():
        bm = s[labels[0]]["mean"] - s[labels[0]]["diff"]
        lines.append(f"| {c} | {m} | {bm:.4f} | " + " | ".join(
            f"{s[l]['mean']:.4f}（{s[l]['diff']:+.4f} [{s[l]['ci_lo']:+.4f}, {s[l]['ci_hi']:+.4f}]）"
            for l in labels) + " |")
    lines += ["", f"## 設定の組（{len(rows)} 行に Holm の補正）", "",
              "| 組 | 条件 | 指標 | 前者 | 後者 | 差（後者 − 前者）[95% CI] | 勝/分/負 | p | p（Holm） |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (labels.index(r["first"]), labels.index(r["second"]))):
        s = r["second_vs_first"]
        lines.append(f"| {r['second']} − {r['first']} | {r['condition']} | {r['metric']} | {r['first_mean']:.4f} | "
                     f"{s['mean']:.4f} | {s['diff']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}] | "
                     f"{s['wins']}/{s['ties']}/{s['losses']} | {s['p_perm']:.3f} | {s['p_holm']:.3f} |")
    lines += ["", "勝/分/負は、seed 平均したクエリごとのスコアで数えた（後者が勝ち）。"
              "p は符号反転の並べ替え検定で、すべての組 × 条件 × 指標の行をまとめて Holm で補正した。", ""]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", help="label=glob of *_per_query.csv (one per seed)")
    ap.add_argument("--second", help="label=glob of *_per_query.csv (one per seed)")
    ap.add_argument("--setting", action="append", default=[],
                    help="label=glob of *_per_query.csv (one per seed); give it 2+ times instead of "
                         "--first/--second to compare every pair")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                    help=f"Conditions (columns of 05_decompose.py) to compare (default: {' '.join(CONDITIONS)})")
    ap.add_argument("--out", type=Path, required=True, help="Output prefix (.md and .json are written)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for bootstrap / permutation")
    args = ap.parse_args()

    two = args.first is not None or args.second is not None
    if two and args.setting:
        ap.error("use either --first/--second or --setting, not both")
    if two and (args.first is None or args.second is None):
        ap.error("--first and --second go together")
    specs = [args.first, args.second] if two else args.setting
    if len(specs) < 2:
        ap.error("give --first and --second, or --setting at least twice")
    settings = []
    for spec in specs:
        label, pattern = parse_setting(spec)
        runs, files = load(pattern)
        settings.append((label, runs, files))
    labels = [s[0] for s in settings]
    if len(set(labels)) != len(labels):
        ap.error(f"duplicate labels: {labels}")

    rng = np.random.default_rng(args.seed)
    qids, vs_bm25, rows = compare(settings, list(args.conditions), rng, args.bootstrap)
    lines = write_two(args, settings, qids, rows) if two else \
        write_many(args, settings, list(args.conditions), qids, vs_bm25, rows)
    args.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"✓ Wrote {args.out.with_suffix('.md')} and {args.out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
