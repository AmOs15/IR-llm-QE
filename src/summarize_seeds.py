#!/usr/bin/env python3
"""
Compare several generation runs (seeds) of the same prompt, using the
*_summary.json files written by 05_decompose.py.

For every condition (bm25, full, rep5, rrf, ...) and metric it lists each run's
mean, the difference from BM25 with its 95% CI, wins/losses, and the mean and
standard deviation across runs.

Usage:
    uv run python src/summarize_seeds.py \
        --run "seed なし (11/19)=results/2026-12-01/decompose_cot_agr_summary.json" \
        --run "seed 1=results/2026-12-08/decompose_seed1_summary.json" \
        --run "seed 2=results/2026-12-08/decompose_seed2_summary.json" \
        --out results/2026-12-08/seeds_summary
"""

import argparse
import json
import statistics
from pathlib import Path

METRICS = ("recall_100", "ndcg_10", "recall_10", "recall_1000")
# Conditions worth showing first; any others in the summaries follow
ORDER = ("bm25", "full", "rep3", "rep5", "rrf", "anchor", "exp_only", "dup_only", "new_only",
         "new_gold", "new_nongold", "full_minus_nongold", "full_minus_gold")
ANALYSIS_ONLY = {"new_gold", "new_nongold", "full_minus_nongold", "full_minus_gold"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=path/to/*_summary.json")
    ap.add_argument("--out", type=Path, required=True, help="Output prefix (.md and .json are written)")
    args = ap.parse_args()

    runs = []
    for item in args.run:
        label, _, path = item.partition("=")
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        runs.append((label, path, d))

    conds = [c for c in ORDER if all(c in d["vs_bm25"] for _, _, d in runs)]
    conds += sorted({c for _, _, d in runs for c in d["vs_bm25"]} - set(conds)
                    - {c for c in ORDER} )
    conds = [c for c in conds if all(c in d["vs_bm25"] for _, _, d in runs)]

    table = {}
    for c in conds:
        table[c] = {}
        for m in METRICS:
            per = [d["vs_bm25"][c][m] for _, _, d in runs]
            means = [p["mean"] for p in per]
            table[c][m] = {
                "runs": {label: p for (label, _, _), p in zip(runs, per)},
                "mean_over_runs": statistics.mean(means),
                "sd_over_runs": statistics.stdev(means) if len(means) > 1 else 0.0,
                "min": min(means), "max": max(means),
            }

    out_json = args.out.with_suffix(".json")
    out_json.write_text(json.dumps({
        "runs": [{"label": l, "summary": p, "expansions": d["parameters"].get("expansions")} for l, p, d in runs],
        "conditions": table,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = [l for l, _, _ in runs]
    lines = [f"# seed 間の比較（{len(runs)} 回の生成）", ""]
    lines += ["| 生成 | 拡張語の JSONL |", "|---|---|"]
    lines += [f"| {l} | `{d['parameters'].get('expansions')}` |" for l, _, d in runs]
    lines.append("")
    for m in METRICS:
        lines += [f"## {m}", "",
                  "| 条件 | " + " | ".join(labels) + " | 平均 ± SD（生成間） |",
                  "|---|" + "---|" * (len(labels) + 1)]
        for c in conds:
            t = table[c][m]
            cells = []
            for l in labels:
                p = t["runs"][l]
                if c == "bm25":
                    cells.append(f"{p['mean']:.4f}")
                else:
                    cells.append(f"{p['mean']:.4f} ({p['diff']:+.4f} [{p['ci_lo']:+.3f}, {p['ci_hi']:+.3f}], "
                                 f"{p['wins']}/{p['ties']}/{p['losses']})")
            name = c + (" †" if c in ANALYSIS_ONLY else "")
            lines.append(f"| {name} | " + " | ".join(cells)
                         + f" | {t['mean_over_runs']:.4f} ± {t['sd_over_runs']:.4f} |")
        lines.append("")
    lines += ["各セル：平均（BM25 との差 [95% CI]、勝/分/負）。CI はクエリ単位の対応差のブートストラップ。",
              "平均 ± SD は、生成ごとの平均値の、生成間の平均と標準偏差。† は正解を参照する分析専用の条件。", ""]
    args.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n✓ Wrote {args.out.with_suffix('.md')} and {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
