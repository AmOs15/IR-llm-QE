#!/usr/bin/env python3
"""
Extra checks on several prompts × seeds (by default the E1 generations:
A = simple, B = cot_agr; seeds 42/43/44 in results/2026-12-09).
No LLM is called: everything reuses the saved expansion ledgers and the
05_decompose.py runs (written without --no-trec).

V1  Latin-script new tokens removed (gold-free, deployable):
        full_nolatin  = q ⊕ e without new tokens that are [a-z]+
        rep{N}_nolatin = q×N ⊕ (same)                    (N = --rep, default 5)
V2  Repetition sensitivity: rep{n} = q×n ⊕ e for n in --repeats (default 1 2 3 5 8 10; n=1 is full)
V3  Seed ensemble (all seeds per query):
        ens_rep{N} = RRF(rep{N} of every seed)
        ens_rrf    = RRF(bm25, full of every seed)
V4  Per-query stability across seeds (win / loss vs BM25 agree in all seeds?)
V5  Cost: attempts, output tokens and latency per query

Files are found in --dir with --ledger-pattern and --decompose-pattern, where
{prompt} and {seed} are filled in. The defaults are the E1 names; with no new
options the output is the E1 one (results/2026-12-11/e1_checks.json).

Usage:
    uv run python src/06_e1_checks.py --e1-dir results/2026-12-09 --out results/2026-12-11/e1_checks
    # New prompts on MIRACL train (05_decompose.py run as --run-name decompose_<prompt>_seed<seed>)
    uv run python src/06_e1_checks.py --dir results/<date> --dataset miracl-ja-train --sample 500 \
        --prompts A B C --labels "A" "B" "C" --seeds 42 43 44 \
        --ledger-pattern "expansions_{prompt}_seed{seed}.jsonl" \
        --decompose-pattern "decompose_{prompt}_seed{seed}" --out results/<date>/checks_ABC
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

import qe_search as D
from qe_common import (
    BM25_B, BM25_K1, DATASETS, DEFAULT_DATASET, load_eval_data, open_searcher, positive_int,
)
from qe_search import read_trec_gz

# E1 defaults (used when the options are omitted)
PROMPTS = {"simple": "A（simple）", "cot_agr": "B（cot_agr）"}
SEEDS = (42, 43, 44)
REPEATS = (1, 2, 3, 5, 8, 10)
LEDGER_PATTERN = "expansions_gpt_expand_{prompt}_ollama_seed{seed}.jsonl"
DECOMPOSE_PATTERN = "decompose_{prompt}_seed{seed}"
METRICS = D.METRICS
DEPTH = 1000
RRF_K = 60
REP = 5


def stats(base, sys_, rng, n_boot):
    s = D.paired_stats(base, sys_, rng, n_boot)
    return {k: s[k] for k in ("mean", "diff", "ci_lo", "ci_hi", "p_perm", "wins", "ties", "losses", "mean_loss")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", "--e1-dir", dest="dir", type=Path, default=Path("results/2026-12-09"),
                    help="Directory with the ledgers and the 05_decompose.py runs (default: E1)")
    ap.add_argument("--out", type=Path, required=True, help="Output prefix (.json is written)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS),
                    help="Prompt names, as filled into {prompt} of the patterns (default: simple cot_agr)")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="Display names of the prompts (recorded in the output; default for E1: "
                         "A（simple） B（cot_agr）, otherwise the prompt names)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--ledger-pattern", default=LEDGER_PATTERN,
                    help=f"Ledger file name in --dir (default: {LEDGER_PATTERN})")
    ap.add_argument("--decompose-pattern", default=DECOMPOSE_PATTERN,
                    help=f"05_decompose.py run name in --dir; its runs are <name>_runs/*.trec.gz "
                         f"(default: {DECOMPOSE_PATTERN})")
    ap.add_argument("--repeats", type=int, nargs="+", default=list(REPEATS), help="n for V2")
    ap.add_argument("--rep", type=int, default=REP,
                    help="n of rep{n} used in V1, V3 and V4 (default 5; the 05_decompose.py runs must have it)")
    ap.add_argument("--rrf-k", type=int, default=RRF_K,
                    help="k of the V3 ensembles (default 60, as the 05_decompose.py rrf run)")
    ap.add_argument("--dataset", choices=sorted(DATASETS), default=DEFAULT_DATASET)
    ap.add_argument("--index", default=None, help="Default: the dataset's index")
    subset = ap.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, default=None, help="First N topics (smoke test)")
    subset.add_argument("--sample", type=positive_int, default=None,
                        help="N topics drawn at random, as given to 03_gpt_expand.py / 05_decompose.py")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--k1", type=float, default=BM25_K1)
    ap.add_argument("--b", type=float, default=BM25_B)
    args = ap.parse_args()
    if args.rep < 1 or min(args.repeats) < 1:
        ap.error("--rep and --repeats must be >= 1")
    if args.labels is not None and len(args.labels) != len(args.prompts):
        ap.error("--labels needs one label per --prompts name")
    labels = args.labels or [PROMPTS.get(p, p) for p in args.prompts]
    seeds = args.seeds
    rep = f"rep{args.rep}"
    repeats = sorted(set(args.repeats) | {1, args.rep})  # V1 compares with rep1 (= full) and rep{N}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    topics, qrels = load_eval_data(args.limit, dataset=args.dataset, sample=args.sample,
                                   sample_seed=args.sample_seed)
    qids = list(topics)
    searcher = open_searcher(args.index or DATASETS[args.dataset].index, k1=args.k1, b=args.b)
    analyzer = D.ja_analyzer()
    rng = np.random.default_rng(args.seed)
    q_tokens = {qid: Counter(analyzer.analyze(topics[qid])) for qid in qids}

    settings = {"bm25": f"k1={args.k1}, b={args.b}", "depth": DEPTH, "rrf_k": args.rrf_k,
                "bootstrap": args.bootstrap, "e1_dir": str(args.dir)}
    # Recorded only when they differ from E1, so the default output stays the E1 one
    extra = {"prompts": dict(zip(args.prompts, labels)), "seeds": seeds,
             "ledger_pattern": args.ledger_pattern, "decompose_pattern": args.decompose_pattern,
             "repeats": repeats, "rep": args.rep, "dataset": args.dataset, "index": args.index,
             "limit": args.limit, "sample": args.sample,
             "sample_seed": args.sample_seed if args.sample is not None else None}
    e1 = {"prompts": PROMPTS, "seeds": list(SEEDS), "ledger_pattern": LEDGER_PATTERN,
          "decompose_pattern": DECOMPOSE_PATTERN, "repeats": list(REPEATS), "rep": REP,
          "dataset": DEFAULT_DATASET, "index": None, "limit": None, "sample": None, "sample_seed": None}
    settings.update({k: v for k, v in extra.items() if v != e1[k]})
    out = {"settings": settings, "V1_V2": {}, "V3": {}, "V4": {}, "V5": {}}
    bm25_pq = None

    def decompose_dir(p, seed) -> Path:
        return args.dir / (args.decompose_pattern.format(prompt=p, seed=seed) + "_runs")

    # V1-V3 compare live searches with 05_decompose's saved runs: they must use the
    # same dataset, index and BM25 setting, and 05 must have saved rep{N}
    want_index = args.index or DATASETS[args.dataset].index
    for p in args.prompts:
        for seed in seeds:
            runs_dir = decompose_dir(p, seed)
            summary_path = runs_dir.with_name(runs_dir.name[:-len("_runs")] + "_summary.json")
            if summary_path.exists():
                sm = json.loads(summary_path.read_text(encoding="utf-8"))
                got = (sm["parameters"]["bm25_k1"], sm["parameters"]["bm25_b"],
                       sm["environment"].get("dataset", DEFAULT_DATASET), sm["environment"]["index"])
                if got != (args.k1, args.b, args.dataset, want_index):
                    raise SystemExit(f"✗ {summary_path} used k1, b, dataset, index = {got}, "
                                     f"not {(args.k1, args.b, args.dataset, want_index)}")
            if not (runs_dir / f"{rep}.trec.gz").exists():
                raise SystemExit(f"✗ {runs_dir / f'{rep}.trec.gz'} not found: run 05_decompose with --repeats {args.rep}")

    for p in args.prompts:
        for seed in seeds:
            name = f"{p}_seed{seed}"
            ledger_path = args.dir / args.ledger_pattern.format(prompt=p, seed=seed)
            ledger = D.load_ledger(ledger_path)
            D.check_ledger_topics(ledger_path, args, ledger, qids)
            # The cost (V5) covers the topics analyzed, not the whole ledger, when
            # --limit / --sample select fewer topics than the ledger has
            if args.limit is not None or args.sample is not None:
                ledger = {q: r for q, r in ledger.items() if q in topics}

            # V5 cost
            att = [a for r in ledger.values() for a in r["attempt_log"]]
            ok = [a for a in att if a["status"] == "ok"]
            out["V5"][name] = {
                "attempts_per_query": len(att) / len(ledger),
                "failed_queries": sum(1 for r in ledger.values() if not r["ok"]),
                "output_tokens_per_ok_attempt": statistics.mean(a["completion_tokens"] for a in ok),
                "latency_s_per_attempt": statistics.mean(a["latency_s"] for a in att if "latency_s" in a),
                "total_latency_h": sum(a.get("latency_s", 0) for a in att) / 3600,
            }

            runs = {}
            latin_removed = []
            for qid in tqdm(qids, desc=name):
                q = q_tokens[qid]
                r = ledger.get(qid)
                words, _ = D.expansion_phrases(r, "words")
                e = Counter(analyzer.analyze(" ".join(words))) if words else Counter()
                new_latin = Counter({t: c for t, c in e.items() if t not in q and D.char_type(t) == "latin"})
                e_nolatin = e - new_latin
                latin_removed.append(sum(new_latin.values()) / max(1, sum(e.values())))
                conds = {f"rep{n}": D.repeat(q, n) + e for n in repeats}
                conds["full_nolatin"] = q + e_nolatin
                conds[f"{rep}_nolatin"] = D.repeat(q, args.rep) + e_nolatin
                for cname, counts in conds.items():
                    runs.setdefault(cname, {})[qid] = D.search(searcher, D.bow_query(counts), DEPTH)

            if bm25_pq is None:
                bm25_run = read_trec_gz(decompose_dir(p, seed) / "bm25.trec.gz")
                bm25_pq = D.per_query_metrics(bm25_run, qrels, qids)
            pq = {c: D.per_query_metrics(run, qrels, qids) for c, run in runs.items()}
            out["V1_V2"][name] = {
                "latin_new_token_share_of_e": float(np.mean(latin_removed)),
                "conditions": {c: {m: stats(bm25_pq[m], pq[c][m], rng, args.bootstrap) for m in METRICS}
                               for c in pq},
                "nolatin_vs_with": {
                    base: {m: stats(pq[base][m], pq[f"{base}_nolatin" if base == rep else "full_nolatin"][m],
                                    rng, args.bootstrap) for m in METRICS}
                    for base in ("rep1", rep)},
            }
            print(f"✓ {name}: full R@100 {pq['rep1']['recall_100'].mean():.4f} "
                  f"→ no latin {pq['full_nolatin']['recall_100'].mean():.4f}")

        # V3 seed ensemble, from the saved 05_decompose runs
        saved = {s: {c: read_trec_gz(decompose_dir(p, s) / f"{c}.trec.gz")
                     for c in ("bm25", "full", rep, "rrf")} for s in seeds}
        ens = {
            f"ens_{rep}": {q: D.rrf([saved[s][rep].get(q, []) for s in seeds], args.rrf_k, DEPTH) for q in qids},
            "ens_rrf": {q: D.rrf([saved[seeds[0]]["bm25"].get(q, [])] + [saved[s]["full"].get(q, []) for s in seeds],
                                 args.rrf_k, DEPTH) for q in qids},
        }
        single = {c: {s: D.per_query_metrics(saved[s][c], qrels, qids) for s in seeds} for c in (rep, "rrf", "full")}
        out["V3"][p] = {}
        for c, run in ens.items():
            m_pq = D.per_query_metrics(run, qrels, qids)
            ref = rep if c == f"ens_{rep}" else "rrf"
            ref_mean = {m: np.mean([single[ref][s][m] for s in seeds], axis=0) for m in METRICS}
            out["V3"][p][c] = {m: {"vs_bm25": stats(bm25_pq[m], m_pq[m], rng, args.bootstrap),
                                   f"vs_single_{ref}_seed_mean": stats(ref_mean[m], m_pq[m], rng, args.bootstrap)}
                               for m in METRICS}

        # V4 stability
        out["V4"][p] = {}
        for c in ("full", rep, "rrf"):
            for m in ("recall_100", "ndcg_10"):
                signs = np.stack([np.sign(np.round(single[c][s][m] - bm25_pq[m], 9)) for s in seeds])
                pat = Counter()
                for col in signs.T:
                    st = set(col.tolist())
                    pat["all_win" if st == {1} else "all_loss" if st == {-1} else "all_tie" if st == {0}
                        else "win_and_loss" if {1, -1} <= st else "mixed_with_tie"] += 1
                out["V4"][p][f"{c}.{m}"] = dict(pat)

    args.out.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✓ Wrote {args.out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
