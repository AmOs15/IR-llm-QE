#!/usr/bin/env python3
"""
Extra checks on the E1 generations (A = simple, B = cot_agr; seeds 42/43/44).
No LLM is called: everything reuses the saved expansion ledgers and the
05_decompose.py runs.

V1  Latin-script new tokens removed (gold-free, deployable):
        full_nolatin  = q ⊕ e without new tokens that are [a-z]+
        rep5_nolatin  = q×5 ⊕ (same)
V2  Repetition sensitivity: rep{n} = q×n ⊕ e for n in 1, 2, 3, 5, 8, 10 (n=1 is full)
V3  Seed ensemble (3 generations per query):
        ens_rep5 = RRF(rep5 of seed 42, 43, 44)
        ens_rrf  = RRF(bm25, full of seed 42, 43, 44)
V4  Per-query stability across seeds (win / loss vs BM25 agree in all 3 seeds?)
V5  Cost: attempts, output tokens and latency per query

Usage:
    uv run python src/06_e1_checks.py --e1-dir results/2026-12-09 --out results/2026-12-11/e1_checks
"""

import argparse
import gzip
import importlib.util
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from pyserini.analysis import Analyzer, get_lucene_analyzer
from tqdm import tqdm

_spec = importlib.util.spec_from_file_location("decompose", Path(__file__).with_name("05_decompose.py"))
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

from qe_common import DEFAULT_INDEX, load_eval_data, open_searcher  # noqa: E402

PROMPTS = {"simple": "A（simple）", "cot_agr": "B（cot_agr）"}
SEEDS = (42, 43, 44)
REPEATS = (1, 2, 3, 5, 8, 10)
METRICS = D.METRICS
DEPTH = 1000
RRF_K = 60


def read_trec_gz(path: Path):
    run = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            qid, _, docid, _, score, _ = line.split()
            run.setdefault(qid, []).append((docid, float(score)))
    return run


def stats(base, sys_, rng, n_boot):
    s = D.paired_stats(base, sys_, rng, n_boot)
    return {k: s[k] for k in ("mean", "diff", "ci_lo", "ci_hi", "p_perm", "wins", "ties", "losses", "mean_loss")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-dir", type=Path, default=Path("results/2026-12-09"))
    ap.add_argument("--out", type=Path, required=True, help="Output prefix (.json is written)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    topics, qrels = load_eval_data(None)
    qids = list(topics)
    searcher = open_searcher(DEFAULT_INDEX, k1=0.9, b=0.4)
    analyzer = Analyzer(get_lucene_analyzer(language="ja"))
    rng = np.random.default_rng(args.seed)
    q_tokens = {qid: Counter(analyzer.analyze(topics[qid])) for qid in qids}

    out = {"settings": {"bm25": "k1=0.9, b=0.4", "depth": DEPTH, "rrf_k": RRF_K,
                        "bootstrap": args.bootstrap, "e1_dir": str(args.e1_dir)},
           "V1_V2": {}, "V3": {}, "V4": {}, "V5": {}}
    bm25_pq = None

    for p in PROMPTS:
        for seed in SEEDS:
            name = f"{p}_seed{seed}"
            ledger = {}
            with open(args.e1_dir / f"expansions_gpt_expand_{p}_ollama_seed{seed}.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    ledger[r["query_id"]] = r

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
                e = Counter(analyzer.analyze(" ".join(r["words"]))) if r and r["ok"] else Counter()
                new_latin = Counter({t: c for t, c in e.items() if t not in q and D.char_type(t) == "latin"})
                e_nolatin = e - new_latin
                latin_removed.append(sum(new_latin.values()) / max(1, sum(e.values())))
                conds = {f"rep{n}": Counter({t: c * n for t, c in q.items()}) + e for n in REPEATS}
                conds["full_nolatin"] = q + e_nolatin
                conds["rep5_nolatin"] = Counter({t: c * 5 for t, c in q.items()}) + e_nolatin
                for cname, counts in conds.items():
                    runs.setdefault(cname, {})[qid] = D.search(searcher, D.bow_query(counts), DEPTH)

            if bm25_pq is None:
                bm25_run = read_trec_gz(args.e1_dir / f"decompose_{name}_runs" / "bm25.trec.gz")
                bm25_pq = D.per_query_metrics(bm25_run, qrels, qids)
            pq = {c: D.per_query_metrics(run, qrels, qids) for c, run in runs.items()}
            out["V1_V2"][name] = {
                "latin_new_token_share_of_e": float(np.mean(latin_removed)),
                "conditions": {c: {m: stats(bm25_pq[m], pq[c][m], rng, args.bootstrap) for m in METRICS}
                               for c in pq},
                "nolatin_vs_with": {
                    base: {m: stats(pq[base][m], pq[f"{base}_nolatin" if base == "rep5" else "full_nolatin"][m],
                                    rng, args.bootstrap) for m in METRICS}
                    for base in ("rep1", "rep5")},
            }
            print(f"✓ {name}: full R@100 {pq['rep1']['recall_100'].mean():.4f} "
                  f"→ no latin {pq['full_nolatin']['recall_100'].mean():.4f}")

        # V3 seed ensemble, from the saved 05_decompose runs
        saved = {s: {c: read_trec_gz(args.e1_dir / f"decompose_{p}_seed{s}_runs" / f"{c}.trec.gz")
                     for c in ("bm25", "full", "rep5", "rrf")} for s in SEEDS}
        ens = {
            "ens_rep5": {q: D.rrf([saved[s]["rep5"].get(q, []) for s in SEEDS], RRF_K, DEPTH) for q in qids},
            "ens_rrf": {q: D.rrf([saved[SEEDS[0]]["bm25"].get(q, [])] + [saved[s]["full"].get(q, []) for s in SEEDS],
                                 RRF_K, DEPTH) for q in qids},
        }
        single = {c: {s: D.per_query_metrics(saved[s][c], qrels, qids) for s in SEEDS} for c in ("rep5", "rrf", "full")}
        out["V3"][p] = {}
        for c, run in ens.items():
            m_pq = D.per_query_metrics(run, qrels, qids)
            ref = "rep5" if c == "ens_rep5" else "rrf"
            ref_mean = {m: np.mean([single[ref][s][m] for s in SEEDS], axis=0) for m in METRICS}
            out["V3"][p][c] = {m: {"vs_bm25": stats(bm25_pq[m], m_pq[m], rng, args.bootstrap),
                                   f"vs_single_{ref}_seed_mean": stats(ref_mean[m], m_pq[m], rng, args.bootstrap)}
                               for m in METRICS}

        # V4 stability
        out["V4"][p] = {}
        for c in ("full", "rep5", "rrf"):
            for m in ("recall_100", "ndcg_10"):
                signs = np.stack([np.sign(np.round(single[c][s][m] - bm25_pq[m], 9)) for s in SEEDS])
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
