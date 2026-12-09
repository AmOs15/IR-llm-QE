#!/usr/bin/env python3
"""
Ollama gpt-oss:20b で「同じ seed なら同じ出力になるか」を確かめる。

本番 (03_gpt_expand.py / OllamaBackend) と同じ呼び出し
(OpenAI 互換 API, system=PROMPTS[prompt], user=クエリ, T=1.0, max_tokens=2048)
に seed を足すだけ。各呼び出しの content / reasoning を丸ごと JSONL に残す。

phases:
  same     : 各クエリを seed=S で R 回（逐次）
  other    : seed=S+1 で 1 回（seed が効いているか）
  noseed   : seed なしで 2 回（サンプリングが効いているか）
  reload   : ollama stop でモデルを降ろしてから seed=S で 1 回（再ロード後も同じか）

--sequence を渡すと、上の phases の代わりに、指定した順番で qid を seed=S で呼ぶ
（STOP でモデルを降ろす）。API エラーも記録して先へ進む。

2026-12-08 の実行（結果は results/2026-12-08/README.md）:
    uv run python src/check_seed_determinism.py --n-queries 3 --seed 42 --repeats 3 \\
        --out results/2026-12-08/seed_check_run1.jsonl
    uv run python src/check_seed_determinism.py --seed 42 --out results/2026-12-08/seed_check_run3.jsonl \\
        --sequence STOP 0:cold 5:after_other 0:after_other 0:after_same 3:after_other \\
        2535:after_other 4:after_prefix 5:after_prefix2 4:after_other STOP 4:cold
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prompt import PROMPTS  # noqa: E402
from openai import OpenAI  # noqa: E402

MODEL = "gpt-oss:20b"


def load_queries(n, qids):
    rows = []
    with open(ROOT / "data/topics/topics.dev.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, q = line.rstrip("\n").split("\t", 1)
            rows.append((qid, q))
    if qids:
        d = dict(rows)
        return [(q, d[q]) for q in qids]
    return rows[:n]


def h(s):
    return hashlib.sha256((s or "").encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=3)
    ap.add_argument("--qids", nargs="*")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prompt", default="cot_agr")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--phases", nargs="*", default=["same", "other", "noseed", "reload"])
    ap.add_argument("--sequence", nargs="*", help="qid[:label] を順に seed=S で呼ぶ。STOP でモデルを降ろす")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    queries = load_queries(args.n_queries, args.qids)
    system = PROMPTS[args.prompt]
    out = open(args.out, "a", encoding="utf-8")

    def call(phase, qid, q, seed, rep):
        kw = dict(model=MODEL, temperature=args.temperature, max_tokens=args.max_tokens,
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": q}])
        if seed is not None:
            kw["seed"] = seed
        t0 = time.time()
        try:
            r = client.chat.completions.create(**kw)
        except Exception as e:
            dt = time.time() - t0
            msg = str(e)[:160]
            out.write(json.dumps(dict(phase=phase, qid=qid, seed=seed, rep=rep, error=msg, h_content="ERROR:" + h(msg), h_reasoning="ERROR"), ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{phase:6}] qid={qid:>5} seed={seed} rep={rep} {dt:5.1f}s ERROR {msg}", flush=True)
            return
        dt = time.time() - t0
        m = r.choices[0].message
        rec = dict(phase=phase, qid=qid, seed=seed, rep=rep,
                   content=m.content or "", reasoning=getattr(m, "reasoning", None) or "",
                   finish=r.choices[0].finish_reason,
                   completion_tokens=getattr(r.usage, "completion_tokens", None),
                   latency=round(dt, 1))
        rec["h_content"], rec["h_reasoning"] = h(rec["content"]), h(rec["reasoning"])
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(f"[{phase:6}] qid={qid:>5} seed={seed} rep={rep} {dt:5.1f}s tok={rec['completion_tokens']} "
              f"finish={rec['finish']} content={rec['h_content']} reasoning={rec['h_reasoning']}", flush=True)

    if args.sequence:
        d = dict(load_queries(10**9, None))
        for i, item in enumerate(args.sequence):
            if item == "STOP":
                subprocess.run(["ollama", "stop", MODEL], check=False)
                time.sleep(3)
                print("[STOP] model unloaded", flush=True)
                continue
            qid, _, label = item.partition(":")
            call(label or "seq", qid, d[qid], args.seed, i)
        out.close()
        return

    for qid, q in queries:
        if "same" in args.phases:
            for rep in range(args.repeats):
                call("same", qid, q, args.seed, rep)
        if "other" in args.phases:
            call("other", qid, q, args.seed + 1, 0)
        if "noseed" in args.phases:
            for rep in range(2):
                call("noseed", qid, q, None, rep)
    if "reload" in args.phases:
        subprocess.run(["ollama", "stop", MODEL], check=False)
        time.sleep(3)
        for qid, q in queries:
            call("reload", qid, q, args.seed, 0)
    out.close()


if __name__ == "__main__":
    main()
