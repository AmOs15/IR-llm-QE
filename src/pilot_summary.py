#!/usr/bin/env python3
"""
Summarise prompt-trial ledgers against the acceptance criteria (experiment-design §4.5,
methods §5.3). Retrieval quality is deliberately not reported: it is not a criterion
for choosing a prompt.

Per ledger (expansions_<run>.jsonl, plus its .meta.json when present):
- queries, queries that failed every attempt (count, rate)
- failure reasons per attempt: empty output / truncated / no JSON (object or array) /
  keywords missing / keywords not strings / keywords empty / contaminated keywords /
  contaminated answer (query_expansion.VALIDATION_VERSION 2) / API error (500 etc.)
- successful queries with field_issues (contaminated fields not used for retrieval,
  e.g. b_steps' query_analysis: recorded, not a failure), in total and per field
- attempts per query, latency per query (mean, median), output tokens and reasoning
  characters per attempt, truncated attempts, keywords per successful query (median)
- share of successful queries whose step fields (Expansion.fields: query_analysis,
  candidates, answer, ...) are non-empty, per field. `removed` only has to be present
  as a list: removing nothing is a valid result of the refine step

Pass / fail: failure rate <= --max-fail-rate (default 2%) and every step field
non-empty in >= --min-field-rate (default 95%) of the successful queries.

Usage:
    uv run python src/pilot_summary.py results/<date>/expansions_*.jsonl --out results/<date>/pilot_summary
    -> pilot_summary.md, pilot_summary.json
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from prompt import OBJECT_PROMPT_FIELDS, PROMPTS
from query_expansion import KEYWORDS_FIELD, load_expansions, load_meta

DEFAULT_MAX_FAIL_RATE = 0.02
DEFAULT_MIN_FIELD_RATE = 0.95

# Reason categories, in display order
# Step fields that may legitimately be an empty list (the refine step removed nothing)
MAY_BE_EMPTY = {'removed'}

REASONS = ['empty output', 'truncated', 'no JSON object', 'no JSON array', 'no keywords',
           'keywords not strings', 'empty keywords', 'contaminated keywords', 'contaminated answer',
           'API error (500)', 'API error (other)', 'other']


def classify_attempt(a: Dict[str, Any]) -> Optional[str]:
    """Failure category of one attempt_log entry (None for a successful attempt)."""
    status = a.get('status')
    if status == 'ok':
        return None
    err = str(a.get('error') or '')
    if status == 'api_error':
        # The status code itself, not any '500' in the text (ports, timeouts, IDs)
        return 'API error (500)' if re.search(r'Error code: 500\b|\b500 Internal', err) else 'API error (other)'
    if err.startswith('truncated') or a.get('truncated'):
        return 'truncated'
    # Ledgers before 2026-12-19 logged empty outputs of array prompts as 'no JSON array'
    if err == 'empty output' or not (a.get('raw_output') or '').strip() and 'raw_output' in a:
        return 'empty output'
    if err == 'keywords not a list of strings':
        return 'keywords not strings'
    return err if err in REASONS else 'other'


def non_empty(value: Any) -> bool:
    """A step field counts as filled: non-blank text, or a list with a non-blank string."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(isinstance(v, str) and v.strip() for v in value)
    if isinstance(value, dict):
        return bool(value)
    return value is not None


def stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'max': None}
    return {'n': len(values), 'mean': round(statistics.mean(values), 3),
            'median': round(statistics.median(values), 3), 'max': round(max(values), 3)}


def summarize(path: Path, max_fail_rate: float, min_field_rate: float) -> Dict[str, Any]:
    exps = load_expansions(path)
    meta = load_meta(path) or {}
    # generation is null when the ledger began with records of unknown settings;
    # then the last session's settings are the best available
    sessions = meta.get('sessions') or []
    gen = meta.get('generation') or (sessions[-1].get('generation') if sessions else None) or {}
    records = list(exps.values())
    prompts = sorted({e.prompt for e in records})
    n = len(records)
    n_fail = sum(1 for e in records if not e.ok)

    # Per-attempt statistics read every line: a resumed ledger has earlier records of
    # the same query (load_expansions keeps only the last one per query)
    attempts = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                attempts.extend(json.loads(line).get('attempt_log') or [])
            except json.JSONDecodeError:
                continue
    reasons = Counter(r for r in map(classify_attempt, attempts) if r)
    ok = [e for e in records if e.ok]

    # Step fields: those the prompt declares (minus keywords) plus any seen in the ledger
    expected = {f for p in prompts for f in OBJECT_PROMPT_FIELDS.get(p, []) if f != KEYWORDS_FIELD}
    seen = {k for e in ok for k in (e.fields or {})}
    field_rates = {}
    for f in sorted(expected | seen):
        if f in MAY_BE_EMPTY:
            filled = sum(1 for e in ok if isinstance((e.fields or {}).get(f), list))
        else:
            filled = sum(1 for e in ok if non_empty((e.fields or {}).get(f)))
        field_rates[f] = {'filled': filled, 'of': len(ok),
                          'rate': round(filled / len(ok), 4) if ok else None}

    latency_q = [sum(a.get('latency_s') or 0 for a in (e.attempt_log or [])) for e in records
                 if e.attempt_log]
    tokens = [a['completion_tokens'] for a in attempts if a.get('completion_tokens') is not None]
    reasoning = [len(a['reasoning']) if a.get('reasoning') else a.get('reasoning_len', 0)
                 for a in attempts if 'reasoning' in a or 'reasoning_len' in a]
    n_words = [len(e.words) for e in ok if e.words is not None]
    # Ledgers made before VALIDATION_VERSION 2 (no validation_version in .meta.json) were
    # not checked for contamination: their counts are not 0 but unknown
    issue_fields = Counter(f for e in ok for f in (e.field_issues or {}))
    issues_checked = (gen.get('validation_version') or 1) >= 2

    # The step fields expected come from today's prompt.py: flag ledgers made with another text
    prompt_changed = None
    if gen.get('prompt_sha256') and gen.get('prompt') in PROMPTS:
        now = hashlib.sha256(PROMPTS[gen['prompt']].encode('utf-8')).hexdigest()[:16]
        prompt_changed = now != gen['prompt_sha256']

    fail_rate = n_fail / n if n else None
    fail_pass = fail_rate is not None and fail_rate <= max_fail_rate
    fields_pass = all(v['rate'] is not None and v['rate'] >= min_field_rate
                      for v in field_rates.values())
    return {
        'ledger': str(path),
        'prompt': prompts[0] if len(prompts) == 1 else prompts,
        'dataset': (meta.get('topics') or {}).get('dataset'),
        'settings': {k: gen.get(k) for k in ('model', 'reasoning_effort', 'max_new_tokens', 'temperature',
                                             'seed', 'json_schema_sha256', 'prompt_sha256',
                                             'validation_version')
                     } if gen else None,
        'prompt_changed_since': prompt_changed,
        'queries': n,
        'failed_all': n_fail,
        'failed_all_rate': round(fail_rate, 4) if fail_rate is not None else None,
        'attempts_total': len(attempts),
        'attempt_failures': dict(sorted(reasons.items(), key=lambda kv: REASONS.index(kv[0]))),
        'attempts_per_query': stats([e.attempts for e in records]),
        'attempts_per_query_hist': dict(sorted(Counter(e.attempts for e in records).items())),
        'latency_s_per_query': stats(latency_q),
        'completion_tokens_per_attempt': stats(tokens),
        'reasoning_chars_per_attempt': stats(reasoning),
        'truncated_attempts': sum(1 for a in attempts if a.get('truncated')),
        'keywords_per_query': stats(n_words),
        'step_fields_filled': field_rates,
        'field_issues': {'checked': issues_checked,
                         'queries': sum(1 for e in ok if e.field_issues), 'of': len(ok),
                         'by_field': dict(sorted(issue_fields.items())),
                         'attempts': sum(1 for a in attempts if a.get('field_issues'))},
        'criteria': {'max_fail_rate': max_fail_rate, 'min_field_rate': min_field_rate,
                     'fail_rate_pass': fail_pass, 'fields_pass': fields_pass,
                     'pass': fail_pass and fields_pass},
    }


def _fmt(v: Any, digits: int = 1) -> str:
    if v is None:
        return '-'
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def to_markdown(rows: List[Dict[str, Any]]) -> str:
    c = rows[0]['criteria'] if rows else {}
    lines = ['# プロンプトの試行の集計', '',
             f"合格基準：3 回とも失敗した割合 ≤ {c.get('max_fail_rate', 0):.0%}、"
             f"手順の欄が空でない割合 ≥ {c.get('min_field_rate', 0):.0%}（成功したクエリが母数）。"
             '検索の性能は扱わない。', '',
             '| 台帳 | モデル | プロンプト | 推論の量 | 最大トークン | スキーマ | クエリ | 失敗（3 回とも） | 試行/クエリ | '
             '所要秒/クエリ 平均・中央値 | 出力トークン/試行 中央値 | 推論の字数/試行 中央値 | 打ち切り | 語数 中央値 | '
             '手順の欄が空でない割合 | 欄の混入（記録だけ） | 合否 |',
             '|' + '---|' * 17]
    for r in rows:
        s = r['settings'] or {}
        mark = ' ※' if r.get('prompt_changed_since') else ''
        fields = ', '.join(f"{k} {v['filled']}/{v['of']}" for k, v in r['step_fields_filled'].items()) or '-'
        lat = r['latency_s_per_query']
        fi = r['field_issues']
        issues = '未検査' if not fi['checked'] else f"{fi['queries']}/{fi['of']}" + (
            f"（{', '.join(f'{k} {v}' for k, v in fi['by_field'].items())}）" if fi['by_field'] else '')
        lines.append(
            f"| `{Path(r['ledger']).name}` | {_fmt(s.get('model'))} | {r['prompt']}{mark} | {_fmt(s.get('reasoning_effort'))} | "
            f"{_fmt(s.get('max_new_tokens'))} | {'-' if not s else 'あり' if s.get('json_schema_sha256') else 'なし'} | "
            f"{r['queries']} | {r['failed_all']}（{_fmt((r['failed_all_rate'] or 0) * 100)}%） | "
            f"{_fmt(r['attempts_per_query']['mean'], 2)} | {_fmt(lat['mean'])}・{_fmt(lat['median'])} | "
            f"{_fmt(r['completion_tokens_per_attempt']['median'], 0)} | "
            f"{_fmt(r['reasoning_chars_per_attempt']['median'], 0)} | {r['truncated_attempts']} | "
            f"{_fmt(r['keywords_per_query']['median'], 0)} | {fields} | {issues} | "
            f"{'合格' if r['criteria']['pass'] else '不合格'} |")
    if any(r.get('prompt_changed_since') for r in rows):
        lines += ['', '※ 台帳の生成後に prompt.py の文面が変わっている（手順の欄は今の文面の欄名で数えている）。']
    lines += ['', '欄の混入：成功したクエリのうち、検索に使わない欄（B の query_analysis など）に別の欄や JSON が'
              '入っていたもの（field_issues）。失敗にはしない。validation_version 2 より前の台帳は調べていない（未検査）。']
    lines += ['', '## 失敗の理由（試行単位）', '',
              '| 台帳 | 試行 | ' + ' | '.join(REASONS) + ' |', '|' + '---|' * (len(REASONS) + 2)]
    for r in rows:
        af = r['attempt_failures']
        lines.append(f"| `{Path(r['ledger']).name}` | {r['attempts_total']} | "
                     + ' | '.join(str(af.get(k, 0)) for k in REASONS) + ' |')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ledgers', nargs='+', type=Path, help='expansions_<run>.jsonl files')
    ap.add_argument('--out', type=Path, required=True,
                    help='Output prefix: writes <out>.md and <out>.json')
    ap.add_argument('--max-fail-rate', type=float, default=DEFAULT_MAX_FAIL_RATE,
                    help='Max share of queries failing every attempt (default 0.02)')
    ap.add_argument('--min-field-rate', type=float, default=DEFAULT_MIN_FIELD_RATE,
                    help='Min share of successful queries with each step field filled (default 0.95)')
    args = ap.parse_args(argv)

    rows = []
    for path in args.ledgers:
        if not path.exists():
            sys.exit(f"✗ No such ledger: {path}")
        rows.append(summarize(path, args.max_fail_rate, args.min_field_rate))

    md = to_markdown(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # with_name, not with_suffix: a prefix like pilot_effort.low must not lose '.low'
    md_path, json_path = args.out.with_name(args.out.name + '.md'), args.out.with_name(args.out.name + '.json')
    md_path.write_text(md, encoding='utf-8')
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(md)
    print(f"✓ {md_path}\n✓ {json_path}")


if __name__ == '__main__':
    main()
