"""
LLM query expansion: prompt -> backend -> parsed word list -> expanded query.

Used by 03_gpt_expand.py. The LLM runtime itself lives in llm_backend.py.
"""

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llm_backend import LLMBackend
from qe_common import load_meta, meta_path  # noqa: F401  (re-exported for 03_gpt_expand)
from prompt import OBJECT_PROMPT_FIELDS, OBJECT_PROMPTS, PASSAGE_PROMPTS


# Sampling at T=1.0, same as the 2025 RTX runs: gpt-oss-20b's generation_config
# sets do_sample=true and transformers defaults temperature to 1.0.
# Greedy (0.0) makes gpt-oss loop in its reasoning until max_new_tokens runs out.
DEFAULT_TEMPERATURE = 1.0
# Covers reasoning + final output. Same value as the 2025 runs.
DEFAULT_MAX_NEW_TOKENS = 2048
# With sampling each retry is a fresh draw, so retries do help with parse failures.
DEFAULT_MAX_RETRIES = 3
# Expansion records are fsync'ed every N queries
FLUSH_EVERY = 20
# Each attempt gets its own seed: seed * SEED_STRIDE + attempt. With one fixed
# seed a retry right after a failure sees the same prompt cache and repeats the
# same output from the 2nd attempt on (verified 2026-12-08).
SEED_STRIDE = 1000
OUTPUT_TAG_RE = re.compile(r'<output>(.*?)</output>', re.DOTALL)
# A whole output wrapped in a Markdown fence: ```json ... ``` (tolerated for object prompts)
FENCE_RE = re.compile(r'^```[A-Za-z]*\s*\n?(.*?)\n?\s*```$', re.DOTALL)
# Key of the expansion words in an object prompt's output
KEYWORDS_FIELD = 'keywords'

# ------------------------------------------
# Contamination checks for object prompts (added 2026-12-19)
# ------------------------------------------
# gpt-oss sometimes writes 「」 instead of '"' to close a JSON string: the string never
# closes and the next field ends up INSIDE it, e.g. an answer ending in
# `…必要がある。」「keywords": ["運送委託", …]}` (results/2026-12-19/smoke/README.md).
# The JSON is still valid and the schema still holds, so only the content shows it.
#
# Policy: an attempt fails (and is retried) only when a part used for retrieval is
# contaminated: keywords (every object prompt) and answer (prompt C, the pseudo
# document of 05_decompose.py --expansion-source answer). Contamination of the other
# fields (b_steps' query_analysis / candidates / removed) is recorded in field_issues
# and the attempt stays ok.
#
# Bump VALIDATION_VERSION whenever these rules (or the parse rules) change: it is part
# of the generation settings in .meta.json, so a ledger is never resumed under other
# rules. Meta written before it existed has no validation_version (= version 1).
# FIELD_NAMES comes from prompt.OBJECT_PROMPT_FIELDS: a new field name changes the rules too.
VALIDATION_VERSION = 2
# Retrieval text fields besides keywords (qe_search.EXPANSION_SOURCES)
RETRIEVAL_TEXT_FIELDS = ('answer',)
# Every field name of the object prompts: keywords, query_analysis, candidates, removed, answer
FIELD_NAMES = sorted({f for fields in OBJECT_PROMPT_FIELDS.values() for f in fields})
_NAMES = '|'.join(FIELD_NAMES)
# A field name as an ASCII word (case-sensitive: the leaked names are always lowercase)
FIELD_NAME_RE = re.compile(rf'(?<![A-Za-z0-9_])(?:{_NAMES})(?![A-Za-z0-9_])')
# Keyword items (and the items of other list fields): JSON punctuation or a line break
ITEM_JSON_CHAR_RE = re.compile(r'[{}\[\]"\\\n\r]')
# 「」 used as string delimiters between two items: `」「`, `」, 「`
BRACKET_SEAM_RE = re.compile(r'」[\s,、，]*「')
# No expansion word of the smoke test was longer than 25 characters
MAX_KEYWORD_CHARS = 50
# Text fields, strong signatures (fail answer): a field name next to a quote or bracket
# and a colon (`」「candidates」:[`, `「keywords": [`), or JSON punctuation around an ASCII
# quote (`": [`, `", "`, `{"`, `"}`, an escaped `\"`), two closing brackets (`]}`).
# Checked on the decoded string, so the raw `\"` of a leak is a plain `"` here.
# 「」 alone is NOT a signature: quoting in normal prose (`「二輪車」「軽自動車」`) is legitimate.
TEXT_FIELD_LEAK_RE = re.compile(
    rf'[「『"]\s*(?:{_NAMES})\s*[」』"]?\s*[:：]|(?:{_NAMES})\s*[」』"]\s*[:：]')
TEXT_JSON_RE = re.compile(r'"\s*[:,]\s*["\[{]|[\[{]\s*"|"\s*[\]}]|[\]}]\s*[\]}]|\\"')
# Weak signature (recorded only): a 」 that closes nothing, directly followed by 「 — the
# model closed the JSON string with 」 and opened a new one (`知りたい。」「検索に…`)
SEAM_AFTER_UNMATCHED_RE = re.compile(r'[\s,、，:：]*「')


def _excerpt(text: str, start: int, end: int, context: int = 15) -> str:
    """The matched part of text with a little context, for the field_issues record."""
    s, e = max(0, start - context), min(len(text), end + context)
    return ('…' if s else '') + text[s:e] + ('…' if e < len(text) else '')


def item_issue(item: str) -> Optional[str]:
    """Why one keyword (or list item) looks like leaked JSON structure, None if it does not."""
    for rule, regex in (('JSON character', ITEM_JSON_CHAR_RE), ('「」 seam', BRACKET_SEAM_RE),
                        ('field name', FIELD_NAME_RE)):
        m = regex.search(item)
        if m:
            return f"{rule} {m.group(0)!r}"
    if len(item) > MAX_KEYWORD_CHARS:
        return f"longer than {MAX_KEYWORD_CHARS} chars"
    return None


def list_issue(items: List[Any]) -> Optional[str]:
    """First contaminated item of a list field (blank items are skipped, as in keywords)."""
    for i, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            continue
        reason = item_issue(item.strip())
        if reason:
            return f"item {i} {item.strip()[:60]!r}: {reason}"
    return None


def unmatched_seam(text: str) -> Optional[int]:
    """Position of the first 」 that closes no 「 and is followed by 「 (a string seam), else None."""
    depth = 0
    for i, ch in enumerate(text):
        if ch == '「':
            depth += 1
        elif ch == '」':
            if depth == 0:
                if SEAM_AFTER_UNMATCHED_RE.match(text, i + 1):
                    return i
            else:
                depth -= 1
    return None


def text_issue(text: str, strong_only: bool = False) -> Optional[str]:
    """
    Why a text field looks like leaked JSON structure, None if it does not.

    Strong signatures (TEXT_FIELD_LEAK_RE, TEXT_JSON_RE) mean another field or JSON was
    written into the string. The weak one (unmatched_seam: the model closed the JSON
    string with 」 and went on after a 「, e.g. `知りたい。」「検索に…`) may be the same
    text going on, so it is only reported when strong_only is False.
    """
    for rule, regex in (('field name', TEXT_FIELD_LEAK_RE), ('JSON', TEXT_JSON_RE)):
        m = regex.search(text)
        if m:
            return f"{rule}: {_excerpt(text, m.start(), m.end())!r}"
    if not strong_only:
        pos = unmatched_seam(text)
        if pos is not None:
            return f"unmatched 」「: {_excerpt(text, pos, pos + 2)!r}"
    return None


def find_field_issues(words: List[str], fields: Dict[str, Any]) -> Dict[str, str]:
    """{field: reason} for every field of an object output that looks contaminated."""
    issues = {}
    reason = list_issue(words)
    if reason:
        issues[KEYWORDS_FIELD] = reason
    for name, value in fields.items():
        if isinstance(value, str):
            reason = text_issue(value)
        elif isinstance(value, list):
            reason = list_issue(value)
        else:
            continue
        if reason:
            issues[name] = reason
    return issues


def attempt_seed(seed: Optional[int], attempt: int) -> Optional[int]:
    """LLM seed for one attempt (None when the run has no seed)."""
    return None if seed is None else seed * SEED_STRIDE + attempt


@dataclass
class Expansion:
    """Result of expanding one query (one JSONL line)."""
    query_id: str
    original: str
    words: Optional[List[str]]
    expanded: Optional[str]
    ok: bool
    attempts: int
    error: Optional[str]
    reasoning_len: int
    backend: str
    prompt: str
    # Added 2026-12-08; absent (None) in older JSONL files
    seed: Optional[int] = None                         # run seed (attempt seeds derive from it)
    attempt_log: Optional[List[Dict[str, Any]]] = None  # one entry per LLM attempt
    # Added 2026-12-19; None for array / passage prompts and in older JSONL files.
    # Object prompts (prompt.OBJECT_PROMPTS): every output field except keywords,
    # e.g. {"query_analysis": ..., "candidates": [...], "removed": [...]} for b_steps
    fields: Optional[Dict[str, Any]] = None
    # Added 2026-12-19 (VALIDATION_VERSION 2); None when nothing was found, for array /
    # passage prompts and in older JSONL files. {field: reason} for the fields of the
    # successful attempt that look contaminated without failing it: fields not used for
    # retrieval (e.g. b_steps' query_analysis), or only the weak signature in answer.
    # The attempt_log entries carry the same for every attempt.
    field_issues: Optional[Dict[str, str]] = None


def parse_llm_output(llm_response: str) -> Optional[List[str]]:
    """
    Parse LLM output to extract word list.

    Expected format: ["word1", "word2", "word3", ...]

    Args:
        llm_response: Raw LLM output text

    Returns:
        List of words if parsing succeeds, None otherwise
    """
    try:
        # cot_* prompts ask for the final array inside <output>...</output>; the
        # <thought> part before it may contain arrays too, so parse only the last
        # <output> block when there is one (D3). simple has no tags.
        outputs = OUTPUT_TAG_RE.findall(llm_response)
        if outputs:
            llm_response = outputs[-1]
        match = re.search(r'\[.*?\]', llm_response, re.DOTALL)
        if not match:
            return None

        json_str = match.group(0)
        word_list = json.loads(json_str)

        # Validate that it's a list of strings
        if isinstance(word_list, list) and all(isinstance(w, str) for w in word_list):
            return word_list

        return None

    except (json.JSONDecodeError, AttributeError):
        return None


def parse_passage_output(llm_response: str) -> Optional[List[str]]:
    """Parse a passage prompt's output (prompt D): the whole text is one element."""
    outputs = OUTPUT_TAG_RE.findall(llm_response)
    text = (outputs[-1] if outputs else llm_response).strip()
    text = " ".join(text.split())
    return [text] if text else None


def parse_object_output(llm_response: str) -> Tuple[Optional[List[str]], Optional[Dict[str, Any]],
                                                    Optional[str], Dict[str, str]]:
    """
    Parse and validate an object prompt's output: {"keywords": [...], <other fields>}.

    Surrounding whitespace and a ```json fence around the whole output are removed;
    anything else must be a single JSON object. Blank keyword items are dropped (not
    a failure) and the rest are stripped, as before 2026-12-19; the contamination
    checks (see VALIDATION_VERSION) look at the kept items.

    Returns:
        (words, fields, None, field_issues) on success: words are the keywords that are
        non-empty after stripping whitespace; fields are all the other keys;
        field_issues ({field: reason}, usually empty) lists contaminated fields that are
        not used for retrieval.
        (None, None, reason, field_issues) on failure, reason one of
        'empty output' / 'no JSON object' / 'no keywords' / 'keywords not a list of strings' /
        'empty keywords' / 'contaminated keywords' / 'contaminated answer'.
        field_issues is filled only once the keywords were read (the last three reasons).
    """
    text = llm_response.strip()
    fence = FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    if not text:
        return None, None, 'empty output', {}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, None, 'no JSON object', {}
    if not isinstance(obj, dict):
        return None, None, 'no JSON object', {}
    if KEYWORDS_FIELD not in obj:
        return None, None, 'no keywords', {}
    keywords = obj[KEYWORDS_FIELD]
    if not isinstance(keywords, list) or not all(isinstance(w, str) for w in keywords):
        return None, None, 'keywords not a list of strings', {}
    words = [w.strip() for w in keywords if w.strip()]
    fields = {k: v for k, v in obj.items() if k != KEYWORDS_FIELD}
    issues = find_field_issues(words, fields)
    if not words:
        return None, None, 'empty keywords', issues
    if KEYWORDS_FIELD in issues:
        return None, None, 'contaminated keywords', issues
    for name in RETRIEVAL_TEXT_FIELDS:
        value = fields.get(name)
        if isinstance(value, str) and text_issue(value, strong_only=True):
            return None, None, f'contaminated {name}', issues
    return words, fields, None, issues


def compose_query(original: str, words: List[str]) -> str:
    """Append expansion words to the original query."""
    return original + " " + " ".join(words)


def expand_query(
    query_id: str,
    query_text: str,
    backend: LLMBackend,
    system_prompt: str,
    prompt_name: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
) -> Expansion:
    """
    Expand query using LLM with retry mechanism.

    Args:
        query_id: Query ID
        query_text: Original query text
        backend: LLM backend
        system_prompt: System prompt text
        prompt_name: Prompt name recorded with the result
        max_retries: Maximum number of attempts
        max_new_tokens: Generation budget (reasoning + output)
        temperature: Sampling temperature (0 = greedy)
        seed: Run seed; attempt k uses attempt_seed(seed, k). None = no seed
        reasoning_effort: gpt-oss reasoning level (None = model default)
        json_schema: Constrain the final answer to this JSON schema (None = free text)

    Returns:
        Expansion (ok=False when every attempt failed)
    """
    error_msg = "Max retries exceeded"
    reasoning_len = 0
    attempt_log: List[Dict[str, Any]] = []
    passage = prompt_name in PASSAGE_PROMPTS
    is_object = prompt_name in OBJECT_PROMPTS
    parse = parse_passage_output if passage else parse_llm_output

    for attempt in range(1, max_retries + 1):
        a_seed = attempt_seed(seed, attempt)
        log = {'attempt': attempt, 'seed': a_seed}
        attempt_log.append(log)
        t0 = time.perf_counter()
        try:
            result = backend.generate(
                system_prompt, query_text,
                temperature=temperature, max_new_tokens=max_new_tokens, seed=a_seed,
                reasoning_effort=reasoning_effort, json_schema=json_schema)
            reasoning_len = len(result.reasoning or "")
            # reasoning: the hidden CoT (Ollama's message.reasoning). gpt-oss thinks
            # there instead of in <thought>, so it is the only record of whether a
            # prompt's steps were followed. Added 2026-12-19; absent in older JSONL.
            log.update(completion_tokens=result.completion_tokens, truncated=result.truncated,
                       reasoning_len=reasoning_len, latency_s=round(time.perf_counter() - t0, 3),
                       raw_output=result.raw, reasoning=result.reasoning)

            fields = None
            issues: Dict[str, str] = {}
            if is_object:
                word_list, fields, reason, issues = parse_object_output(result.text)
                if issues:
                    log['field_issues'] = issues
            else:
                # Array / passage prompts (E1) are not checked for contamination: their
                # keywords legitimately contain '"' (`Edward Thompson "Ned"`) or long
                # English phrases, and their behaviour must stay as in E1
                word_list = parse(result.text)
                reason = ("empty output" if passage or not result.text.strip()
                          else "no JSON array")
            if word_list is None:
                if result.truncated:
                    reason = f"truncated at {max_new_tokens} tokens"
                error_msg = f"Failed to parse LLM output: {reason} (attempt {attempt}/{max_retries})"
                log.update(status='parse_error', error=reason)
                continue
            log['status'] = 'ok'

            return Expansion(
                query_id=query_id,
                original=query_text,
                words=word_list,
                expanded=compose_query(query_text, word_list),
                ok=True,
                attempts=attempt,
                error=None,
                reasoning_len=reasoning_len,
                backend=backend.name,
                prompt=prompt_name,
                seed=seed,
                attempt_log=attempt_log,
                fields=fields,
                field_issues=issues or None,
            )

        except Exception as e:
            error_msg = f"LLM generation error: {str(e)} (attempt {attempt}/{max_retries})"
            log.update(status='api_error', error=str(e)[:500],
                       latency_s=round(time.perf_counter() - t0, 3))

    return Expansion(
        query_id=query_id,
        original=query_text,
        words=None,
        expanded=None,
        ok=False,
        attempts=max_retries,
        error=error_msg,
        reasoning_len=reasoning_len,
        backend=backend.name,
        prompt=prompt_name,
        seed=seed,
        attempt_log=attempt_log,
    )


# ==========================================
# Expansion records (JSONL, one query per line)
# ==========================================
class ExpansionWriter:
    """
    Append expansions to a JSONL file as they are produced.

    Open it before the expensive loop so a crash keeps everything done so far;
    the file can be passed back via --expansions-in to resume or replay.
    """

    def __init__(self, path: Path, flush_every: int = FLUSH_EVERY):
        self.path = path
        self.flush_every = flush_every
        self.count = 0
        self.f = open(path, 'a', encoding='utf-8')

    def write(self, expansion: Expansion) -> None:
        self.f.write(json.dumps(asdict(expansion), ensure_ascii=False) + '\n')
        self.count += 1
        # Always sync the first record so a broken setup shows up immediately
        if self.count == 1 or self.count % self.flush_every == 0:
            self.sync()

    def sync(self) -> None:
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self) -> None:
        self.sync()
        self.f.close()

    def __enter__(self) -> "ExpansionWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_expansions(path: Path) -> Dict[str, Expansion]:
    """
    Load expansion records written by ExpansionWriter.

    A truncated last line (crash mid-write) is ignored.

    Returns:
        Dictionary mapping query_id to Expansion (later lines win)
    """
    expansions = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = Expansion(**json.loads(line))
            except (json.JSONDecodeError, TypeError) as e:
                print(f"⚠ Ignoring malformed line {line_no} in {path}: {e}")
                continue
            expansions[record.query_id] = record
    return expansions
