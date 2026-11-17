"""
LLM query expansion: prompt -> backend -> parsed word list -> expanded query.

Used by 03_gpt_expand.py. The LLM runtime itself lives in llm_backend.py.
"""

import json
import re
from dataclasses import dataclass
from typing import List, Optional

from llm_backend import LLMBackend


# Greedy decoding on every backend so Mac (ollama) and RTX (transformers) runs are comparable
GREEDY_TEMPERATURE = 0.0
# Covers reasoning + final output. Same value as the 2025 runs; greedy gpt-oss
# sometimes loops in its reasoning and exhausts it (then the query is skipped).
DEFAULT_MAX_NEW_TOKENS = 2048
# Greedy decoding returns the same output for the same request, so many retries
# only help with transient errors (e.g. a dropped connection).
DEFAULT_MAX_RETRIES = 3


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
        # Try to find JSON array pattern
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


def compose_query(original: str, words: List[str]) -> str:
    """Append expansion words to the original query."""
    return original + " " + " ".join(words)


def expand_query(
    query_id: str,
    query_text: str,
    backend: LLMBackend,
    system_prompt: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
) -> Expansion:
    """
    Expand query using LLM with retry mechanism.

    Args:
        query_id: Query ID
        query_text: Original query text
        backend: LLM backend
        system_prompt: System prompt text
        max_retries: Maximum number of attempts
        max_new_tokens: Generation budget (reasoning + output)

    Returns:
        Expansion (ok=False when every attempt failed)
    """
    error_msg = "Max retries exceeded"
    reasoning_len = 0

    for attempt in range(1, max_retries + 1):
        try:
            result = backend.generate(
                system_prompt, query_text,
                temperature=GREEDY_TEMPERATURE, max_new_tokens=max_new_tokens)
            reasoning_len = len(result.reasoning or "")

            word_list = parse_llm_output(result.text)
            if word_list is None:
                reason = f"truncated at {max_new_tokens} tokens" if result.truncated else "no JSON array"
                error_msg = f"Failed to parse LLM output: {reason} (attempt {attempt}/{max_retries})"
                continue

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
            )

        except Exception as e:
            error_msg = f"LLM generation error: {str(e)} (attempt {attempt}/{max_retries})"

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
    )
