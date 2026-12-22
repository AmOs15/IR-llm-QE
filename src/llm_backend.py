#!/usr/bin/env python3
"""
LLM backends for query expansion (Mac / RTX switch)

03_gpt_expand.py only needs one thing from an LLM: given system + user
messages, return the final output text with the reasoning part removed.
This module hides how each runtime does that.

Backends:
- ollama       : Mac (Metal) via Ollama's OpenAI-compatible API, model gpt-oss:20b
                 (another pulled model with --model in 03_gpt_expand.py)
- transformers : RTX (CUDA) via transformers pipeline, model openai/gpt-oss-20b (MXFP4)

Self-check (no data / index needed):
    uv run python src/llm_backend.py --backend auto --probe --prompt cot_agr
"""

import argparse
import json
import os
import platform
import sys
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

from qe_common import machine_name


# OLLAMA_BASE_URL lets the script talk to Ollama on another machine (e.g. the RTX
# server). The generating machine is then the server: describe() records its
# Ollama version and model digest, not the client's.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = "gpt-oss:20b"
TRANSFORMERS_MODEL = "openai/gpt-oss-20b"

# gpt-oss harmony format: the final channel follows this marker in raw text
HARMONY_FINAL_MARKER = "assistantfinal"

BACKEND_CHOICES = ("auto", "ollama", "transformers")
# gpt-oss reasoning levels. None = do not send (the model's default, as in E1)
REASONING_EFFORTS = ("low", "medium", "high")


@dataclass(frozen=True)
class LLMResult:
    text: str                 # Final output channel only (contract for all backends)
    reasoning: Optional[str]  # CoT, when the backend returns it separately
    raw: str                  # Raw text returned by the backend
    truncated: bool = False   # Hit max_new_tokens (reasoning counts toward the budget)
    completion_tokens: Optional[int] = None  # Output tokens incl. reasoning, when reported


class LLMBackend(Protocol):
    name: str
    model: str

    def generate(self, system: str, user: str, *, temperature: float, max_new_tokens: int,
                 seed: Optional[int] = None, reasoning_effort: Optional[str] = None,
                 json_schema: Optional[Dict[str, Any]] = None) -> LLMResult: ...

    def describe(self) -> dict: ...

    def unload(self) -> None: ...


# ==========================================
# Ollama (Mac / Metal)
# ==========================================
class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL):
        from openai import OpenAI

        self.model = model
        self.base_url = base_url
        self.client = OpenAI(base_url=f"{base_url}/v1", api_key="ollama")

    def generate(self, system: str, user: str, *, temperature: float, max_new_tokens: int,
                 seed: Optional[int] = None, reasoning_effort: Optional[str] = None,
                 json_schema: Optional[Dict[str, Any]] = None) -> LLMResult:
        # temperature must be explicit: Ollama's default comes from each model's
        # Modelfile (1 for gpt-oss:20b, 0.8 otherwise), transformers' from
        # generation_config. Leaving it out lets the decoding drift silently.
        #
        # seed: Ollama's output depends on the seed AND on what is left in its
        # prompt KV cache from earlier requests (verified 2026-12-08, see
        # results/2026-12-08/README.md). A seed reproduces a run only when the
        # model is freshly loaded and the same requests are sent in the same order.
        #
        # reasoning_effort: gpt-oss's low / medium / high. Fix it for every prompt in
        # a comparison, or a prompt with more steps may simply think longer.
        # json_schema: constrained decoding of the final answer (Ollama structured
        # outputs), to cut parse failures.
        kwargs: Dict[str, Any] = {}
        if seed is not None:
            kwargs["seed"] = seed
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "expansion", "schema": json_schema, "strict": True},
            }
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_new_tokens,
            **kwargs,
        )
        choice = response.choices[0]
        # Ollama puts the final channel in content and the CoT in message.reasoning
        content = choice.message.content or ""
        reasoning = getattr(choice.message, "reasoning", None)
        usage = getattr(response, "usage", None)
        return LLMResult(
            text=content.strip(), reasoning=reasoning, raw=content,
            truncated=choice.finish_reason == "length",
            completion_tokens=getattr(usage, "completion_tokens", None))

    def _get_json(self, path: str) -> Optional[dict]:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=5) as resp:
                return json.load(resp)
        except Exception:
            return None

    def describe(self) -> dict:
        """
        Where and with what the generation runs. The same seed gives different
        outputs on another machine, Ollama version or model build (Metal vs CUDA),
        so a run must not mix them: compare these fields before resuming.
        """
        version = (self._get_json("/api/version") or {}).get("version")
        tags = (self._get_json("/api/tags") or {}).get("models", [])
        digest = next((m.get("digest") for m in tags if m.get("name") == self.model), None)
        return {"backend": self.name, "model": self.model, "base_url": self.base_url,
                "client_host": machine_name(), "ollama_version": version,
                "model_digest": digest}

    def unload(self) -> None:
        """
        Unload the model from Ollama so the next request starts from an empty
        KV cache (same effect as `ollama stop <model>`), and wait until it is gone.
        """
        import socket
        import time
        import urllib.error
        # While Ollama unloads a big model (e.g. qwen3.8:27b, 19 GB) its API can
        # answer slowly. A slow or dropped answer is not a failure here: retry
        # until a wall-clock deadline instead of crashing the run.
        transient = (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError)
        request_attempts, request_timeout = 3, 120
        poll_timeout, deadline_s = 30, 180

        body = json.dumps({"model": self.model, "keep_alive": 0}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/generate", data=body,
            headers={"Content-Type": "application/json"})
        for attempt in range(1, request_attempts + 1):
            try:
                with urllib.request.urlopen(req, timeout=request_timeout) as resp:
                    resp.read()
                break
            except transient as e:
                if attempt == request_attempts:
                    raise SystemExit(f"✗ Could not ask Ollama to unload {self.model} "
                                     f"after {request_attempts} attempts ({e})")
                print(f"⚠ Unload request for {self.model} failed ({e}); "
                      f"retrying ({attempt}/{request_attempts})")
                time.sleep(1)

        deadline = time.monotonic() + deadline_s
        answered, last_error = False, None
        while True:
            try:
                with urllib.request.urlopen(f"{self.base_url}/api/ps",
                                            timeout=poll_timeout) as resp:
                    loaded = [m.get("name") for m in json.load(resp).get("models", [])]
            except transient as e:
                last_error = e
            else:
                answered = True
                if self.model not in loaded:
                    print(f"✓ Unloaded {self.model} from Ollama (next request loads it fresh)")
                    return
            if time.monotonic() >= deadline:
                break
            time.sleep(1)
        if not answered:
            raise SystemExit(f"✗ Ollama did not answer /api/ps for {deadline_s} s "
                             f"while unloading {self.model} ({last_error})")
        raise SystemExit(f"✗ {self.model} is still loaded in Ollama after {deadline_s} s")


# ==========================================
# transformers (RTX / CUDA)
# ==========================================
class TransformersBackend:
    name = "transformers"

    def __init__(self, model: str = TRANSFORMERS_MODEL):
        if platform.system() == "Darwin":
            raise SystemExit(
                "✗ --backend transformers is not supported on macOS.\n"
                "  gpt-oss-20b ships as MXFP4, which needs CUDA; on Mac it is expanded\n"
                "  to bf16 (~48 GB) and runs out of MPS memory. Use --backend ollama.")

        from transformers import pipeline

        self.model = model
        print(f"Loading {model} (MXFP4 on CUDA)...")
        self.generator = pipeline(
            "text-generation",
            model=model,
            dtype="auto",
            device_map="auto",
        )

    def generate(self, system: str, user: str, *, temperature: float, max_new_tokens: int,
                 seed: Optional[int] = None, reasoning_effort: Optional[str] = None,
                 json_schema: Optional[Dict[str, Any]] = None) -> LLMResult:
        if reasoning_effort is not None or json_schema is not None:
            raise SystemExit("✗ --reasoning-effort and JSON schemas are only implemented for "
                             "--backend ollama (also on the RTX server)")
        if seed is not None:
            from transformers import set_seed
            set_seed(seed)
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            # Passing temperature with do_sample=False triggers a warning
            kwargs["temperature"] = temperature

        outputs = self.generator(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        raw = outputs[0]["generated_text"][-1]["content"]

        # Raw harmony text: "<analysis>...assistantfinal<final>"
        if HARMONY_FINAL_MARKER in raw:
            reasoning, text = raw.split(HARMONY_FINAL_MARKER, 1)
            return LLMResult(text=text.strip(), reasoning=reasoning, raw=raw)
        # No final channel: generation stopped inside the reasoning.
        # Keep the old behaviour of parsing the raw text, but flag it.
        return LLMResult(text=raw.strip(), reasoning=None, raw=raw, truncated=True)

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model, "client_host": machine_name()}

    def unload(self) -> None:
        """Nothing to unload: the pipeline lives in this process."""


# ==========================================
# Backend resolution
# ==========================================
def ollama_has_model(model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL, timeout: float = 2.0) -> bool:
    """True if Ollama is reachable and has `model` pulled."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
            tags = json.load(resp)
    except Exception:
        return False
    return any(m.get("name") == model for m in tags.get("models", []))


def ollama_model_tag(model: str) -> str:
    """
    The model name as Ollama lists it (/api/tags, /api/ps): with its tag, ':latest' when
    none is given. Without it the has-model check, the digest in describe() and unload()
    would not find the model.
    """
    return model if ':' in model.rsplit('/', 1)[-1] else model + ':latest'


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def resolve_backend_name(requested: str, ollama_model: str = OLLAMA_MODEL) -> str:
    """
    Resolve --backend auto to a concrete backend.

    1. CUDA available              -> transformers (same path as the 2025 RTX runs)
    2. Ollama has `ollama_model`   -> ollama
    3. otherwise                   -> SystemExit with how to fix it
    """
    if requested != "auto":
        return requested

    if cuda_available():
        return "transformers"
    if ollama_has_model(ollama_model_tag(ollama_model)):
        return "ollama"

    raise SystemExit(
        "✗ No LLM backend available.\n"
        f"  Mac : ollama serve  (and: ollama pull {ollama_model})\n"
        "  RTX : uv sync --extra cuda")


def create_backend(requested: str = "auto", model: Optional[str] = None) -> LLMBackend:
    """
    Create a backend; the resolved choice is always printed.

    model: the Ollama model tag (None = OLLAMA_MODEL). The transformers backend only
    runs TRANSFORMERS_MODEL: its output split (HARMONY_FINAL_MARKER) is gpt-oss's
    harmony format, so any other model is refused (None or TRANSFORMERS_MODEL = ok).
    """
    name = resolve_backend_name(requested, model or OLLAMA_MODEL)
    print(f"LLM backend: {name}" + (" (resolved from auto)" if requested == "auto" else ""))

    if name == "ollama":
        model = ollama_model_tag(model or OLLAMA_MODEL)
        if not ollama_has_model(model):
            raise SystemExit(
                f"✗ Ollama is not reachable at {OLLAMA_BASE_URL} or {model} is not pulled.\n"
                f"  Run: ollama serve  /  ollama pull {model}")
        return OllamaBackend(model)
    if name == "transformers":
        if model not in (None, TRANSFORMERS_MODEL):
            raise SystemExit(
                f"✗ --model {model}: the transformers backend only runs {TRANSFORMERS_MODEL} "
                "(it parses gpt-oss's harmony output). For other models pass --backend ollama")
        return TransformersBackend()
    raise SystemExit(f"✗ Unknown backend: {name}")


# ==========================================
# Self-check
# ==========================================
def probe(backend_name: str, prompt_name: str, query: str, max_new_tokens: int, temperature: float,
          model: Optional[str] = None) -> int:
    """Run one expansion and show what the backend returned and how it parses."""
    from prompt import PROMPTS
    from query_expansion import parse_llm_output

    backend = create_backend(backend_name, model)
    print(f"describe : {backend.describe()}")
    print(f"prompt   : {prompt_name}")
    print(f"query    : {query}")

    result = backend.generate(
        PROMPTS[prompt_name], query,
        temperature=temperature, max_new_tokens=max_new_tokens)
    words = parse_llm_output(result.text)

    print(f"truncated: {result.truncated}  (max_new_tokens={max_new_tokens}, temperature={temperature})")
    print(f"reasoning: {'yes' if result.reasoning else 'no'} ({len(result.reasoning or '')} chars)")
    print(f"text     : {result.text[:500]}")
    print(f"parsed   : {words}")
    return 0 if words is not None else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backend', choices=BACKEND_CHOICES, default='auto')
    parser.add_argument('--probe', action='store_true', help="Run one expansion as a self-check")
    parser.add_argument('--prompt', default='cot_agr', help="Prompt name in prompt.PROMPTS")
    parser.add_argument('--query', default="日本テレビ系列『ZIP!』の初代の司会は誰ですか？")
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--model', default=None,
                        help=f"Ollama model tag (default: {OLLAMA_MODEL}); transformers runs {TRANSFORMERS_MODEL} only")
    args = parser.parse_args()

    if not args.probe:
        print(f"Resolved backend: {resolve_backend_name(args.backend, args.model or OLLAMA_MODEL)}")
        return 0
    return probe(args.backend, args.prompt, args.query, args.max_new_tokens, args.temperature, args.model)


if __name__ == "__main__":
    sys.exit(main())
