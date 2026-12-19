#!/usr/bin/env python3
import argparse, json, re
from pathlib import Path
from typing import Dict, Optional, List, Any

from vllm import LLM, SamplingParams  # vLLM offline inference :contentReference[oaicite:5]{index=5}
from transformers import AutoTokenizer

from prompt import PROMPT_SIMPLE_TEMPLATE, PROMPT_COT_AGR_TEMPLATE, PROMPT_COT_VIRTUAL_ANSWER_TEMPLATE, AGR_REASONING_SYSTEM_PROMPT


LLM_MODEL_NAME = "openai/gpt-oss-20b"
LLM_SYSTEM_PROMPT = PROMPT_SIMPLE_TEMPLATE

def load_topics(topics_file: Path) -> Dict[str, str]:
    """
    Load dev topics (queries) from TSV file.

    Args:
        topics_file: Path to topics.dev.tsv

    Returns:
        Dictionary mapping query_id to query text
    """
    topics = {}

    with open(topics_file, 'r', encoding='utf-8') as f:
        # Skip header
        next(f)

        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                query_id = parts[0]
                query_text = parts[1]
                topics[query_id] = query_text

    return topics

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)   # バッチ（OOMしたら下げる）
    args = ap.parse_args()

    topics = load_topics(args.topics)

    # tokenizerで chat prompt を文字列化（messages→prompt）
    tok = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)

    prompts = []
    qids = []
    for qid, q in topics.items():
        messages = [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)
        qids.append(qid)

    llm = LLM(model=LLM_MODEL_NAME)
    # 現状設定を維持（max_new_tokens=16384 → vLLMでは max_tokens）
    sp = SamplingParams(
        temperature=0.4,
        max_tokens=16384,
    )  # :contentReference[oaicite:6]{index=6}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as wf:
        # chunkingして安全に回す
        for i in range(0, len(prompts), args.batch):
            chunk_prompts = prompts[i:i+args.batch]
            chunk_qids = qids[i:i+args.batch]

            outputs = llm.generate(chunk_prompts, sp)  # バッチ生成 :contentReference[oaicite:7]{index=7}
            for qid, out in zip(chunk_qids, outputs):
                # 1件に複数候補がある場合もあるが、ここでは先頭を採用
                gen_text = out.outputs[0].text

                # あなたのパーサに合わせる（JSON配列を抽出）
                words = parse_llm_output(gen_text)
                rec: Dict[str, Any] = {
                    "query_id": qid,
                    "raw": gen_text,
                    "success": words is not None,
                    "word_list": words,
                }
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
