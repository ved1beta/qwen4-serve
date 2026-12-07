"""GSM8K accuracy gate (full test split, zero-shot, thinking off, greedy, seed 0). Same client for both engines.

Gate: a config fails if accuracy is more than 1.0 point below the BF16 reference (vLLM, BF16 checkpoint).
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import requests
from datasets import load_dataset

from common import NO_THINK

PROMPT = ("Solve the following math problem step by step. "
          "Finish with a final line of the form 'The answer is N'.\n\n{q}")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract(text: str) -> str | None:
    m = re.search(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    nums = [m.group(1)] if m else NUM.findall(text)
    if not nums:
        return None
    s = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def run_gsm8k(base_url: str, model: str, n: int = 1319, concurrency: int = 64, out_path: str | None = None) -> dict:
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(n))

    def one(row):
        r = requests.post(f"{base_url}/v1/chat/completions", timeout=600, json={
            "model": model, "messages": [{"role": "user", "content": PROMPT.format(q=row["question"])}],
            "temperature": 0.0, "seed": 0, "max_tokens": 1024, "chat_template_kwargs": NO_THINK,
        })
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"].get("content") or ""
        gold = extract(row["answer"].split("####")[-1])
        pred = extract(text)
        return {"gold": gold, "pred": pred, "ok": pred == gold,
                "completion_tokens": body.get("usage", {}).get("completion_tokens"), "text": text}

    with ThreadPoolExecutor(concurrency) as ex:
        rows = list(ex.map(one, ds))
    acc = sum(r["ok"] for r in rows) / len(rows)
    if out_path:
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {"n": len(rows), "accuracy": round(acc, 4), "unparsed": sum(r["pred"] is None for r in rows)}
