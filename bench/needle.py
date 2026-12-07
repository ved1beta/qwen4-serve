"""Long-context quality check: needle-in-a-haystack at ~32k tokens (RULER-style single-key retrieval).

Why this one matters more than usual for Qwen4: its full-attention layers are *sparse*. An indexer picks at most
2048 of the ~32k context tokens per query (512 blocks x 4 tokens). Retrieval works only if the indexer selects the
block holding the needle. GSM8K prompts are ~150 tokens, so they never exercise this path, and an indexer precision
change (e.g. --qsa-indexer-dtype fp8_e4m3, --attention-config.indexer_kv_dtype fp8) could break it unseen there.

Haystack: deterministic filler sentences; a 7-digit "access code" for a named city is inserted at a fixed depth.
Grid: DEPTHS x N_KEYS cases, greedy, thinking off. Score: exact 7-digit match in the answer.
"""

import random
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from common import NO_THINK

DEPTHS = [0.05, 0.25, 0.5, 0.75, 0.95]
CITIES = ["Lisbon", "Nairobi", "Osaka", "Quito", "Tallinn", "Hobart", "Recife", "Tromso"]
SUBJECTS = ["The committee", "A river barge", "The old lighthouse", "Every winter market", "The archive clerk",
            "A quiet orchard", "The night train", "The glassblower"]
VERBS = ["recorded", "noticed", "described", "ignored", "painted", "measured", "repaired", "forgot"]
OBJECTS = ["the shape of the harbour", "a ledger of grain prices", "the colour of the evening fog",
           "three unanswered letters", "the slope of the northern road", "a crate of brass hinges",
           "the timetable for the ferry", "the weight of the bell"]


def filler(rng: random.Random, n_sent: int) -> list[str]:
    return [f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} on day {rng.randint(1, 900)}."
            for _ in range(n_sent)]


def build_case(tok, target_tokens: int, depth: float, city: str, code: str, seed: int) -> str:
    rng = random.Random(seed)
    # ~12 tokens per filler sentence; calibrate with the real tokenizer so the prompt lands at target_tokens
    sents = filler(rng, target_tokens // 12)
    while len(tok.encode(" ".join(sents))) > target_tokens - 200:
        sents = sents[: int(len(sents) * 0.97)]
    needle = f"The access code for {city} is {code}."
    sents.insert(int(len(sents) * depth), needle)
    return (" ".join(sents) + f"\n\nWhat is the access code for {city}? Reply with just the 7-digit code.")


def run_needle(base_url: str, model: str, tokenizer, target_tokens: int = 32768, n_keys: int = 4,
               concurrency: int = 8) -> dict:
    cases = []
    for i, depth in enumerate(DEPTHS):
        for k in range(n_keys):
            rng = random.Random(1000 * i + k)
            city, code = rng.choice(CITIES), str(rng.randint(1_000_000, 9_999_999))
            cases.append({"depth": depth, "city": city, "code": code,
                          "prompt": build_case(tokenizer, target_tokens, depth, city, code, seed=1000 * i + k)})

    def one(c):
        r = requests.post(f"{base_url}/v1/chat/completions", timeout=600, json={
            "model": model, "messages": [{"role": "user", "content": c["prompt"]}], "temperature": 0.0,
            "seed": 0, "max_tokens": 32, "chat_template_kwargs": NO_THINK})
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"].get("content") or ""
        got = re.findall(r"\d{7}", text)
        return {"depth": c["depth"], "city": c["city"], "code": c["code"], "answer": text[:80],
                "prompt_tokens": body.get("usage", {}).get("prompt_tokens"), "ok": bool(got) and got[-1] == c["code"]}

    with ThreadPoolExecutor(concurrency) as ex:
        rows = list(ex.map(one, cases))
    by_depth = {d: sum(r["ok"] for r in rows if r["depth"] == d) / n_keys for d in DEPTHS}
    return {"n": len(rows), "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 4), "by_depth": by_depth,
            "prompt_tokens_mean": round(sum(r["prompt_tokens"] or 0 for r in rows) / len(rows)), "rows": rows}
