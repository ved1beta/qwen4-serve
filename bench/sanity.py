"""Three hand-checkable prompts: catches garbage output (wrong weights, broken kernels) before spending on GSM8K.
Also checks the thinking switch: with thinking off there must be no reasoning text, or every benchmark that assumes
"300 output tokens of answer" is silently measuring something else."""

import requests

PROMPTS = [  # (prompt, expected substring, thinking on?)
    ("What is 17 times 24? Reply with just the number.", "408", False),
    ("What is the capital of Australia? One word.", "Canberra", False),
    ("If a train leaves at 3:40 pm and the trip takes 2 hours 35 minutes, when does it arrive?", "6:15", True),
]


def run_sanity(base_url: str, model: str) -> list[dict]:
    results = []
    for prompt, expect, thinking in PROMPTS:
        r = requests.post(f"{base_url}/v1/chat/completions", timeout=300, json={
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": thinking},
        })
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        ok = expect.lower() in content.lower() and (thinking or not reasoning)
        results.append({"prompt": prompt, "thinking": thinking, "content": content[-300:],
                        "reasoning_chars": len(reasoning), "pass": ok})
    return results
