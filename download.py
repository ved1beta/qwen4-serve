"""CPU-only download into the shared HF-cache volume (no GPU spend): both checkpoints + the GSM8K test split.
Separate app from modal_app.py because `modal run` builds every image in an app before running anything.

    ./mx run download.py
"""

import os

import modal

REPOS = ["Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B"]  # 60.2 GB + 113.6 GB
HF_CACHE = "/hf"  # must match modal_app.HF_CACHE (BREAK-001)

app = modal.App("qwen4-download")
hf_cache = modal.Volume.from_name("qwen4-hf-cache", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]", "datasets")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": HF_CACHE}))


@app.function(image=image, volumes={HF_CACHE: hf_cache}, timeout=2 * 60 * 60, cpu=8, memory=8 * 1024,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def download(repo: str):
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo)
    hf_cache.commit()
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    print(f"{repo} -> {path} ({total / 1e9:.1f} GB)")
    return total


@app.function(image=image, volumes={HF_CACHE: hf_cache}, timeout=20 * 60)
def download_gsm8k():
    from datasets import load_dataset

    print(load_dataset("openai/gsm8k", "main", split="test"))
    hf_cache.commit()


SHAREGPT = ("anon8231489123/ShareGPT_Vicuna_unfiltered", "192ab2185289094fc556ec8ce5ce1e8e587154ca",
            "ShareGPT_V3_unfiltered_cleaned_split.json")
POOL = f"{HF_CACHE}/prompts/sharegpt_texts.jsonl"  # must match bench/loadtest.POOL


@app.function(image=image, volumes={HF_CACHE: hf_cache}, timeout=30 * 60, cpu=4, memory=16 * 1024)
def prep_sharegpt(n_keep: int = 30000):
    """Real-text prompt pool for the load test: one line per conversation, turns joined as User:/Assistant:."""
    import json
    import random

    from huggingface_hub import hf_hub_download

    repo, rev, fname = SHAREGPT
    data = json.load(open(hf_hub_download(repo, fname, repo_type="dataset", revision=rev)))
    seen, texts = set(), []
    for conv in data:
        turns = [t.get("value", "").strip() for t in conv.get("conversations", [])]
        roles = ["User" if t.get("from") == "human" else "Assistant" for t in conv.get("conversations", [])]
        text = "\n\n".join(f"{r}: {t}" for r, t in zip(roles, turns) if t)
        key = text[:300]
        if len(text) >= 1000 and key not in seen:
            seen.add(key)
            texts.append(text)
    random.Random(0).shuffle(texts)
    texts = texts[:n_keep]
    os.makedirs(os.path.dirname(POOL), exist_ok=True)
    with open(POOL, "w") as f:
        for t in texts:
            f.write(json.dumps(t) + "\n")
    hf_cache.commit()
    print(f"{len(data)} conversations -> {len(seen)} unique >=1000 chars -> kept {len(texts)}, "
          f"{sum(map(len, texts)) / 1e6:.0f}M chars -> {POOL}")


@app.local_entrypoint()
def sharegpt():
    prep_sharegpt.remote()


@app.local_entrypoint()
def main():
    download_gsm8k.remote()
    for repo, n in zip(REPOS, download.map(REPOS)):
        print(repo, f"{n / 1e9:.1f} GB")
