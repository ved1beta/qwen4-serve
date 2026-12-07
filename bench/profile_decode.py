"""Profile one engine's decode step at a fixed batch size, kernel by kernel.

Method: open `batch` streaming requests at once (1024-token prompts, long forced outputs), wait until every stream is
past prefill, so each engine step is a pure decode step over `batch` requests. Then:
  1. clean window: measure the step time from the client (median gap between tokens), no profiler attached
  2. profiled window: torch profiler (GPU kernels only) for `profile_s` seconds
The trace becomes a table: GPU time per decode step for each kernel and each category, plus how much of the step
the GPU sat idle (= CPU/launch overhead, which CUDA graphs are supposed to remove).

    python bench/profile_decode.py compare runs/sglang/<dir>/profile.json runs/vllm/<dir>/profile.json
"""

import asyncio
import glob
import gzip
import json
import os
import re
import statistics
import sys
import time

import aiohttp

from common import NO_THINK

# First match wins; order matters (MoE GEMMs before generic GEMMs). Names differ per engine, so this is a guide:
# the raw per-kernel table is the ground truth.
CATEGORIES = [
    ("moe", r"moe|expert|m_grouped|grouped_gemm|topk_softmax|router|align_block|permute|unpermute|combine_kernel_moe|dispatch"),
    # sparse attention proper (QSA over the <=2048 selected tokens), incl. SGLang's gather of those tokens' KV
    ("attention", r"sparse_gqa|qsa_sparse|compact_kv|flash_fwd|flashattention|flashattn|flash_attn|fmha|paged_attention|batch_decode"),
    # the indexer: scores every cached (compressed) key to choose the 2048 tokens
    ("sparse indexer", r"indexer|mqa|index_score|topk(?!_softmax)|top_k(?!_softmax)|dsa"),
    ("gdn / linear attn", r"gated_delta|gdn|delta_rule|chunk_fwd|recurrent|causal_conv|conv1d|mamba|ssm|fla_"),
    ("hyper-connections", r"_hc_|hc_combine|hc_mix|hcombine"),
    ("dense gemm", r"gemm|gemv|cutlass|xmma|nvjet|cublas|sm90|fp8_block|deep_gemm|matmul|mm_"),
    ("quant", r"quant|scale|fp8"),
    ("n-gram (PLE) lookup", r"ple_embedding"),
    ("norm / act / rope", r"norm|rms|silu|gelu|act_and_mul|rotary|rope|sigmoid"),
    ("sampling / logits", r"sampl|argmax|softmax|logit|top_p"),
    ("copy / memset", r"memcpy|memset|copy|cat_|index_put|fill|gather|elementwise"),
]


def categorize(name: str) -> str:
    n = name.lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, n):
            return cat
    return "other"


# ------------------------------------------------------------------ load
async def _stream(session, url, model, prompt, out_len, stamps):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
               "max_tokens": out_len, "min_tokens": out_len, "ignore_eos": True, "temperature": 0.0,
               "chat_template_kwargs": NO_THINK}
    async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if line.startswith("data:") and line != "data: [DONE]":
                ch = (json.loads(line[5:]).get("choices") or [{}])[0]
                if (ch.get("delta") or {}).get("content"):
                    stamps.append(time.perf_counter())


def _window_stats(all_stamps, t0, t1):
    """Median inter-token gap (= decode step time) and mean tokens per stream inside [t0, t1)."""
    gaps, counts = [], []
    for st in all_stamps:
        w = [t for t in st if t0 <= t < t1]
        counts.append(len(w))
        gaps += [b - a for a, b in zip(w, w[1:])]
    return (statistics.median(gaps) if gaps else None), (statistics.mean(counts) if counts else 0)


async def decode_profile(url, model, prompts, out_len, clean_s, profile_s, start_profile, stop_profile):
    all_stamps = [[] for _ in prompts]
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        tasks = [asyncio.create_task(_stream(s, url, model, p, out_len, st)) for p, st in zip(prompts, all_stamps)]
        t_open = time.perf_counter()
        while min(len(st) for st in all_stamps) < 8:  # every stream past prefill -> pure decode from here on
            await asyncio.sleep(0.5)
            failed = [t for t in tasks if t.done() and t.exception()]
            if failed:
                raise failed[0].exception()
            if time.perf_counter() - t_open > 180:
                raise TimeoutError("streams did not all reach decode in 180 s (batch above the engine's cap?)")
        ramp = time.perf_counter() - t_open
        await asyncio.sleep(3)  # let stragglers' prefills drain out of the step mix
        c0 = time.perf_counter(); await asyncio.sleep(clean_s); c1 = time.perf_counter()
        await start_profile(s)
        p0 = time.perf_counter(); await asyncio.sleep(profile_s); p1 = time.perf_counter()
        await stop_profile(s)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    clean_step, _ = _window_stats(all_stamps, c0, c1)
    prof_step, prof_tokens = _window_stats(all_stamps, p0, p1)
    return {"ramp_s": round(ramp, 1), "clean_step_ms": round(clean_step * 1e3, 2),
            "profiled_step_ms": round(prof_step * 1e3, 2), "profiled_steps": round(prof_tokens, 1),
            "profile_window_s": round(p1 - p0, 2)}


# ------------------------------------------------------------------ trace -> table
def find_traces(trace_dir: str, newer_than: float) -> list[str]:
    files = [f for f in glob.glob(f"{trace_dir}/**/*", recursive=True)
             if re.search(r"\.json(\.gz)?$", f) and os.path.getmtime(f) >= newer_than]
    return sorted(files, key=os.path.getsize, reverse=True)


def load_kernels(path: str) -> list[dict]:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        ev = json.load(f)
    ev = ev.get("traceEvents", ev) if isinstance(ev, dict) else ev
    return [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]


def kernel_table(kernels: list[dict], steps: float, top: int = 30) -> dict:
    by = {}
    for k in kernels:
        d = by.setdefault(k["name"], [0.0, 0])
        d[0] += k["dur"]; d[1] += 1
    # GPU busy vs span: merge overlapping intervals (multiple streams can overlap)
    iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in kernels)
    busy, cur_s, cur_e = 0.0, *iv[0]
    for s, e in iv[1:]:
        if s > cur_e:
            busy += cur_e - cur_s; cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = iv[-1][1] - iv[0][0]
    total = sum(v[0] for v in by.values())
    cats = {}
    for name, (us, _) in by.items():
        cats[categorize(name)] = cats.get(categorize(name), 0) + us
    per_step = lambda us: round(us / 1e3 / steps, 3)  # noqa: E731
    return {
        "steps": steps, "span_ms": round(span / 1e3, 1), "gpu_busy_frac": round(busy / span, 3),
        "kernel_ms_per_step": per_step(total),
        "categories_ms_per_step": dict(sorted(((c, per_step(us)) for c, us in cats.items()),
                                              key=lambda x: -x[1])),
        "top_kernels": [{"name": n[:160], "category": categorize(n), "ms_per_step": per_step(us),
                         "calls_per_step": round(c / steps, 1), "share": round(us / total, 3)}
                        for n, (us, c) in sorted(by.items(), key=lambda x: -x[1][0])[:top]],
    }


def print_table(p: dict):
    print(f"step: clean {p['clean_step_ms']} ms, profiled {p['profiled_step_ms']} ms; GPU kernels "
          f"{p['kernel_ms_per_step']} ms/step, GPU busy {p['gpu_busy_frac']*100:.0f}%")
    for c, ms in p["categories_ms_per_step"].items():
        print(f"  {c:20s} {ms:8.2f} ms/step")
    for k in p["top_kernels"]:
        print(f"  {k['ms_per_step']:7.2f} ms  x{k['calls_per_step']:<6} {k['category'][:12]:12s} {k['name'][:100]}")


def compare(a_path: str, b_path: str):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    na, nb = a["engine"], b["engine"]
    print(f"batch {a['batch']} vs {b['batch']}")
    print(f"| | {na} | {nb} | diff |\n|---|---|---|---|")
    for key in ("clean_step_ms", "kernel_ms_per_step", "gpu_busy_frac"):
        print(f"| {key} | {a[key]} | {b[key]} | {round(a[key] - b[key], 3)} |")
    cats = sorted(set(a["categories_ms_per_step"]) | set(b["categories_ms_per_step"]),
                  key=lambda c: -max(a["categories_ms_per_step"].get(c, 0), b["categories_ms_per_step"].get(c, 0)))
    for c in cats:
        x, y = a["categories_ms_per_step"].get(c, 0), b["categories_ms_per_step"].get(c, 0)
        print(f"| {c} | {x:.2f} | {y:.2f} | {x - y:+.2f} |")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        print_table(json.load(open(sys.argv[1])))
