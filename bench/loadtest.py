"""Open-loop load test against an OpenAI-compatible server (same client for vLLM and SGLang).

Protocol (matches OpenRelay's): Poisson arrivals at a fixed rate for `duration` seconds, each request independent of
completions (open loop: a slow server builds a queue, it does not slow the client down). Run every rate with two
seeds and keep the worse one. Requests still in flight when arrivals stop are awaited (up to `drain_s`) and counted.

Workload: synthetic prompts of `input_len` tokens (+/- `len_jitter`) asking for exactly `output_len` tokens
(ignore_eos), thinking off. A `long_frac` share of requests get `long_input_len`-token prompts instead (the
long-context slice: it makes chunked prefill compete with decode, which a pure 1k workload never does).
Optional shared prefix of `prefix_len` tokens on every prompt (prefix-cache experiments).
SLO: a rate passes only if p95 TTFT <= ttft_slo AND p95 TPOT <= tpot_slo, with zero errors.
"""

import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass

import aiohttp
import numpy as np

from common import NO_THINK


@dataclass
class Workload:
    input_len: int = 1024
    output_len: int = 300
    len_jitter: float = 0.25
    prefix_len: int = 0
    long_frac: float = 0.10
    long_input_len: int = 16384
    # "sharegpt": real conversation text (realistic expert routing); "random": random token ids (the first screens)
    source: str = "sharegpt"


POOL = "/hf/prompts/sharegpt_texts.jsonl"  # built by `./mx run download.py::sharegpt`
_pool: list[str] = []
SUFFIX = "\n\nContinue the conversation above."


def _sharegpt_prompts(tokenizer, wl: Workload, n: int, seed: int) -> list[str]:
    """Real text cut to an exact token count. Each prompt starts at a random word inside a random conversation and runs
    on through the following ones, so two prompts practically never share a prefix (no prefix-cache hits), even
    across rates."""
    if not _pool:
        _pool.extend(json.loads(line) for line in open(POOL))
    rng = random.Random(seed)
    suffix_len = len(tokenizer.encode(SUFFIX, add_special_tokens=False))
    out = []
    for _ in range(n):
        base = wl.long_input_len if rng.random() < wl.long_frac else wl.input_len
        target = rng.randint(int(base * (1 - wl.len_jitter)), int(base * (1 + wl.len_jitter))) - suffix_len
        i = rng.randrange(len(_pool))
        words = _pool[i].split(" ")
        text = " ".join(words[rng.randrange(max(1, len(words) // 2)):])
        while len(text) < target * 6:  # ~3-4 chars/token; overshoot, then cut by tokens
            i = (i + 1) % len(_pool)
            text += "\n\n" + _pool[i]
        ids = tokenizer.encode(text, add_special_tokens=False)[:target]
        out.append(tokenizer.decode(ids) + SUFFIX)
    return out


def make_prompts(tokenizer, wl: Workload, n: int, seed: int) -> list[str]:
    if wl.source == "sharegpt":
        return _sharegpt_prompts(tokenizer, wl, n, seed)
    return _random_prompts(tokenizer, wl, n, seed)


def _random_prompts(tokenizer, wl: Workload, n: int, seed: int) -> list[str]:
    """Random-token prompts with an exact token count (decoded then re-encoded counts can drift by a few tokens)."""
    rng = random.Random(seed)
    # Qwen4's reference tokenizer (tiktoken-based, trust_remote_code) may not expose vocab_size; ids 1000-100k
    # are ordinary BPE tokens either way (control tokens sit at the top of the 248k vocab).
    v = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    vocab = [i for i in range(1000, min(v, 100_000))]
    prefix = tokenizer.decode([rng.choice(vocab) for _ in range(wl.prefix_len)]) if wl.prefix_len else ""
    out = []
    for _ in range(n):
        base = wl.long_input_len if rng.random() < wl.long_frac else wl.input_len
        lo, hi = int(base * (1 - wl.len_jitter)), int(base * (1 + wl.len_jitter))
        body = tokenizer.decode([rng.choice(vocab) for _ in range(rng.randint(lo, hi) - wl.prefix_len)])
        out.append(prefix + body)
    return out


async def one_request(session, url, model, prompt, wl: Workload, t_sched: float, t0: float) -> dict:
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
        "max_tokens": wl.output_len, "min_tokens": wl.output_len, "ignore_eos": True, "temperature": 0.0,
        "stream_options": {"include_usage": True}, "chat_template_kwargs": NO_THINK,
    }
    rec = {"sched": t_sched, "ok": False, "ttft": None, "e2e": None, "itl": [], "out_tokens": 0, "in_tokens": 0}
    start = time.perf_counter()
    rec["send_lag"] = (start - t0) - t_sched  # client-side lateness; large values = client is the bottleneck
    last = None
    try:
        async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                return rec
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("usage"):
                    rec["out_tokens"] = chunk["usage"].get("completion_tokens", 0)
                    rec["in_tokens"] = chunk["usage"].get("prompt_tokens", 0)
                choices = chunk.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    if rec["ttft"] is None:
                        rec["ttft"] = now - start
                    else:
                        rec["itl"].append(now - last)
                    last = now
        rec["e2e"] = time.perf_counter() - start
        rec["ok"] = rec["ttft"] is not None
    except Exception as e:  # noqa: BLE001 - every failure is a data point, not a crash
        rec["error"] = repr(e)[:200]
    return rec


async def run_rate(url, model, prompts, wl, rate, duration, seed, drain_s=20) -> list[dict]:
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rate, size=int(rate * duration * 2) + 16)
    sched = np.cumsum(gaps)
    sched = sched[sched < duration]
    # force_close: one fresh localhost connection per request (~0.1 ms). Reusing idle keep-alive connections races
    # the server closing them (uvicorn keep-alive timeout 5 s) -> sporadic "Connection reset" / "Server
    # disconnected" on requests the engine never saw (BREAK-004).
    conn = aiohttp.TCPConnector(limit=0, force_close=True)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        t0 = time.perf_counter()
        tasks = []
        for i, ts in enumerate(sched):
            delay = ts - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(
                one_request(session, url, model, prompts[i % len(prompts)], wl, float(ts), t0)))
        done, pending = await asyncio.wait(tasks, timeout=drain_s)
        for t in pending:  # still running drain_s after arrivals stopped: counts as failed (it missed any sane SLO)
            t.cancel()
        recs = [t.result() if t in done else {"sched": None, "ok": False, "ttft": None, "e2e": None, "itl": [],
                                             "out_tokens": 0, "in_tokens": 0, "send_lag": 0.0,
                                             "error": f"not finished {drain_s}s after arrivals stopped"}
                for t in tasks]
        wall = time.perf_counter() - t0
    for r in recs:
        r["wall"] = wall
    return recs


def summarize(recs: list[dict], rate: float, duration: float, seed: int) -> dict:
    ok = [r for r in recs if r["ok"]]
    pct = lambda xs, q: float(np.percentile(xs, q)) if xs else None  # noqa: E731
    ttft = [r["ttft"] for r in ok]
    tpot = [(r["e2e"] - r["ttft"]) / max(r["out_tokens"] - 1, 1) for r in ok]
    itl = [x for r in ok for x in r["itl"]]
    wall = recs[0]["wall"] if recs else duration
    out_tok = sum(r["out_tokens"] for r in ok)
    return {
        "rate": rate, "seed": seed, "duration": duration, "wall_s": round(wall, 1),
        "sent": len(recs), "ok": len(ok), "errors": len(recs) - len(ok),
        "achieved_rps": round(len(ok) / duration, 3),
        # Steady-state throughput: tokens of the requests that *arrived* in the window / window length. Dividing by
        # wall time (window + drain tail) under-reports, badly for short windows (30 s window + ~10 s tail = -25%).
        "out_tok_s": round(out_tok / duration, 1),
        "total_tok_s": round((out_tok + sum(r["in_tokens"] for r in ok)) / duration, 1),
        "out_tok_s_wall": round(out_tok / wall, 1),
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95), "ttft_p99": pct(ttft, 99),
        "tpot_p50": pct(tpot, 50), "tpot_p95": pct(tpot, 95),
        "itl_p95": pct(itl, 95), "itl_p99": pct(itl, 99),
        "send_lag_p99": pct([r["send_lag"] for r in recs], 99),
        "first_error": next((r.get("error") for r in recs if not r["ok"]), None),
    }


def sweep(url, model, tokenizer_name, rates, duration, seeds, wl: Workload, out_path: str,
          warmup_s: int = 20, drain_s: int = 20, can_afford=lambda s: True, stop_ttft: float | None = None,
          done: list[dict] | None = None, on_row=None) -> list[dict]:
    rates = sorted(rates)  # the saturation early-stop below assumes ascending rates
    """`can_afford(seconds)` is the run's budget guard: a rate is skipped unless it fits. `stop_ttft`: once a
    rate's p95 TTFT exceeds it, higher rates are saturated too and are skipped (ascending rates assumed).
    `done`: rows an earlier, preempted attempt already measured (BREAK-006); those (rate, seed) pairs are not re-run.
    `on_row(rows)`: called after every new row, to persist progress."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    # Discarded warm-up: both engines JIT some kernels (e.g. vLLM fused_moe_kernel, Triton prefill metadata) on
    # first real traffic. Without this, those compile stalls land in the first measured rate's TTFT.
    if warmup_s and can_afford(warmup_s + drain_s):
        wrate = max(rates) / 2
        recs = asyncio.run(run_rate(url, model, make_prompts(tok, wl, int(wrate * warmup_s) + 16, 999), wl,
                                    wrate, warmup_s, seed=999, drain_s=drain_s))
        print(f"warm-up {warmup_s}s @ {wrate} rps: {sum(r['ok'] for r in recs)}/{len(recs)} ok", flush=True)
    rows = list(done or [])
    done_keys = {(r["rate"], r["seed"]) for r in rows}
    if rows:
        print(f"resume: {len(rows)} (rate, seed) rows from an earlier attempt: {sorted(done_keys)}", flush=True)
    with open(out_path, "a") as f:
        for r in rows:
            f.write(json.dumps({**r, "resumed": True}) + "\n")
        for rate in rates:
            if rows and stop_ttft is not None and any(r["rate"] == rows[-1]["rate"] and r["ttft_p95"] is not None
                                                      and r["ttft_p95"] > stop_ttft for r in rows):
                print(f"stop: rate {rows[-1]['rate']} saturated (p95 TTFT > {stop_ttft}s); skipping {rate}+", flush=True)
                break
            todo = [sd for sd in seeds if (rate, sd) not in done_keys]
            if not todo:
                continue
            if not can_afford(len(todo) * (duration + drain_s + 5)):
                print(f"budget: skipping rate {rate} and above", flush=True)
                break
            for seed in seeds:
                if (rate, seed) in done_keys:
                    continue
                n = int(rate * duration * 1.5) + 16
                # Prompts must be unique per (seed, rate): all rates run on one server, so reusing seed-only prompts
                # let later rates hit the prefix cache with earlier rates' prompts (vLLM showed 28-35% hit rate).
                prompts = make_prompts(tok, wl, n, seed * 100_000 + int(rate * 100))
                recs = asyncio.run(run_rate(url, model, prompts, wl, rate, duration, seed, drain_s=drain_s))
                row = {**summarize(recs, rate, duration, seed), "workload": asdict(wl)}
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                if on_row:
                    on_row(rows)
                print(f"rate={rate:>6} seed={seed} ok={row['ok']}/{row['sent']} out_tok/s={row['out_tok_s']:>8} "
                      f"ttft_p95={row['ttft_p95'] and round(row['ttft_p95'], 3)} "
                      f"tpot_p95={row['tpot_p95'] and round(row['tpot_p95'] * 1e3, 1)}ms "
                      f"lag_p99={row['send_lag_p99'] and round(row['send_lag_p99'], 3)}", flush=True)
    return rows


def worst_of_seeds(rows: list[dict]) -> list[dict]:
    """Per rate, keep the seed with the higher p95 TTFT (the protocol reports the worse run)."""
    by_rate = {}
    for r in rows:
        cur = by_rate.get(r["rate"])
        key = lambda x: (x["errors"], x["ttft_p95"] or float("inf"), x["tpot_p95"] or float("inf"))  # noqa: E731
        if cur is None or key(r) > key(cur):
            by_rate[r["rate"]] = r
    return [by_rate[k] for k in sorted(by_rate)]


def meets_slo(r: dict, ttft_p95_slo: float, tpot_p95_slo: float) -> bool:
    return (r["errors"] == 0 and r["ttft_p95"] is not None and r["ttft_p95"] <= ttft_p95_slo
            and r["tpot_p95"] is not None and r["tpot_p95"] <= tpot_p95_slo)


def max_rate_under_slo(rows: list[dict], ttft_p95_slo: float, tpot_p95_slo: float = 0.050) -> dict | None:
    """Highest rate whose worst seed meets both SLOs (p95 TTFT and p95 TPOT) with zero errors."""
    good = [r for r in worst_of_seeds(rows) if meets_slo(r, ttft_p95_slo, tpot_p95_slo)]
    return max(good, key=lambda r: r["rate"]) if good else None
