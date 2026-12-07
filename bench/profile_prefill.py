"""Prefill cost on one engine: how much of a prefill step is fixed cost, and how long it stalls the decoders.

Three measurements, all from the client, no profiler attached (the profiler's own overhead would pollute them):

1. Isolated prefill scan: one request at a time, prompt lengths L in `lengths`, time to first token. Fit
   TTFT(L) = a + b*L. `a` is the fixed cost of a request (tokenize, schedule, one step's launch overhead); `1/b` is
   the marginal prefill rate in tokens/s. If a step's cost were all FLOPs, `a` would be a few ms.
2. Mixed-step stall: hold `batch` streams in pure decode, then inject one prompt of length L and measure how much
   extra time the decoders lose while it prefills:
       stall(L) = (time span of the window) - (tokens emitted in it - 1) * (pure-decode step time)
   averaged over the decode streams. This is what a long prompt does to everyone else's TPOT.
3. (in modal_app.run_profile) kernel traces of an isolated prefill and of a mixed step, so the time can be split
   into kernels vs GPU-idle (CPU/launch) and by category.

    python bench/profile_prefill.py results/<engine>/<dir>/prefill.json
"""

import asyncio
import json
import statistics
import sys
import time

import aiohttp

from common import NO_THINK


async def _first_token(session, url, model, prompt, out_len=2) -> tuple[float, int]:
    """(seconds to the first streamed token, prompt tokens the server counted)."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
               "max_tokens": out_len, "min_tokens": out_len, "ignore_eos": True, "temperature": 0.0,
               "stream_options": {"include_usage": True}, "chat_template_kwargs": NO_THINK}
    t0 = time.perf_counter()
    ttft, ptoks = None, 0
    async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                ptoks = d["usage"].get("prompt_tokens", 0)
            ch = (d.get("choices") or [{}])[0]
            if ttft is None and ((ch.get("delta") or {}).get("content") or (ch.get("delta") or {}).get("reasoning_content")):
                ttft = time.perf_counter() - t0
    return ttft if ttft is not None else time.perf_counter() - t0, ptoks


def _fit(xs, ys):
    """Least-squares line y = a + b x."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


async def prefill_scan(url, model, prompts_by_len: dict[int, list[str]]) -> dict:
    """prompts_by_len[L] = [warmup, rep1, rep2, ...], all distinct (no prefix-cache hits)."""
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        for L, ps in sorted(prompts_by_len.items()):
            await _first_token(s, url, model, ps[0])  # warm-up: JIT / graph capture for this shape
            ts, pt = [], 0
            for p in ps[1:]:
                t, pt = await _first_token(s, url, model, p)
                ts.append(t)
            rows.append({"len": L, "prompt_tokens": pt, "ttft_ms": round(statistics.median(ts) * 1e3, 1),
                         "ttft_ms_all": [round(t * 1e3, 1) for t in ts]})
            print(f"prefill L={L:6d} ({pt} tok): TTFT median {rows[-1]['ttft_ms']} ms  {rows[-1]['ttft_ms_all']}",
                  flush=True)
    a, b = _fit([r["prompt_tokens"] or r["len"] for r in rows], [r["ttft_ms"] for r in rows])
    out = {"rows": rows, "fixed_ms": round(a, 1), "us_per_token": round(b * 1e3, 2),
           "marginal_tok_s": round(1e3 / b) if b > 0 else None}
    print(f"fit: TTFT = {out['fixed_ms']} ms + {out['us_per_token']} us/token  "
          f"(marginal prefill rate {out['marginal_tok_s']} tok/s)", flush=True)
    return out


async def _decode_stream(session, url, model, prompt, out_len, stamps):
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


def _stall(all_stamps, t0, t1, step):
    """Extra time the decode streams lost in [t0, t1) beyond `step` per token; median over streams."""
    lost, worst = [], []
    for st in all_stamps:
        w = [t for t in st if t0 <= t < t1]
        if len(w) < 2:
            continue
        lost.append((w[-1] - w[0]) - (len(w) - 1) * step)
        worst.append(max(b - a for a, b in zip(w, w[1:])))
    return (statistics.median(lost) if lost else None), (statistics.median(worst) if worst else None)


async def mixed_stall(url, model, decode_prompts, inject_by_len: dict[int, list[str]], out_len=4000,
                      profiled=None) -> dict:
    """Hold len(decode_prompts) streams in decode; inject each prompt in inject_by_len alone and measure the stall.
    `profiled` = (L, prompt, start, stop): after the clean measurements, inject one more under the profiler."""
    all_stamps = [[] for _ in decode_prompts]
    res = {"batch": len(decode_prompts), "by_len": {}}
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        tasks = [asyncio.create_task(_decode_stream(s, url, model, p, out_len, st))
                 for p, st in zip(decode_prompts, all_stamps)]
        t_open = time.perf_counter()
        while min(len(st) for st in all_stamps) < 8:
            await asyncio.sleep(0.5)
            failed = [t for t in tasks if t.done() and t.exception()]
            if failed:
                raise failed[0].exception()
            if time.perf_counter() - t_open > 240:
                raise TimeoutError("decode streams did not all start in 240 s")
        await asyncio.sleep(3)
        c0 = time.perf_counter(); await asyncio.sleep(4); c1 = time.perf_counter()
        gaps = [b - a for st in all_stamps for a, b in zip(st, st[1:]) if c0 <= a and b < c1]
        step = statistics.median(gaps)
        res["decode_step_ms"] = round(step * 1e3, 2)
        print(f"mixed: batch {len(decode_prompts)} pure-decode step {res['decode_step_ms']} ms", flush=True)
        for L, ps in sorted(inject_by_len.items()):
            rows = []
            for i, p in enumerate(ps):
                t0 = time.perf_counter()
                ttft, _ = await _first_token(s, url, model, p)
                t1 = time.perf_counter() + 0.05
                await asyncio.sleep(1.0)  # let the window close and the next injection start from pure decode
                lost, worst = _stall(all_stamps, t0, t1, step)
                if i == 0:
                    continue  # warm-up
                rows.append({"ttft_ms": round(ttft * 1e3, 1), "stall_ms": round(lost * 1e3, 1),
                             "worst_gap_ms": round(worst * 1e3, 1)})
            med = {k: round(statistics.median(r[k] for r in rows), 1) for k in rows[0]}
            res["by_len"][L] = {**med, "rows": rows}
            print(f"mixed: inject L={L:6d}: stall {med['stall_ms']} ms, worst gap {med['worst_gap_ms']} ms, "
                  f"injected TTFT {med['ttft_ms']} ms", flush=True)
        if profiled:
            L, p, start, stop = profiled
            await start(s)
            t0 = time.perf_counter()
            await _first_token(s, url, model, p)
            await asyncio.sleep(0.3)
            await stop(s)
            res["profiled_window_s"] = round(time.perf_counter() - t0, 2)
            res["profiled_len"] = L
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return res


if __name__ == "__main__":
    print(json.dumps(json.load(open(sys.argv[1])), indent=1)[:6000])
