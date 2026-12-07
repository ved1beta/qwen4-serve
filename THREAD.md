<!-- DRAFT X thread. Each block is one post (≤ 280 chars). [[links]] are filled at publish time. -->

1/
I served Qwen4-35B-A3B (out 3 Dec) on one H200 with SGLang and vLLM. One change at a time, a written hypothesis
before each run, a quality gate on each.

vLLM: 6 → 10 req/s under p95 TTFT ≤ 1 s and TPOT ≤ 50 ms. $0.79 → $0.47 per M output tokens.

What moved it 🧵

2/
This model is 75% Gated DeltaNet layers. Each request carries ~63 MB of recurrent state, not just KV cache.

SGLang capped out at 125 concurrent requests with the KV cache 15% used. BF16 state halves it: cap 244, GSM8K
unchanged.

On hybrids, count the state bytes first.

3/
vLLM CUDA-graphs steps only up to 512 tokens by default. Every step carrying a prefill chunk ran eager: ~2,640
launches, about 100 ms of CPU floor.

A 2k prefill kept the GPU busy 41% of the time. One flag (max_cudagraph_capture_size 8192): TTFT 104 → 58 ms.

4/
My first guess was wrong. Smaller prefill chunks, so each stall is shorter? It got worse: 4× the chunks, and each
still paid the ~100 ms floor.

Write the prediction down before the run. That is how you notice.

5/
SGLang's sparse attention on Hopper gathered the 2,048 selected K/V rows into a scratch buffer, then attended to the
copy. 3× the bytes.

~30-line fix: pass the slots to FA3 as a page-size-1 page table. Attention 4.86 → 1.71 ms, decode step −11.6%.
PR: [[link]]

6/
MTP spec decoding (the model's 1-layer draft head): 2.26 tokens per step, p95 TPOT −31–36% on vLLM.

On SGLang the limit is TTFT and heavier verify steps slow prefill: a latency tool there, not a throughput one.

Also: spec decoding drops SGLang's running cap to 48.

7/
The measurement lesson: 60-second load screens said the defaults pass at 8 req/s. 300-second finals said p95 TPOT
is 62–80 ms there.

10% of prompts are 16k tokens and carry 64% of the prefill. Bursts of them set p95, and a 60 s window often misses
them.

8/
Proof that it was the workload sample and not the server: Modal preempted one final, and the re-run in a fresh
container reproduced every p95 within 1–4 ms.

Screens ranked configs correctly; they just put every knee too high.

9/
Write-up with the arithmetic for each step: [[blog]]
Configs, hypotheses and raw results: [[repo]]

Total GPU spend for the whole project: ~$45.
