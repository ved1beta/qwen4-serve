<!-- DRAFT. [[link]] placeholders wait on the upstream PR/issue and the public repo. -->

# Serving Qwen4-35B-A3B on one H200 with SGLang and vLLM

This is a step-by-step walk through serving a new MoE model on one GPU, measuring it, and making it faster. Each step
says what I did, what I expected, what I measured, and why it came out that way.

The model is Qwen4-35B-A3B, released 3 December 2026. The results:

| Engine | Defaults | After tuning | Cost per million output tokens |
|---|---|---|---|
| vLLM | 6 req/s | 10 req/s | $0.79 → $0.47 |
| SGLang | 6 req/s | 7 req/s | $0.79 → $0.67 |

These are on one H200 at $4.99/h, with p95 time to first token (TTFT) ≤ 1 s and p95 time per output token (TPOT)
≤ 50 ms. The whole project cost about $45 of GPU time. All code, configs and raw results: [[repo]].

## Step 1: Understand the model

Before running anything, write down where the bytes go. The numbers that matter for serving:

- 35B MoE parameters, about 3B active per token: 256 experts, 8 routed plus 1 shared.
- 40 layers in a repeating pattern: 3 Gated DeltaNet layers, then 1 sparse attention layer.
  - Gated DeltaNet is linear attention. Instead of a KV cache that grows with the sequence, each layer keeps a fixed-size
    recurrent state per request.
  - The sparse attention layers keep a normal KV cache, but each query reads only 2,048 selected tokens.
- A 20B n-gram embedding table. It stays in host RAM; only the rows a step needs are fetched.
- A 1-layer MTP head for speculative decoding.

Two things already stand out:
- 30 of the 40 layers carry a recurrent state, so per-request memory is mostly state, not KV.
- Decode reads the expert weights every step. With 256 experts and a big batch, almost every expert is hit every step.

## Step 2: Pick the GPU

I used the FP8 checkpoint (60 GB) for serving and the BF16 checkpoint (114 GB) as the quality reference.

- **H100 (80 GB):** BF16 needs about 73 GB on the GPU even with the n-gram table in host RAM, which leaves no room for
  cache.
- **H200 (141 GB):** BF16 fits for the reference run. With FP8 it leaves about 80 GB for cache and state.

So: one H200 on Modal, both engines from their official day-0 images, pinned by digest.

## Step 3: Build the harness

The harness lives in `modal_app.py` and `bench/`. It does four things.

1. **Starts the server and records what it picked:** versions, attention backend, MoE kernel, and CUDA graph sizes.
   Engines often fall back to slower kernels without an error, so every run saves the relevant startup log lines.
2. **Runs the quality gate:** all 1,319 GSM8K questions, plus a 32k-token needle-in-a-haystack test. A config fails
   if GSM8K drops more than 1 point below the BF16 reference (95.75%).
3. **Runs the load test:**
   - Requests arrive at random (a Poisson process) at a fixed rate.
   - 90% of prompts are about 1k tokens and 10% about 16k, cut from real ShareGPT conversations. Every request
     produces 300 output tokens.
   - The warm-up is thrown away, and only the steady-state window is measured.
4. **Profiles:** single-prompt prefill timings, the stall a prefill causes in running decodes, and kernel traces.

Every config goes in `configs.py` with its flags and its hypothesis, written before the run. The result is filled in
after.

There are two kinds of load runs:
- **Screen:** 60 s per rate, one seed. Cheap, used to compare configs.
- **Final:** 300 s per rate, two seeds, report the worse one. Only finals count for the headline.

The headline is the highest request rate that meets both latency limits, and the cost per million output tokens at
that rate:

    $/M = ($4.99 / 3,600 s) / (output tokens per s) × 1,000,000

## Step 4: Get a baseline

Both engines with default flags, FP8 checkpoint. Both pass the quality gate. In the finals both meet the latency
limits at 6 req/s and fail at 8:

| Engine | 6 req/s (TTFT / TPOT) | 8 req/s |
|---|---|---|
| vLLM | 0.58 s / 37 ms | 0.87 s / 80 ms (fails) |
| SGLang | 0.69 s / 36 ms | 6.5 s / 56 ms (fails) |

At 6 req/s the GPU produces 1,753 output tokens/s, which is $0.79 per million output tokens.

The two engines fail differently: vLLM on TPOT (decode slows down), SGLang on TTFT (requests wait in a queue). They
have different bottlenecks, so the next steps differ.

## Step 5: Use real text, not random tokens

My first baseline used random-token prompts, as many benchmark tools do. When I profiled decode, the MoE layers ran
noticeably faster than the memory bandwidth math said they should.

The reason is routing. Random tokens send most of the batch to the same few experts, so each step reads fewer expert
weights than it would on real text. On real ShareGPT text, MoE time per step at batch 192 went from 5.87 ms to 7.53 ms.
Decode had looked about 20% faster than it really is.

I re-ran every baseline on real text. Everything below uses real text.

## Step 6: Fix SGLang's concurrency cap (state memory)

SGLang's startup log said it would run at most 125 requests at once, while its KV cache was only 15% used. So the
limit was not the KV cache.

The arithmetic:
- Each request's DeltaNet state is 30 layers of FP32 matrices, about 63 MB.
- SGLang keeps 5 state slots per request (extra slots back its prefix cache).
- The state pool is 36.7 GiB. 36.7 GiB / (5 × 63 MB) ≈ 125.

The fix is to store the state in BF16 instead of FP32:

    --mamba-ssm-dtype bfloat16

This halves the state, so the cap rises to 244. GSM8K was 96.21%, so quality held. It also halves the bytes the decode
step spends on state.

Lesson: on hybrid models, count the state bytes before the KV bytes.

## Step 7: Fix vLLM's prefill steps (CUDA graphs)

vLLM was failing on TPOT. A long prompt being prefilled slows down every request that is decoding at the same time,
so I measured that stall directly: inject one 2k-token prompt into 64 decoding requests. They lost 98 ms.

The kernel trace explained it. A 2k-token prefill did 52 ms of GPU work spread over 122 ms, so the GPU was busy only
41% of the time. The rest was the CPU launching kernels one by one.

vLLM records CUDA graphs (pre-recorded kernel sequences, launched in one call) only for steps of up to 512 tokens by
default. Any step that carries a prefill chunk is bigger than that, so it runs eagerly: about 2,640 separate kernel
launches at about 40 µs each, roughly 100 ms of overhead per step.

My first attempt was wrong. I made prefill chunks smaller (2,048 tokens instead of 8,192), expecting shorter stalls.
It got worse: 4 times as many chunks, each still paying the 100 ms floor.

The real fix is to record graphs for bigger steps:

    --compilation-config '{"max_cudagraph_capture_size": 8192}'

- 2k-token TTFT: 104 → 58 ms.
- Stall inflicted on 64 decoding requests: 98 → 38 ms.
- The cost: 5 GiB more GPU memory for graphs, and startup goes from 120 s to 267 s.

I then added BF16 state on vLLM as well (`--mamba-ssm-cache-dtype bfloat16`). On its own it did nothing, because the
eager steps hid it. On top of the graph fix it cut p95 TPOT at 10 req/s from 34.6 to 31.4 ms. That is the reason for
changing one thing at a time: the same change can be worthless or useful depending on what else is fixed.

## Step 8: Fix SGLang's decode attention (KV copy)

With the concurrency cap fixed, I profiled SGLang's decode step. At batch 192, attention took 4.86 ms per step.
vLLM's took 1.77 ms on the same GPU and model.

Reading the source showed why. On Hopper GPUs, SGLang's sparse attention did this every step:
1. Copy the 2,048 selected K/V rows per request out of the paged cache into a scratch buffer: one read, one write.
2. Run FlashAttention over the copy: a second read.

That is three passes over the data where one would do. The fix needs no new kernel:
- Look up the cache slot of each selected token (the copy already did this lookup).
- Pass the list of slots to FlashAttention 3 as a page table with one token per page, so it reads the rows in place.

It is about 30 lines (`serve/patches/sglang_qsa_sm90_inplace.py`).

- Attention: 4.86 → 1.71 ms per step.
- Whole decode step at batch 192: 24.16 → 21.35 ms (11.6% faster).
- GSM8K 95.60%, needle 20/20.
- Upstream PR: [[link]].

Separately, a second fix in the same series: with BF16 state, SGLang quietly switched its DeltaNet prefill kernel
from FlashInfer to a slower Triton kernel, with nothing in the log. Allowing FlashInfer with BF16 state cut that
kernel from 18.5 to 8.4 ms per 8k prompt. Issue: [[link]].

## Step 9: Add speculative decoding (MTP)

Decode is limited by memory bandwidth: every step reads the weights no matter how few tokens it produces. So checking
several guessed tokens in one step costs much less than running several steps.

The model's MTP head guesses 2 tokens ahead. The main model then checks all 3 positions (the real next token plus 2
guesses) in one pass, and keeps the guesses up to the first wrong one.

The arithmetic, from the vLLM profile:
- A decode step costs about 9.1 ms plus 0.065 ms per token in the batch.
- With 64 requests and 2 guesses each, the step holds 192 tokens: about 22 ms, plus about 1 ms to make the guesses.
- If each guess is right with probability p, a step gives 1 + p + p² tokens. At p = 0.8 that is 2.4 tokens.
- So about 9.5 ms per token instead of 13.3.
- The gain shrinks as the batch grows. Around 200 tokens per step, decode stops being bandwidth-limited.

The vLLM flag:

    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'

On vLLM it worked: 2.26 tokens per step on average, and p95 TPOT dropped 31–36% at every rate. Quality held.

On SGLang it did not raise the best rate:
- Turning it on silently lowers the running-request cap to 48 (one line in the log). Requests queued, and TTFT went
  to 2.3 s at 8 req/s. Setting `--max-running-requests 144` fixed that.
- Even then, SGLang's limit is TTFT, which is set by prefill. Bigger verify steps slow the prefill that runs
  alongside them: at 10 req/s TTFT went from 0.96 to 1.40 s.
- On SGLang, speculative decoding helps latency at low load, not throughput at the limit.

## Step 10: Run the finals

The 60 s screens said vLLM's defaults pass at 8 req/s. The 300 s finals said p95 TPOT is 62–80 ms there, a clear
fail. The medians barely moved; only the 95th percentile did.

The cause is the length mix:
- 10% of requests are 16k-token prompts, but they make up 64% of all prompt tokens.
- The number of long prompts in a 10-second window varies at random. At 8 req/s, about 6% of windows hold 13 or more
  of them, which is about 4.4 s of extra prefill landing in 10 s.
- A 60 s run contains about 6 such windows and a 300 s run about 30. The 95th percentile comes from those bursts, and
  a short run often misses them.

One final was interrupted when Modal preempted the machine, and it re-ran in a fresh container. Every p95 came out
within 1–4 ms of the first attempt. So the variation comes from the random workload, not from the server.

Short screens still ranked the configs correctly; they just put every limit too high. Use short runs to compare and
long runs to report.

Final results:

| Config | Best passing rate | TTFT / TPOT at that rate | $/M output tokens |
|---|---|---|---|
| vLLM defaults | 6 req/s | 0.58 s / 37 ms | $0.79 |
| vLLM: graphs + BF16 state + MTP | 10 req/s | 0.90 s / 26 ms | $0.47 |
| SGLang defaults | 6 req/s | 0.69 s / 36 ms | $0.79 |
| SGLang: BF16 state + in-place decode + prefill fix | 7 req/s | 0.87 s / 37 ms | $0.67 |

## Summary

If you serve this model tomorrow:
- **On vLLM:** raise `max_cudagraph_capture_size`, use BF16 SSM state, and turn on MTP with 2 draft tokens.
- **On SGLang:**
  - Use BF16 SSM state, and check the log for which DeltaNet prefill kernel it picked.
  - If you turn on MTP, set `--max-running-requests` yourself.
- **Test with real text.** Random tokens make MoE decode look faster than it is.
- **Run load tests long enough** to catch bursts of long prompts.
- **Write the expected result down before each run.** Two of my guesses were wrong, and the written prediction is
  what made that obvious.

Code, configs with their hypotheses, raw results, and the full explanation with all the arithmetic: [[repo]].
