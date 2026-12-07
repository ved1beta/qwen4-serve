<!-- Published at https://ved1beta.github.io/qwen4-serving-blog.html (built from this file). -->

# Serving Qwen4-35B-A3B on one H200 with SGLang and vLLM

Qwen4-35B-A3B came out on 3 December. I wanted to know how fast and how cheaply I could serve it on a single H200,
using the two engines most people would reach for: SGLang and vLLM. I gave myself a small Modal budget and a few
rules:
- Change one thing at a time.
- Write down what I expect before each run.
- Don't accept a speedup that costs accuracy.

Here's where it ended up. The latency limits are 95th-percentile time to first token (TTFT) under 1 s and
95th-percentile time per output token (TPOT) under 50 ms.

| Engine | Out of the box | After tuning | Cost per million output tokens |
|---|---|---|---|
| vLLM | 6 req/s | 10 req/s | $0.79 → $0.47 |
| SGLang | 6 req/s | 7 req/s | $0.79 → $0.67 |

The whole thing cost about $45 of GPU time. The code, every config, and all the raw results are on GitHub at
[ved1beta/qwen4-serve](https://github.com/ved1beta/qwen4-serve).

This post walks through what makes this model different, what the two engines do with it out of the box, and which
changes actually helped (and a couple that didn't).

## How Qwen4 is different

On paper it's a 35B mixture-of-experts model with about 3B parameters active per token: 256 experts, each token
routed to 8 of them plus a shared one. That part is familiar. What makes it interesting to serve is everything
around it.

**Most of its layers have no KV cache.** The 40 layers come in a repeating pattern: three Gated DeltaNet layers, then
one attention layer.
- Gated DeltaNet is a form of linear attention. Instead of a KV cache that grows with the conversation, each layer
  keeps a fixed-size recurrent state per request.
- So 30 of the 40 layers hold a state of the same size whether your prompt is 100 tokens or 100,000.

**The attention layers are sparse.** The 10 attention layers do keep a normal KV cache, but each query reads only
2,048 tokens, which a small indexer picks out of the whole context. Long contexts stay cheap.

**It has a 20B-parameter n-gram embedding table.** It lives in CPU memory, and only the rows a step needs are copied
over.

**It ships its own draft head.** One extra layer (MTP) is trained to predict the next few tokens, so you get
speculative decoding without a separate draft model.

My first rough calculation was about memory:
- A request's DeltaNet state is around 63 MB in FP32.
- Decoding reads almost every expert's weights on every step, because with a big batch and 256 experts nearly all of
  them get picked by someone.

Both of those turned out to matter.

**Hardware.** I served the FP8 checkpoint (60 GB) on one H200 (141 GB). I also needed the BF16 checkpoint (114 GB) as
a quality reference, and that doesn't leave room for any cache on an 80 GB card, so H200 it was.

## How I measured

A few things about the setup are worth knowing before the numbers.

**The quality gate.** Every config had to pass two checks:
- The full GSM8K maths test (1,319 questions), within 1 point of the BF16 model's 95.75%.
- A "needle in a haystack" test at 32k tokens.

Every config in this post passed both.

**The load.** Requests arrive at random times at a fixed average rate.
- 90% of prompts are about 1k tokens and 10% are about 16k, cut from real ShareGPT conversations.
- Each request generates 300 tokens.
- The headline is the highest rate that stays inside both latency limits, and the cost per million output tokens at
  that rate. That's just the H200's $4.99/h divided by the output tokens per second.

**Two kinds of runs.** I compared configs with quick 60-second runs, then confirmed the winners with 300-second runs
on two different random seeds, keeping the worse one. Only the long runs count for the table above. As you'll see
near the end, that rule earned its keep.

**Real text, not random tokens.** My first runs used random-token prompts, as many benchmark tools do, and decode
looked suspiciously fast.
- It turns out random tokens send most of the batch to the same few experts, so each step reads fewer expert weights.
- On real text, the MoE layers at batch 192 took 7.53 ms per step instead of 5.87 ms.
- I re-ran everything on real ShareGPT text, and all the numbers here are from that.

## The vLLM baseline

Out of the box, vLLM served the model correctly and passed the quality gate.
- **At 6 req/s** it was comfortable: TTFT 0.58 s, TPOT 37 ms.
- **At 8 req/s** TPOT jumped to 80 ms, well over the limit.

The fact that TPOT failed first (and not TTFT) was the first clue. Requests weren't waiting in a queue; the ones
already running were slowing down. Something was making decode steps slow under load.

## The SGLang baseline

SGLang also served correctly and passed the quality gate.
- **At 6 req/s:** TTFT 0.69 s, TPOT 36 ms.
- **At 8 req/s:** it failed the other way. TTFT shot up to 6.5 s, while TPOT was a more reasonable 56 ms.

A TTFT that large means requests sitting in a queue, waiting to be let in. And SGLang's startup log said exactly why:
it would run at most 125 requests at a time.

So, same starting point (6 req/s) but two different problems. vLLM's running requests were slow, and SGLang wasn't
letting enough of them in.

## What worked on SGLang

### Storing the DeltaNet state in BF16

The 125-request cap had nothing to do with the KV cache, which was only 15% used. It came from the DeltaNet state:
- Each request's state is about 63 MB in FP32, and SGLang keeps 5 state slots per request (the extras support its
  prefix cache).
- The state pool is 36.7 GiB, and 36.7 GiB / (5 × 63 MB) works out to about 125.

The fix is one flag:

    --mamba-ssm-dtype bfloat16

That halves the state, so the cap goes to 244, and GSM8K came out at 96.21%, so no quality was lost. It also halves the
memory each decode step spends reading and writing state.

If you take one thing from this post for hybrid models: count the state bytes before you count the KV bytes.

### Reading the KV cache in place

With more requests running, I profiled SGLang's decode step. At batch 192, the sparse attention took 4.86 ms per step.
vLLM's took 1.77 ms on the same GPU and model, so something was off.

Reading the source explained it. On Hopper GPUs, SGLang's sparse attention did this:
1. Copy the 2,048 selected keys and values for each request out of the cache into a scratch buffer (one read, one
   write).
2. Run FlashAttention over the copy (a second read).

That's three passes over the data when one would do.

The fix needed no new kernel, about 30 lines:
- Look up where each selected token lives in the cache (the copy already does this lookup).
- Hand that list to FlashAttention 3 as a page table with one token per page, so it reads the rows where they are.

The results:
- Attention went from 4.86 to 1.71 ms per step.
- The whole decode step at batch 192 went from 24.16 to 21.35 ms, about 12% faster.
- GSM8K and the needle test stayed put.

### Getting the fast prefill kernel back

There was one more surprise hiding behind the BF16 state change. With BF16 state, SGLang quietly switched its DeltaNet
prefill kernel from FlashInfer to a slower Triton one, and nothing in the log said so. I only noticed in a kernel
trace.

Allowing the FlashInfer kernel with BF16 state took that part of the prefill from 18.5 to 8.4 ms per 8k-token prompt.

Together, these three changes take SGLang from 6 to 7 req/s.

That's a real gain but a modest one, and the reason is prefill. SGLang takes about 246 ms to prefill an 8k-token
prompt against vLLM's 187 ms, and the GPU is busy only about 70% of that time. That's where I'd look next.

## What worked on vLLM

### Using CUDA graphs for prefill steps

vLLM was failing on TPOT, so I measured how much one prefill slows everyone else down. I added a single 2k-token prompt
while 64 requests were decoding, and those 64 lost 98 ms.

The kernel trace showed why. That 2k-token prefill did 52 ms of GPU work spread over 122 ms, so the GPU sat idle more
than half the time while the CPU launched kernels one at a time.

vLLM normally records CUDA graphs (a whole sequence of kernels replayed in one launch), but by default only for steps
up to 512 tokens. Any step that includes part of a prompt is bigger than that, so it runs without graphs:
- about 2,640 separate kernel launches,
- at roughly 40 µs each,
- so about 100 ms of overhead, whatever the work.

**My first idea was wrong.** I tried smaller prefill chunks, figuring each stall would be shorter. It got worse: four
times as many chunks, each still paying that 100 ms.

The real fix is to record graphs for bigger steps:

    --compilation-config '{"max_cudagraph_capture_size": 8192}'

- 2k-token TTFT dropped from 104 to 58 ms.
- The stall on those 64 decoding requests dropped from 98 to 38 ms.
- The price: 5 GiB more GPU memory for the graphs, and startup going from 2 minutes to about 4.5.

### BF16 state, again

I tried the same BF16 state trick on vLLM (`--mamba-ssm-cache-dtype bfloat16`). On its own it did nothing at all,
because the slow prefill steps were hiding it. On top of the CUDA graph fix, it cut TPOT at 10 req/s from 34.6 to
31.4 ms.

That's a nice example of why I changed one thing at a time: the same change can look useless or useful depending on
what's already fixed.

### Speculative decoding with the built-in draft head

Decoding is limited by memory bandwidth: every step reads the weights no matter how few tokens it produces. So
checking a few guessed tokens in one step costs much less than running a few steps.

The model's MTP head guesses 2 tokens ahead. The main model then checks all three positions (the real next token plus
the two guesses) in a single pass, and keeps the guesses up to the first wrong one.

Some quick maths from my profile:
- A decode step costs about 9.1 ms, plus 0.065 ms for every token in the batch.
- With 64 requests each checking 3 tokens, that's 192 tokens: about 22 ms, plus around 1 ms to make the guesses.
- If each guess is right about 80% of the time, a step yields 1 + 0.8 + 0.8² ≈ 2.4 tokens.
- That's around 9.5 ms per token instead of 13.3.

In practice, steps produced 2.26 tokens on average, and TPOT dropped by about a third at every request rate:

    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'

Together, these three changes take vLLM from 6 to 10 req/s, and the cost from $0.79 to $0.47 per million output
tokens.

## What didn't work

**Speculative decoding on SGLang.** The same idea didn't pay off on SGLang, for two reasons.
- Turning it on quietly drops SGLang's running-request cap to 48 (it's one line in the startup log). At 8 req/s
  requests queued, and TTFT hit 2.3 s. Setting `--max-running-requests 144` fixed that part.
- Even then, SGLang's limit is TTFT, which depends on how fast it prefills. The bigger verify steps slow down the
  prefill running alongside them: at 10 req/s, TTFT went from 0.96 to 1.40 s.

So on SGLang it makes individual requests faster at light load, but it doesn't raise the maximum rate.

**Smaller prefill chunks on vLLM.** Covered above: four times the chunks, each paying the same fixed cost.

## Prefill and decode, in tokens per second

It helps to split the work into its two halves. Prefill reads the prompt, and decode writes the answer one token at a
time.

### Under load, at each config's best rate

During a 300-second run, every request's prompt tokens count as prefill and its 300 output tokens count as decode. Add
them up and divide by 300 s:

    prefill tok/s = all prompt tokens of the requests sent / 300 s
    decode tok/s  = all output tokens of the requests sent / 300 s

The average prompt is about 2,500 tokens (90% at ~1k, 10% at ~16k) against 300 output tokens. So the GPU reads 8 to 9 prompt tokens for every token it generates.

| Config | Best rate | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| vLLM defaults | 6 req/s | 14,486 | 1,753 |
| SGLang defaults | 6 req/s | 14,486 | 1,753 |
| SGLang tuned | 7 req/s | 18,122 | 2,077 |
| vLLM tuned | 10 req/s | 26,220 | 2,947 |

(Seed 0; seed 1 is within 5%.) The two defaults show the same numbers because, at the same rate and seed, every
engine gets exactly the same requests. These columns say how much work arrived. What differs between engines is
whether they kept up within the latency limits.

### What each engine can do flat out

From the profiling runs, prefill speed is one prompt at a time, timed to the first token. Decode speed is a fixed
batch of requests divided by the time per step.

| | vLLM defaults | vLLM + CUDA graphs | SGLang + BF16 state | SGLang tuned |
|---|---|---|---|---|
| Prefill, 8k prompt | 34k tok/s (253 ms) | 44k tok/s (187 ms) | 34k tok/s (240 ms) | 34k tok/s (240 ms) |
| Prefill, 16k prompt | 45k tok/s (383 ms) | 46k tok/s (359 ms) | 37k tok/s (441 ms) | 38k tok/s (428 ms) |
| Decode, batch 64 | — | 4,800 tok/s (13.3 ms/step) | 4,800 tok/s (13.4 ms/step) | 5,100 tok/s (12.5 ms/step) |
| Decode, batch 192 (GPU kernel time) | — | 8,200 tok/s | 7,900 tok/s | 9,100 tok/s |

- I left out decode for vLLM's defaults: that profile ran on random-token prompts, which make MoE decode look faster
  than it is (see "Real text, not random tokens" above).
- The batch-192 numbers count only GPU kernel time, so they are a ceiling, not what a client sees.
- These come from single-prompt timings, so TTFT also includes tokenizing, scheduling and one decode step. Short
  prompts prefill less efficiently (a 512-token prompt runs at about 16k tok/s on vLLM), so the true prefill share
  under load is, if anything, a bit higher than the estimate below.
- vLLM's best config adds speculative decoding on top. Each step then produces 2.26 tokens per request instead of
  one, so its real decode rate is well above these.

I cross-checked the under-load numbers against each server's own logs. SGLang's count of prompt tokens it prefilled
matches the client exactly. vLLM's own throughput log matches within 0.1%.

### Putting the two together

Divide the prefill load by the prefill speed and you get the share of the GPU spent just reading prompts:
- **vLLM tuned at 10 req/s:** 26,220 / ~44,000 ≈ 60% of the GPU on prefill, leaving ~40% for decode.
- **SGLang tuned at 7 req/s:** 18,122 / ~34,000 ≈ 53% already on prefill.

That's the whole story of this workload in one line. Prefill eats more than half the GPU, so the engine with faster
prefill (vLLM, with CUDA graphs) can take more requests before decode runs out of room. On SGLang, prefill speed is
the next thing to fix.

## The short runs fooled me

The quick 60-second runs said vLLM's defaults could handle 8 req/s. The 300-second runs said no: TPOT was 62–80 ms
there. The typical (median) request looked about the same in both; only the slowest 5% got worse.

The culprit is the mix of prompt lengths:
- Only 10% of requests are long 16k-token prompts, but they make up 64% of all the prompt tokens.
- They arrive at random, so sometimes they bunch up. At 8 req/s, about 6% of 10-second windows contain 13 or more of
  them.
- That's roughly 4.4 seconds of extra prefill work landing in 10 seconds, and every request decoding at that moment
  slows down.

A 60-second run contains about 6 of those windows, and a 300-second run about 30. The slowest 5% comes from those
bunches, so a short run can easily miss them.

Here's the reassuring part. One of my long runs was interrupted when the cloud machine got reclaimed, and it ran again
from scratch on a fresh one. Every 95th-percentile number came back within 1–4 ms. So the variation comes from the
random arrivals, not from the server being flaky.

A day later I re-ran both best configs on fresh machines, with the same seed. The token counts came back identical,
as they should, since the requests are the same. Latency moved a little: vLLM's p95s were 2–4% higher, and SGLang's
9–13% higher (first token 0.95 s, token time 38 ms). Both still pass, but SGLang has less headroom at 7 req/s than
the first run suggested. Different machines on the same GPU type do differ a bit.

The short runs still ranked every config correctly; they were just optimistic about where the limit was. My takeaway:
use short runs to compare, and long runs to report.

## Takeaways

If you're serving this model:
- **On vLLM:** raise `max_cudagraph_capture_size`, store the DeltaNet state in BF16, and turn on MTP with 2 draft
  tokens.
- **On SGLang:**
  - Store the state in BF16, and check the log for which DeltaNet prefill kernel it picked.
  - If you turn on MTP, set `--max-running-requests` yourself.
- **Benchmark with real text.** Random tokens make MoE models look faster than they are.
- **Run your load tests long enough** to catch bursts of long prompts.

And one habit I'd keep for any project like this: write down what you expect before each run. Two of my guesses were
wrong, and having the prediction on paper is what made that obvious instead of something I'd explain away.

Everything (code, configs with their written predictions, raw results, and a longer explainer with all the arithmetic)
is at [ved1beta/qwen4-serve](https://github.com/ved1beta/qwen4-serve).
