# Serving Qwen4-35B-A3B: what we found and why

One section per finding: what we saw, how we found it, the arithmetic, the fix, the measured result, the lesson.

## 0. Before any GPU: where the bytes are

### What the checkpoint actually holds
Sizes come from the safetensors headers, summed per tensor family:

| Part | BF16 | FP8 checkpoint |
|---|---|---|
| Routed experts (40 layers × 256 × 3 × 2048 × 512) | 64.4 GB | 32.2 GB (FP8, 128×128 block scales) |
| n-gram embedding (10M rows × 2048) | 41.0 GB | 20.5 GB (FP8) |
| Gated DeltaNet projections (30 layers) | 2.0 GB | 2.0 GB (BF16) |
| MTP layer | 1.7 GB | 0.9 GB |
| embed + lm_head (248,320 × 2048 each) | 2.0 GB | 2.0 GB |
| Vision encoder | 0.9 GB | 0.9 GB |
| Hyper-connections, attention, shared experts, indexer | 1.5 GB | 1.5 GB |
| **Total** | **113.6 GB** | **60.2 GB** |

"35B" undercounts what you have to store: 113.6 GB ÷ 2 bytes = 57B parameters.

**Moving the n-gram table to host RAM is almost free.** It's an embedding table: each token reads 16 rows of
2048 values, which is 32 KB per token in FP8. Even at 100k prefill tok/s that is 3.2 GB/s over PCIe, against
roughly 50 GB/s available. It still costs memory: the GPU keeps 39.7 GB (FP8) or 72.7 GB (BF16).

**Active parameters per token**, counting only the matrix multiplies:

| Part | Per token |
|---|---|
| MoE, 9 experts × 3.1M × 40 layers | 1.13B |
| DeltaNet layers | 1.01B |
| Attention | 0.27B |
| Hyper-connections | 0.35B |
| LM head | 0.51B |
| **Total** | **≈ 3.3B** |

### What each sequence costs in memory
- **Attention KV cache:** only the 10 sparse-attention layers have one. Per token: 10 layers × 2 (K and V) ×
  2 KV heads × 256 × 2 bytes = **20 KB in BF16**. The indexer's compressed keys add about 0.3 KB per token.
- **Gated DeltaNet state:** fixed size, whatever the context length. 30 layers × 32 heads × 128 × 128 × 4 bytes
  = **63 MB per sequence in FP32**, or 32 MB in BF16. The conv state adds 1.5 MB.

A 4k-token sequence therefore costs 85 MB of KV plus 63 MB of state.

The table below assumes about 8 GB for activations, CUDA graphs and workspace:

| Setup | Free for cache | Seqs at 4k | Seqs at 32k |
|---|---|---|---|
| H200, FP8, table in host RAM | ~79 GB | ~530 | ~106 |
| H200, BF16, table in host RAM | ~46 GB | ~310 | ~62 |
| H100, FP8, table in host RAM | ~26 GB | ~175 | ~35 |

### Decode prediction: the recurrent state rivals the weights
Decode is limited by memory bandwidth. At batch 256 almost every expert gets touched, since
(1 − 8/256)^256 ≈ e^−8 ≈ 0. Each decode step then moves these bytes:

| Traffic per step | Bytes | Time at ~4.0 TB/s achievable on H200 |
|---|---|---|
| All expert weights (FP8) | 32.2 GB | 8.0 ms |
| DeltaNet state, read + write, FP32 | 256 × 63 MB × 2 = 32.2 GB | 8.0 ms |
| KV for ≤2048 selected tokens | 256 × 42 MB = 10.7 GB | 2.7 ms |
| Dense BF16 weights | 4.5 GB | 1.1 ms |
| **Total** | | **≈ 20 ms per step → ~12.8k output tok/s ceiling** |

Prediction to test: at high batch the FP32 recurrent state moves as many bytes as all the expert weights. Storing
it in BF16 (`--mamba-ssm-dtype bfloat16`) should cut about 4 ms per step, but it has to pass the quality gate.

## 1. The state pool, not the KV cache, caps SGLang's concurrency
**Saw:** sglang-default queued at 12 req/s (p95 TTFT 9 s) with the KV pool 85% empty.
**Found:** the startup log: `max_running_requests is capped to 125 by the mamba state cache (max_mamba_cache_size=625,
5 state slots per request)`. The pool is 36.7 GiB ÷ 625 slots = 63.0 MB per slot. §0 predicted 62.9 MB:
30 layers × 32 heads × 128 × 128 × 4 bytes.
**Why 5 slots per request:** the radix cache keeps state checkpoints at prefix boundaries. Attention KV can be cut at any
token; a recurrent state can't, so it has to be stored per checkpoint.
**Fix:** `--mamba-ssm-dtype bfloat16` halves each slot. The pool grows to 1,223 slots and the cap to 244 (predicted
~250).
**Measured (screens):** GSM8K 96.21% (BF16 ref 95.75%), needle 20/20. At 8 req/s, TPOT p95 53 → 49.5 ms. In the decode
profile at batch 192, the recurrent-update kernel went from 6.27 ms (vLLM, FP32 state) to 3.50 ms: 0.56×, close
to the 0.5× the byte count predicts.
**Lesson:** on a hybrid model, size the concurrency limit from the per-sequence state, not from the KV cache.

## 2. A prefill step on vLLM costs ~100 ms before it does any work
**Saw:** halving the prefill chunk (8192 → 2048) should have shortened every stall. Instead vLLM saturated at 6 req/s
(vllm-v1). SGLang made the same change and kept up.
**Measured, one request at a time (vllm-default):**

| Prompt (tokens) | 561 | 2,159 | 8,578 | 17,139 |
|---|---|---|---|---|
| TTFT | 105 ms | 104 ms | 253 ms | 383 ms |
| GPU kernel time (trace) | 24 ms | 52 ms | 181 ms | 354 ms |
| GPU busy | 19% | 41% | 82% | 97% |

Four times the tokens cost the same time, so a ~100 ms floor sits underneath. The trace shows what it is made of:
- **Many small gaps, no big stall:** 2,644 kernels with 1,817 idle gaps in between, and only one gap over 1 ms.
- **The arithmetic:** ~100 ms ÷ 2,644 launches ≈ 40 µs of CPU per kernel. That is Python dispatch plus a launch, the
  cost CUDA graphs exist to remove.
- **Why no graph:** vLLM's `max_cudagraph_capture_size` defaults to 512 tokens, so any step over 512 runs eager. A
  step carrying a prefill chunk is always over 512.
- **Comparison:** SGLang captures prefill-shape graphs (`Capturing prefill shape (num_tokens=8192)`). Its 512-token
  TTFT is 58 ms, with a smaller floor (GPU busy 34%, ~20 µs per kernel).

**Why it hurts the load test:** with 64 streams in pure decode (11.7 ms per step), injecting one 2k prompt cost every
decoder 98 ms on vLLM and 65 ms on SGLang. Smaller chunks mean more mixed steps, and each one pays the floor again.
That is why vllm-v1 got worse.
**Fix (vllm-v2):** `--compilation-config '{"max_cudagraph_capture_size": 8192}'`, so vLLM captures graphs up to 8,192
tokens.

| | default | v2 | predicted |
|---|---|---|---|
| TTFT, ~540-token prompt | 105 ms | **33.9 ms** | ~35 ms |
| TTFT, ~2k prompt | 104 ms | **58.0 ms** | ~60 ms |
| GPU busy, 2k prefill | 41% | 86% | |
| Stall to 64 decoders from one 2k prompt | 98 ms | **38.2 ms** | ~55 ms |
| Fixed cost per request (fitted) | 85 ms | 19 ms | |

**Load test (real-text screen):**
- At 8 req/s, p95 TPOT halved, 48.0 → 22.6 ms, and p95 TTFT went 0.65 → 0.51 s.
- The best rate under the SLO went from 8 to 10 req/s (2,790 output tok/s, TTFT 0.74 s, TPOT 34.6 ms).

**What it costs:**
- Graph capture takes 176 s instead of 24 s, so startup goes from 120 s to 267 s.
- The graphs hold 6.56 GiB instead of 1.38 GiB, which comes out of the KV pool. On an H200 we don't need that memory.

**Lesson:** when a step's time doesn't scale with its tokens, compare the GPU-busy % to the kernel sum before you
touch any kernel.


## 3. Decode is at the memory roofline on both engines
At batch 192 the GPU is 98–99% busy on both engines. The step is about 20 ms on each: 19.7 ms vLLM, 19.9 ms SGLang.
- **MoE: synthetic prompts flattered it by 22%.**
  - **The prediction:** with uniform routing, the chance an expert goes untouched at 192 tokens × 8 experts is
    (1 − 8/256)^192 ≈ 0.2%, so the whole 32.2 GB of FP8 experts is read every step. At the 4.8 TB/s spec that takes
    ≥ 6.7 ms.
  - **On random-token prompts:** `fused_moe_kernel` took 5.87 ms. That would be 5.5 TB/s, which is impossible, so
    many experts were skipped. The model's output on random tokens is repetitive, so its routing concentrates on
    fewer experts.
  - **On real ShareGPT text (vllm-v2 profile):** the same kernel takes 7.53 ms. That is 4.28 TB/s, 89% of peak,
    which is consistent with reading every expert. The whole step went from 19.7 to 21.6 ms.
  - **Lesson:** benchmark MoE models on real text. Random tokens make decode look faster than it is.
- **DeltaNet state:** see §1. It is the other large byte stream, and it shrinks with BF16.
- **Where the engines differ: the attention path.**

## 4. SGLang copies the selected KV before attending to it
At batch 192, attention takes 5.17 ms per decode step on SGLang and 1.77 ms on vLLM.
- **vLLM** runs one kernel, `_qsa_sparse_paged_gqa_splitk_kernel`. It reads the selected tokens' K/V where they sit in
  the paged cache: 1.77 ms.
- **SGLang** runs two:
  - `_compact_kv` (3.44 ms, 10 calls per step, one per attention layer) gathers the selected K/V into a contiguous
    buffer.
  - FA3's `flash_fwd` (1.73 ms) then reads that buffer.
- **The byte count:** that is one read plus one write for the gather, plus one more read for attention, so 3× the KV
  bytes. The time ratio is (3.44 + 1.73) ÷ 1.77 = 2.9×.
- **Both are bandwidth-bound:** for that one read, FA3 takes 1.73 ms against vLLM's 1.77 ms, about the same.
- **Cost:** the gather is 3.4 ms of SGLang's 19.9 ms step, about 17%, and it grows with batch size: 1.36 ms at
  batch 64.
- **The win available:** an attention kernel that reads the paged KV in place, as vLLM's does, would save it. This is
  the strongest upstream candidate so far; next is to read `_compact_kv` and its call site.

**Source (SGLang commit b69214f, `layers/attention/qwen_sparse_attn_backend.py`, `_forward_paged_attention`):**
- **Blackwell and AMD read in place.** SM100/SM120 GPUs run FlashInfer's paged `trtllm_batch_decode_with_kv_cache`
  (`_resolve_trtllm_sparse_decode`, validated there only). AMD runs FlyDSL.
- **Every Hopper (SM90) GPU takes the fallback**, in two steps:
  - `qwen_sparse_kv_extraction_compact_triton` copies each selected token's K and V from the paged pool into a BF16
    scratch buffer (`_get_fa2_scratch`).
  - `flash_attn_varlen_func` then reads the scratch.
- **The code's own comment** calls this "a prefill-shaped kernel at decode row counts".
- **So there's no in-place path on Hopper.** Yet FA3 can read the paged pool directly: SGLang's regular FA3 backend
  calls `flash_attn_with_kvcache` with a `page_table` at page size 1.
- **Candidate fix:** map the top-k positions to pool slots (`req_to_token`, a few KB) and pass them as a
  page-size-1 page table.
- **Prediction at batch 192:** attention 5.17 → ~2 ms, decode step 19.9 → ~17 ms (−15%). Bit-identical math apart
  from the order of the softmax reduction.

**Fix (sglang-s3, `serve/patches/sglang_qsa_sm90_inplace.py`):**
- **The change:** about 30 lines in the Hopper fallback. The selected tokens' pool slots, looked up from
  `req_to_token` exactly as `_compact_kv` does, become a page-size-1 `page_table` for FA3's `flash_attn_with_kvcache`.
  `valid_counts` becomes `cache_seqlens`, and there is no scratch copy.
- **Safety:** the patch asserts the source md5 and its single anchor, and is applied at container start only for this
  config.

| Decode attention per step (kernel trace) | s2 (gather + FA varlen) | s3 (FA3 in place) | predicted |
|---|---|---|---|
| batch 64 | 2.10 ms | **0.71 ms** | ~0.7 ms |
| batch 192 | 5.17 ms | **1.71 ms** | ~2 ms (vLLM in place: 1.77 ms) |

**Quality:** GSM8K 95.60% (s2: 96.21%; one standard error on 1,319 questions is ~0.55 pt), needle 20/20.
**Load test (screen):** at 10 req/s, p95 TPOT went 82 → 60 ms. The best rate is still 8 req/s, because now TTFT
binds: 1.19 s at 10 req/s. The decode fix is real but SGLang's next wall is prefill (§5).
**Lesson:** a fallback path written for correctness ("gather, then call the kernel we have") can cost 3× the bytes. The
fix needs no new kernel, just the paged entry point the library already had.
**Same-workload check (s2 re-profiled on real text, 2026-12-06):** the table above compared s2 on random prompts with
s3 on real text. Both on real text:

| Kernel time per decode step | s2 | s3 | change |
|---|---|---|---|
| batch 64: attention | 1.89 ms | 0.71 ms | −1.18 ms |
| batch 64: whole step | 15.35 ms | 14.33 ms | −6.6% |
| batch 192: attention | 4.86 ms | 1.71 ms | −3.15 ms |
| batch 192: whole step | 24.16 ms | 21.35 ms | **−11.6%** |
| batch 64, pure decode, client-measured | 13.35 ms | 12.47 ms | −6.6% |

- **The step saving equals the attention saving.** At batch 192 the step got 2.8 ms faster against an attention
  saving of 3.15 ms; the small difference is the slot-lookup gather, which moved into the copy/mem category.
- **Nothing else moved:** MoE, GDN and dense GEMM are within ±0.15 ms.
- **The prediction:** I had predicted −15% from the random-text baseline, where the step was 19.9 ms. On real text
  the step is larger, because routing spreads over more experts (§3), so the same ~3 ms saving is a smaller share.
- **Prefill is unchanged at every length** (8k: 199.6 vs 200.0 ms of kernels), as it should be: the patch touches
  only the decode path.

## 5. SGLang's remaining gap is prefill (open)
Same isolated prefill, real text, H200:

| | vLLM v2 | SGLang s3 |
|---|---|---|
| TTFT, 8k prompt | 187 ms | 246 ms |
| TTFT, 16k prompt | 359 ms | 447 ms |
| GPU busy, 8k / 16k | 96% / 98% | 70% / 81% |
| Fitted rate after fixed cost | 48k tok/s | 39k tok/s |

The 8k prefill breaks down as follows:
- **GPU idle:** about 78 ms on SGLang.
- **Kernels SGLang runs slower:**

  | Kernel category | vLLM | SGLang |
  |---|---|---|
  | norm / act / rope | 4.2 ms | 17.7 ms |
  | DeltaNet (Triton, because of BREAK-005, vs FlashInfer) | 12.2 ms | 22.5 ms |
  | copies | 3.3 ms | 8.3 ms |

To be profiled next.

### 5a. The DeltaNet row: a fix (config sglang-s5)
On SM90, FlashInfer's prefill kernel computes on FP32 state no matter what the pool stores: SGLang converts each
request's state to FP32 before the kernel and back to BF16 after. So a BF16 pool loses nothing by using it, and only
the default-selection check stood in the way (BREAK-005). With that check relaxed:

| 8k prompt, real text | s2 (Triton) | s5 (FlashInfer) | 16k prompt: s2 | s5 |
|---|---|---|---|---|
| Recurrence kernels | 18.5 ms | 8.4 ms | | |
| All DeltaNet kernels (incl. conv1d, split) | 28.2 ms | 18.3 ms | 55.7 ms | 35.1 ms |
| All kernels in the prefill | 199.6 ms | 191.3 ms | 389.9 ms | 368.9 ms |
| Prefill slope (fit over 512-16k) | 25.1 us/token | 23.8 us/token | | |

The arithmetic matches the prediction: about 10 ms saved out of a roughly 250 ms 8k prefill is 4%, and the slope
moved by 1.3 of 25.1 us/token, which is 5%. Quality holds: GSM8K 95.68% and needle 20/20.

The screen improved more than that, but part of the gain is the client, not the fix:
- At 10 rps, p95 TTFT dropped from 1.19 to 0.96 s and now passes. p95 TPOT is 50.6 ms, just over the 50 ms limit.
- The s3 screen ran with a lagging load generator (send-lag p99 78-157 ms), while this one did not (2 ms), so part
  of that TTFT gain belongs to the client.
- Finals settle it.

Still open in this section: norm/act (17.7 vs 4.2 ms) and the GPU-idle time (~70 ms at 8k).

## 6. MTP speculative decoding: buying back the memory-bound decode step
**The idea.** The checkpoint ships a 1-layer MTP head (2B parameters, trained to predict several steps ahead).
- **Each step:** the head drafts 2 tokens (2 cheap passes), and the full model verifies all 3 positions of every
  request in one forward pass.
- **Why it's cheap:** decode is memory-bound (§3). Verifying 3 tokens per request reads the same weights as decoding
  1, so it costs much less than 3 steps.

**The arithmetic (vLLM v2 profile, real text).**
- **Step time:** 13.3 ms at batch 64 and 21.6 ms at batch 192, so step ≈ 9.1 ms fixed + 0.065 ms per token.
- **At batch 64 with 2 drafts:** the verify step carries 192 tokens, so it costs ~21.6 ms, plus ~1 ms for the
  drafts.
- **Tokens per step:** if a draft is accepted with probability p, a step yields 1 + p + p² tokens. At p ≈ 0.8 that is
  2.4 tokens, so ~9.5 ms per token instead of 13.3 (−30%).
- **The break-even:** at batch 192, the verify step carries 576 tokens and costs ~47 ms, so ~19 ms per token against
  21.6. The gain disappears near batch 200, where decode stops being memory-bound.

**Measured (screens, real text).**
- **Acceptance length:** 2.24–2.28 on vLLM and 2.36 on SGLang, against a maximum of 3 and a prediction of ~2.4.
- **Draft acceptance:** 64% of drafts accepted.
- **Quality passes:** vLLM GSM8K 96.13% with needle 20/20; SGLang 95.45% with needle 20/20.

| p95 TPOT / p95 TTFT | 8 req/s | 10 req/s | 12 req/s | 14 req/s |
|---|---|---|---|---|
| vllm-v4 (no MTP) | 21.4 ms / 0.52 s | 31.4 ms / 0.72 s | 56.3 ms / 0.99 s ✗ | 58.0 ms / 0.76 s ✗ |
| vllm-v5 (MTP, 2 drafts) | **14.8 ms** / 0.59 s | **21.0 ms** / 0.84 s | 36.1 ms / 1.11 s ✗ | **37.6 ms / 0.89 s ✓** |

- **TPOT:** it fell 31–36% at every rate, more than the −25% I predicted. I had guessed that heavier mixed steps
  would eat the gain at 12 req/s; they did not.
- **The cost:** TTFT rose 0.07–0.13 s at 8–12 req/s, because every step the prefill shares is now heavier.
- **14 req/s passes but 12 req/s fails, on TTFT by 0.11 s.** That inversion is 60-second screen noise: the 10% of
  16k-token prompts make the tail lumpy. The knee is somewhere between 12 and 14 req/s, and the finals (300 s × 2
  seeds) will settle it.
- **Why it matters for cost:** if the knee holds at 12–14 req/s, cost per output token falls 17–29% against vLLM's
  previous best of 10 req/s. That is the cheapest serving change in the project: one flag and no new kernel.

**SGLang (sglang-s4).**
- TPOT dropped the same way: 25 → 15.8 ms at 6 req/s, and 36.6 → 26.3 ms at 8 req/s.
- TTFT went the other way: 2.3 s at 8 req/s, and 14.5 s at 10 req/s.
- **Cause, from the log:** `Max running requests is reset to 48 for speculative decoding`, and the verify and draft
  CUDA graphs are captured only up to batch 48.
- **Little's law:** 8 req/s × ~3.3 s per request is about 27 requests in flight on average, but Poisson bursts and the
  16k prompts push the peak past 48, so requests queue.
- **The pool allows more:** with the MTP intermediates, the mamba state pool holds 737 slots at 5 per request, about
  147 requests.
- **The lesson:** a default tuned for low-batch, latency-first serving quietly turns a throughput win into a loss.
  The next step is to raise the cap (`sglang-s6`, written but not yet run).

**Raising SGLang's cap (sglang-s6: `--max-running-requests 144`).**
- **What changed:** SGLang captured the verify and draft CUDA graphs up to batch 144 and allocated the mamba pool at
  739 slots. GSM8K 96.44%. Each step accepted 2.39 tokens on average.
- **The cap was the problem at 8 req/s:** TTFT fell from 2.30 to 0.91 s, so 8 req/s passes.
- **It does not fix 10 req/s:**

  | p95 TTFT / p95 TPOT at 10 req/s | |
  |---|---|
  | sglang-s5 (no MTP, prefill fix) | 0.96 s / 50.6 ms |
  | sglang-s6 (MTP) | 1.40 s / 51.2 ms |

- **Why:** at SGLang's knee, TTFT is set by prefill. Every chunk of prefill shares its step with a verify batch of up
  to 3 × 144 tokens instead of 144. MTP saves decode time per output token, but at this load the step is no longer
  memory-bound (§6 arithmetic: the gain vanishes near batch ~200 tokens per step), so nothing is left over for
  prefill.
- **Verdict:** my prediction for 10 req/s was refuted. MTP is a latency tool at low and medium load on SGLang
  (8 req/s TPOT: 30.8 → 28.8 ms against s5, 36.6 → 28.8 ms against s3), not a throughput tool.
- **Why it helps vLLM more:** vLLM's prefill is faster (§5), so its knee is set by TPOT, which is what MTP reduces.

## 7. Finals: the 60-second screens were optimistic near the knee
**Finals (300 s × 2 seeds, worse seed reported):**

| Config | 6 req/s | 8 req/s | 10 req/s | 12 req/s |
|---|---|---|---|---|
| vllm-default | **0.58 s / 37.4 ms ✓** | 0.87 s / 79.9 ms ✗ | 1.07 s / 95.2 ms ✗ | — |
| vllm-v5 (graphs + BF16 state + MTP) | 0.50 s / 11.9 ms ✓ | 0.76 s / 20.0 ms ✓ | **0.90 s / 26.3 ms ✓** | 1.87 s / 55.9 ms ✗ |
| sglang-default | **0.69 s / 35.6 ms ✓** | 6.47 s / 56.1 ms ✗ | — | — |
| sglang-s5 (BF16 state + in-place decode + GDN fix) | 0.63 s / 27.3 ms ✓ (7 req/s: **0.87 s / 36.5 ms ✓**) | 1.04 s / 85.6 ms ✗ | 1.83 s / 84.3 ms ✗ | saturated |

Cells are p95 TTFT / p95 TPOT.

**Headline (finals):**

| Engine | defaults | best config | output tok/s at the knee | $/M output tokens (GPU, $4.99/h) |
|---|---|---|---|---|
| vLLM | 6 req/s | **10 req/s** (vllm-v5) | 1,753 → 2,947 | $0.79 → **$0.47 (−40%)** |
| SGLang | 6 req/s | **7 req/s** (sglang-s5) | 1,753 → 2,077 | $0.79 → **$0.67 (−16%)** |

$/M = $4.99/h ÷ 3,600 s ÷ output tok/s. For example, 0.001386 ÷ 2,947 × 10⁶ = $0.47.

**Screens and finals agree away from the knee and disagree near it.**
- **At 6 req/s:** vllm-default p95 TPOT was 29.8 ms in the screen and 30.7 / 37.4 ms in the finals.
- **At 8 req/s:** the screen said 48.0 ms; the finals measured 62.3 and 79.9 ms.
- **The medians barely move** (40 → 44 / 48 ms). Only the tail does, and it depends strongly on the seed.

**Why: prefill demand is lumpy.**
- **Average demand:** a request averages 0.9 × 1,024 + 0.1 × 16,384 ≈ 2,560 prompt tokens. At 8 req/s that is about
  20,500 prompt tokens/s, roughly 40% of vLLM's isolated prefill rate (48k tok/s, §5) before any decode.
- **The long prompts dominate:** they are 10% of requests but 64% of prompt tokens.
- **Bursts:** the number of 16k prompts in a 10 s window is Poisson with mean 8. P(≥13) ≈ 6%, and such a window
  carries 13 × 16k ≈ 213k tokens of extra prefill, about 4.4 s of GPU time at 48k tok/s. Every decode step in it
  slows down.
- **What the windows see:** a 60 s screen contains 6 such windows and a 300 s final contains 30. The final sees the
  bursts that set p95; one 60 s sample often does not.
- **The variance is in the workload sample, not the server:** the preempted sglang-s5 final re-ran the same seeds in
  a fresh container and reproduced each p95 within 1–4 ms (BREAK-006).

**Lesson:**
- **Use screens to rank configs, not to set the headline.** They ranked the changes correctly.
- **With a heavy-tailed length mix, run the final grid below the screen's knee.** Ending the grid at the screen's
  knee left vllm-v5 and sglang-s5 with no passing rate measured; a second final at lower rates filled the gap.
