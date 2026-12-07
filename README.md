# qwen4-serve: Qwen4-35B-A3B on SGLang and vLLM, bring-up to fast

**Goal:** a baseline, a profile, 2–3 real measured improvements, then one blog post and an X thread
(published by **2027-02-01**). Every number must be explainable, and every gain must pass the quality gate.

- **Model:** `Qwen/Qwen4-35B-A3B` (BF16, 113.6 GB) and `Qwen/Qwen4-35B-A3B-FP8` (60.2 GB), released 2026-12-03.
  - 35B MoE parameters (about 3.3B active per token) + 20B n-gram embedding + 2B MTP + a vision encoder.
  - Layout: 10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention); 256 experts, 8 routed + 1 shared per token;
    4 hyper-connection streams.
- **Hardware:** 1× H200 141 GB on Modal (`H200`, $4.99/h).
  - Why not H100: the BF16 checkpoint needs 72.7 GB on the GPU even with the n-gram table in host RAM.
    That leaves an H100 no room for cache, and the quality gate needs a BF16 reference.
  - Deferred: B200 / NVFP4 and multi-GPU.
- **Engines:** official day-0 images, pinned by digest in `modal_app.py`.
  - `lmsysorg/sglang:qwen4`, which is SGLang PR #55182.
  - `vllm/vllm-openai:qwen4`.
  - Each run records the versions it actually used in `env.json`.

## Result (finals: 300 s × 2 seeds, worse seed; real ShareGPT text; p95 TTFT ≤ 1 s and p95 TPOT ≤ 50 ms)
| Engine | defaults | best config | $/M output tokens |
|---|---|---|---|
| vLLM | 6 req/s | **10 req/s**: `vllm-v5` (CUDA graphs to 8192 + BF16 SSM state + MTP ×2) | $0.79 → **$0.47** |
| SGLang | 6 req/s | **7 req/s**: `sglang-s5` (BF16 SSM state + in-place QSA decode + GDN FlashInfer prefill) | $0.79 → **$0.67** |

Every change passes the quality gate: GSM8K within 1 point of BF16, and the 32k needle test.
- Why each change works, with the arithmetic: [EXPLAINER.md](EXPLAINER.md).
- What broke along the way: [BREAKS.md](BREAKS.md).
- Write-up drafts: [BLOG.md](BLOG.md) and [THREAD.md](THREAD.md).
- Upstream drafts, not yet filed: [upstream/](upstream/).

## How to run
```sh
./mx run download.py                                           # CPU only, once: both checkpoints + GSM8K
./mx run modal_app.py::build_check                             # CPU only: images build, versions
./mx run --detach modal_app.py::quality --config vllm-bf16-ref # GSM8K (1319) + 32k needle
./mx run --detach modal_app.py::bench   --config sglang-default # screen: 60 s/rate, seed 0
./mx run --detach modal_app.py::profile --config vllm-default --batch 256
./waitrun.sh sglang sglang-default                             # pull to results/, print
python3 bench/report.py                                        # results table
```
`mx` pins Modal's image builder version for this project.

## Protocol
- **Workload:** Poisson arrivals.
  - 90% of prompts are 1024 ± 25% tokens, 10% are 16384 ± 25% tokens. Every request gets 300 output tokens
    (`ignore_eos`), thinking off.
  - Warm-up is excluded. Throughput counts only the measurement window, not the drain tail.
- **SLO:** p95 TTFT ≤ 1 s **and** p95 TPOT ≤ 50 ms, with zero errors.
  - Headline: the max request rate (and output tok/s) that meets the SLO, plus $/M output tokens at that rate.
- **Screens:** 60 s per rate, seed 0. Used only to rank configs.
- **Finals:** 300 s per rate, seeds 0 and 1; the worse seed is reported. Only finals go in the write-up.
- **Quality gate:**
  - GSM8K: full test set (1319), zero-shot, greedy, seed 0, thinking off, same prompt on both engines.
  - Needle: 20 retrievals at 32k context across 5 depths. This exercises the sparse-attention indexer.
  - A config fails if GSM8K is more than 1 point below the BF16 reference, or if it loses any needle the
    reference finds.
- **Kernel checks:** each run saves `selection.txt` (the backends and kernels the engine chose) and flags any
  fallback warning. Flagged runs don't count until explained.

## Plan
| Phase | What | Est. $ |
|---|---|---|
| 0 | Recon, memory math, plan (EXPLAINER §0) | 0 |
| 1 | Bring-up both engines, BF16 quality reference, FP8 baselines (screens) | ~10 |
| 2+3 | Profile decode/prefill at fixed batch, find the gaps, 2–3 one-flag fixes, each predicted then measured | ~12 |
| 4/5 | Candidate improvements: BF16 SSM state, FP8 KV/indexer, MTP spec decoding | ~9 |
| 7 | Finals (baseline + best, both engines), write-up, upstream issue/PR | ~14 |
| | **Total** | **~45** |

## Cost ledger (H200 $4.99/h + CPU/RAM)
| Date | Run | GPU min | ≈ $ |
|---|---|---|---|
| 2026-12-05 | CPU only: image builds (both engines), download FP8 + BF16 + GSM8K (~15 min, 2 × 8 cores) | 0 | ~0.20 |
| 2026-12-05 | vllm-bf16-ref quality (startup 306 s, GSM8K 95.75%, needle 20/20) | 8 | 0.75 |
| 2026-12-05 | vllm-default (startup 228 s, GSM8K 95.53%, needle 20/20; load curve INVALID, BREAK-002) | 12 | 1.11 |
| 2026-12-05 | sglang-default crash loop (BREAK-001) + relaunch stopped for BREAK-002 (estimated) | ~4 | ~0.40 |
| 2026-12-05 | sglang-default (startup 316 s, GSM8K 95.68%, needle 20/20, screen best 4 rps) | 13 | 1.23 |
| 2026-12-05 | vllm-default rerun (prefix hit 0.0%, screen best 6 rps) | 10 | 0.99 |
| 2026-12-05 | vllm-v1 chunk 2048 (refuted: saturated at 6 rps) | 7 | 0.64 |
| 2026-12-05 | sglang-s1 chunk 2048 (6 rps latency ok, 1 conn reset) | 10 | 0.97 |
| 2026-12-05 | sglang-s2 BF16 SSM state (GSM8K 96.21%, needle 20/20, cap 244, best 6 rps) | 14 | 1.31 |
| 2026-12-05 | profile_full vllm-default (prefill scan, mixed stall, 7 kernel traces) | 6 | 0.49 |
| 2026-12-05 | profile_full sglang-s2 (same) | 9 | 0.74 |
| 2026-12-06 | CPU: ShareGPT prompt pool (30k conversations) | 0 | ~0.02 |
| 2026-12-06 | real-text rebaseline: vllm-default 1.00, sglang-default 0.89, sglang-s2 1.05 | 33 | 2.94 |
| 2026-12-06 | vllm-v2 CUDA graphs to 8192 (best 10 rps) | 13 | 1.21 |
| 2026-12-06 | vllm-v3 BF16 SSM state + quality (GSM8K 96.29%, best 8 rps) | 12 | 1.19 |
| 2026-12-06 | profile_full vllm-v2: startup timeout (budget window too short for 267 s startup) | ~4 | ~0.35 |
| 2026-12-06 | profile_full vllm-v2 (TTFT 2k 104 -> 58 ms, stall 98 -> 38 ms, MoE on real text) | 8 | 0.70 |
| 2026-12-06 | vllm-v4 v2 + BF16 state + GSM8K (96.21%, best 10 rps) | 13 | 1.22 |
| 2026-12-06 | profile_full sglang-s3 (attention 5.17 -> 1.71 ms at bs192) | 8 | 0.64 |
| 2026-12-06 | sglang-s3 + GSM8K + needle (95.60%, 20/20; best 8 rps) | 12 | 1.14 |
| 2026-12-06 | CPU: source dumps (one crash-looped script, stopped) | 0 | ~0.02 |
| 2026-12-06 | profile_full sglang-s2 on real text (step bs192 24.16 -> 21.35 ms with s3) | 6 | ~0.59 |
| 2026-12-06 | vllm-v5 MTP 2 drafts + GSM8K + needle (96.13%, 20/20; 14 rps passes screen) | 12 | 1.18 |
| 2026-12-06 | sglang-s4 MTP 2 drafts + GSM8K + needle (95.45%, 20/20; cap reset to 48 -> best 6 rps) | 12 | 1.10 |
| 2026-12-06 | CPU: MTP source/config reads (5 calls) | 0 | ~0.03 |
| 2026-12-06 | sglang-s5 GDN BF16 FlashInfer fix: profile_full ($0.70) + screen + GSM8K + needle ($0.89) (95.68%, 20/20; best 8 rps, 10 rps marginal) | 8+12 | 1.58 |
| 2026-12-06 | CPU: SGLang unit tests for the fix + failed launches (plain `modal`, not ./mx) | 0 | ~0.05 |
| 2026-12-06 | sglang-s6 MTP + cap 144 + GSM8K (96.44%; 8 rps passes, MTP loses to s5 at 10 rps) | 12 | 1.14 |
| 2026-12-06 | FINAL vllm-default 6,8,10 rps x 300 s x 2 seeds (knee 6 rps) | 35 | 3.35 |
| 2026-12-06 | FINAL vllm-v5 12,14 rps (16 skipped, saturated; 12 fails) | 30 | 2.82 |
| 2026-12-06 | FINAL sglang-default 6,8 rps (10 skipped; knee 6 rps) | 27 | 2.59 |
| 2026-12-06 | FINAL sglang-s5 8,10,12 rps (all fail), 2nd container | 40 | 3.77 |
| 2026-12-06 | FINAL sglang-s5 1st container, preempted after 27 min (BREAK-006) | 27 | ~2.60 |
| 2026-12-07 | FINAL vllm-v5 6,8,10 rps (knee 10 rps) | 39 | 3.70 |
| 2026-12-07 | FINAL sglang-s5 6,7 rps (knee 7 rps) | 27 | 2.53 |
| 2026-12-07 | RECHECK vllm-v5 @10 + sglang-s5 @7, 300 s seed 0 (tokens identical; p95 +2-4% / +9-13%, both pass) | 23 | 2.18 |
| | **Total so far** | | **≈ 47.49** |

## Results
(screens and finals, from `python3 bench/report.py`)
