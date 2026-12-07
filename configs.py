"""Every server configuration we run, as code. One knob changed per step; `why` is written BEFORE the run,
`result` after. Unless a result says "final", numbers are screens (60 s window, seed 0).

    ./mx run --detach modal_app.py::bench --config sglang-default

Workload (all bench runs): Poisson arrivals; 90% 1024 +/-25% in, 10% 16384 +/-25% in; 300 out (ignore_eos);
thinking off. SLO: p95 TTFT <= 1 s AND p95 TPOT <= 50 ms. Throughput = steady-state output tok/s per H200.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    engine: str
    model: str  # key of modal_app.MODELS: "fp8" | "bf16"
    extra: str
    parent: str | None
    change: str
    why: str
    result: str = "(not run)"
    rates: str = "4,8,12,16,20,24"


CONFIGS: dict[str, Config] = {
    # ---------------------------------------------------------------- quality reference
    "vllm-bf16-ref": Config(
        "vllm", "bf16", "", None,
        change="BF16 checkpoint, engine defaults",
        why="quality reference for the gate (GSM8K full + 32k needle). BF16 GPU-resident weights 72.7 GB fit only "
            "on the H200 (141 GB); FP8 configs must land within 1 point of this",
        result="GSM8K 95.75% (1319, 0 unparsed); needle 32k 20/20 (all 5 depths). Gate: GSM8K >= 94.75%, needle 20/20. "
               "66.28 GiB on GPU after load (predicted 67.7 GiB: 72.7 GB); n-gram table BF16 on CPU, pinned. "
               "Backends: QSA Triton, MoE FlashInferCuteDSLSm90Experts, GDN FlashInfer. max-model-len 1,048,576"),
    # ---------------------------------------------------------------- baselines (FP8, engine defaults)
    "sglang-default": Config(
        "sglang", "fp8", "", None,
        change="engine defaults (FP8 checkpoint, no spec decoding, no recipe flags)",
        why="the before picture. Prediction: concurrency capped by the GDN/mamba state pool, as with GigaChat4 "
            "(63 MB FP32 state/seq; radix cache keeps extra state slots per request)",
        result="screen: best 4 rps, 1075 tok/s (p95 TTFT 0.44 s, TPOT 13.9 ms). 8 rps fails both SLOs (1.27 s / 53 ms; "
               "ITL p99 286 ms = prefill-chunk stalls); 12 rps queues (TTFT p95 9 s, TPOT 44 ms). Prediction confirmed: "
               "max_running_requests capped to 125 by mamba pool (625 slots x 63.0 MB = 36.7 GiB, 5 slots/req) while "
               "the KV pool sits 15% used. GSM8K 95.68%, needle 20/20 (passes). fa3 attention, GDN decode triton / "
               "prefill flashinfer, MoE triton w/ triton-3.6 tuned config on triton 3.8, chunked prefill 8192. "
               "|| REAL TEXT (ShareGPT, 2026-12-06) screen: best 8 rps (TTFT 0.78 s, TPOT 40.1 ms); 12 rps queues on "
               "the 125 cap (TTFT 17 s) || FINAL: knee 6 rps (TTFT 0.69 s, TPOT 35.6 ms, 1753 out tok/s, $0.79/M out); 8 rps fails (6.47 s / 56.1 ms; screen 0.78 s / 40.1)"),
    "vllm-default": Config(
        "vllm", "fp8", "", None,
        change="engine defaults (FP8 checkpoint, no spec decoding, no recipe flags)",
        why="the before picture for vLLM; same workload and SLO as sglang-default",
        result="GSM8K 95.53%, needle 20/20 (passes). Screen (17:17 rerun, prefix-cache hit 0.0%): best 6 rps, "
               "1585 tok/s (p95 TTFT 0.59 s, TPOT 29.0 ms); 8 rps just misses (1.02 s / 51.0 ms); 10 rps 2.34 s / "
               "101 ms. MoE TritonExperts fp8, QSA Triton, chunked prefill 8192, max-model-len 1,048,576. "
               "|| REAL TEXT (ShareGPT, 2026-12-06) screen: best 8 rps, 2135 tok/s (TTFT 0.65 s, TPOT 48.0 ms); "
               "10 rps 0.91 s / 79.7 ms || FINAL (300 s x 2 seeds, worse seed): knee 6 rps (TTFT 0.58 s, TPOT 37.4 ms, 1753 out tok/s, $0.79/M out); 8 rps fails (0.87 s / 79.9 ms; screen said 48.0); 10 rps 1.07 s / 95.2 ms",
        rates="4,6,8,10,12,16"),
    # ---------------------------------------------------------------- tuning: one knob per step
    "vllm-v1": Config(
        "vllm", "fp8", "--max-num-batched-tokens 2048", "vllm-default",
        change="max_num_batched_tokens (prefill chunk per step) 8192 -> 2048",
        why="TPOT, not TTFT, is what fails first: at 8 rps TPOT p50 23 ms but p95 47 ms, ITL p95 134 ms. A step that "
            "carries an 8192-token chunk of a 16k prompt does ~8192 x 6.6 GFLOP = 54 TFLOP, ~135 ms at the ~400 "
            "TFLOP/s prefill rate we saw (needle: 47.7k prompt tok/s), and every decode stream waits for it. "
            "2048-token chunks cap a stall at ~35-40 ms. Prediction: TPOT p95 at 8 rps under 50 ms with margin, "
            "knee moves up one grid step; prefill efficiency drops a little (smaller GEMMs, 4x more steps)",
        result='screen: REFUTED. 4 rps fails (TTFT 2.98 s, TPOT 52 ms), 6 rps saturated (TTFT 26 s). Prefill throughput capped at ~10k tok/s vs ~48k at 8192: a prefill step costs ~200 ms whether it carries 2048 or 8192 tokens, so step time is mostly a fixed per-step cost, not FLOPs. SGLang at 2048 has no such cost (sglang-s1) -> vLLM-specific; profile target',
        rates="4,6,8,10,12,16"),
    "sglang-s1": Config(
        "sglang", "fp8", "--chunked-prefill-size 2048", "sglang-default",
        change="chunked prefill size 8192 -> 2048",
        why="same arithmetic as vllm-v1; at 8 rps SGLang's ITL p99 is 286 ms and TPOT p95 53 ms, while concurrency "
            "(Little's law: 8 x (0.15 + 299 x 0.032) = ~78) is still under the 125 cap. So at 8 rps the binding "
            "constraint is prefill stalls, not the state pool. Prediction: 8 rps passes",
        result='screen: 6 rps meets latency (TTFT 0.72 s, TPOT 34.4 ms) but 1/317 ClientOSError 104 (BREAK-004) -> not a pass until rerun; 8 rps fails (2.44 s / 65 ms). Prediction (8 rps passes) refuted: at 8 rps TPOT got worse (53 -> 65 ms) - 4x more prefill steps each still costs ~decode step + chunk',
        rates="4,6,8,10,12,14"),
    "sglang-s2": Config(
        "sglang", "fp8", "--mamba-ssm-dtype bfloat16", "sglang-default",
        change="GDN recurrent state FP32 -> BF16",
        why="halves the state (63 -> 32 MB/slot): pool of the same 36.7 GiB holds ~1250 slots -> cap 125 -> ~250. Also "
            "halves state traffic per decode step (EXPLAINER 0: at bs 256 FP32 state read+write = 32 GB/step ~ 8 ms). "
            "Little's law at 12 rps needs ~12 x 12.3 s = ~150 concurrent > 125, so this should remove the queueing at "
            "12 rps; prefill stalls still cap TPOT p95 (fixed separately in s1). Numerics change -> full quality gate",
        result='PASSES quality: GSM8K 96.21%, needle 20/20. Cap 125 -> 244 confirmed (max_mamba_cache_size 625 -> 1223, ssm_state 35.9 GB; predicted ~250). Screen: best 6 rps, 1585 tok/s (TTFT 0.62 s, TPOT 24.6 ms); 8 rps 1.25 s / 49.5 ms (default 1.27 s / 53 ms); 10 rps 1.11 s / 58.9 ms; 12 rps saturated (3.36 s) || REAL TEXT (ShareGPT, 2026-12-06) screen: best 8 rps (0.86 s / 36.4 ms); 10 rps 1.18 s / 82 ms; 12 rps 6.9 s',
        rates="4,6,8,10,12,14"),
    # ---------------------------------------------------------------- from the Phase 3 profiles (EXPLAINER 2-4)
    "vllm-v2": Config(
        "vllm", "fp8", "--compilation-config '{\"max_cudagraph_capture_size\": 8192}'", "vllm-default",
        change="CUDA graphs for steps up to 8192 tokens (default: up to 512)",
        why="Profile: every step over 512 tokens runs eager, ~2,640 kernel launches. Isolated 2k prefill: 52 ms of "
            "kernels in a 122 ms span (GPU busy 41%); 512-token prefill: 24 ms of kernels, TTFT 105 ms. ~800 idle gaps "
            "of 50 us-1 ms, no single big stall -> per-launch CPU cost, ~40 us x 2,640 = ~100 ms. Every step that "
            "carries a prefill chunk is >512 tokens, so every mixed step pays it: injecting a 2k prompt into 64 decoders "
            "stalls them 98 ms. Prediction: isolated 512/2k TTFT 105 -> ~35/~60 ms; 2k mixed stall 98 -> ~55 ms; on the "
            "load curve TPOT p95 at 8 rps 51 -> ~40 ms and 8 rps passes. Cost: graph memory + longer capture at startup",
        result='CONFIRMED, real-text screen: best 10 rps, 2790 tok/s (TTFT 0.74 s, TPOT 34.6 ms); at 8 rps TPOT p95 48.0 -> 22.6 ms, ITL p99 164 -> 155 ms, TTFT 0.65 -> 0.51 s; 12 rps 0.98 s / 61 ms. Cost: graph capture 24 -> 176 s, graph memory 1.38 -> 6.56 GiB, startup 120 -> 267 s',
        rates="4,6,8,10,12,16"),
    "vllm-v3": Config(
        "vllm", "fp8", "--mamba-ssm-cache-dtype bfloat16", "vllm-default",
        change="GDN recurrent state FP32 -> BF16 (same change as sglang-s2)",
        why="Profile, decode bs192: fused_recurrent_gated_delta_rule 6.27 ms/step (FP32 state, 192 x 63 MB x 2 = 24 GB "
            "-> 3.9 TB/s). SGLang's BF16 state runs the same kernel in 3.50 ms (0.56x). Prediction: bs192 decode step "
            "19.7 -> ~17 ms; TPOT p95 at 8 rps down ~2 ms. Must re-check which GDN prefill kernel vLLM picks with BF16 "
            "state (SGLang silently drops FlashInfer, BREAK-005). Numerics change -> full quality gate",
        result='quality PASSES (GSM8K 96.29%, needle 20/20); FlashInfer GDN prefill kept (unlike SGLang). Real-text screen: best 8 rps, TPOT 49.4 ms vs 48.0 default -> no gain at the knee: TPOT p95 is set by eager mixed steps (~100 ms each), not by decode-step bytes. Retest on top of vllm-v2',
        rates="4,6,8,10,12,16"),
    "vllm-v4": Config(
        "vllm", "fp8", "--compilation-config '{\"max_cudagraph_capture_size\": 8192}' --mamba-ssm-cache-dtype bfloat16",
        "vllm-v2",
        change="vllm-v2 + GDN recurrent state FP32 -> BF16",
        why="vllm-v3 showed no gain because eager mixed steps (~100 ms) set TPOT p95; v2 removed them, so decode bytes "
            "should now show. Profile (v2, real text, bs192): recurrent kernel 6.08 ms of a 21.6 ms step; BF16 halves "
            "its bytes (SGLang: 0.56x) -> ~-2.7 ms/step at bs192, ~-1.4 ms at bs~100 (the 10-12 rps regime). "
            "Prediction: TPOT p95 at 12 rps 61 -> ~55 ms (likely still fails), at 10 rps 34.6 -> ~32 ms; knee stays 10 "
            "rps unless 12 rps was marginal. Numerics as vllm-v3 (passed) but re-gated: GSM8K",
        result='CONFIRMED: GSM8K 96.21%. Real-text screen: best 10 rps (TTFT 0.72 s, TPOT 31.4 ms; v2 34.6); 12 rps 0.99 s / 56.3 ms (v2 61.0; predicted ~55, still fails). 8 rps: 1/427 client disconnect (BREAK-004, fixed after)',
        rates="8,10,12,14"),
    "sglang-s3": Config(
        "sglang", "fp8", "PATCH=sglang_qsa_sm90_inplace --mamba-ssm-dtype bfloat16", "sglang-s2",
        change="sglang-s2 + QSA decode reads the paged KV in place (FA3 page-size-1 page table) instead of gathering "
               "it into a scratch buffer first (serve/patches/sglang_qsa_sm90_inplace.py)",
        why="Profile (s2, bs192): _compact_kv 3.44 ms + FA varlen 1.73 ms = 5.17 ms/step vs vLLM's in-place 1.77 ms; "
            "ratio 2.9 ~ the 3x KV bytes (gather read + write, attention read). Prediction: attention 5.17 -> ~2 ms "
            "at bs192 (decode step 19.9 -> ~17 ms), ~1.4 ms saved at bs64; TPOT p95 at 10 rps 82 -> ~70 ms. Same math "
            "(softmax reduction order differs) -> full quality gate",
        result="CONFIRMED at kernel level: decode attention bs192 5.17 -> 1.71 ms (predicted ~2; vLLM in-place 1.77), bs64 2.10 -> 0.71 ms; _compact_kv gone. Quality PASSES: GSM8K 95.60% (s2 96.21%, within 1 SE ~0.55 pt), needle 20/20. Real-text screen: 10 rps TPOT p95 82.1 -> 60.4 ms but TTFT 1.19 s still fails -> knee stays 8 rps (TTFT 0.85 s, TPOT 36.6 ms; 1/427 client disconnect, BREAK-004). SGLang's limit is now prefill (EXPLAINER 5). Same-workload profile (s2 re-profiled on real text): decode step kernels bs192 24.16 -> 21.35 ms (-11.6%), bs64 15.35 -> 14.33 ms; prefill unchanged. Client send-lag p99 rose to 78-157 ms in this run (other runs ~3 ms): watch in finals",
        rates="6,8,10,12"),
    # ---------------------------------------------------------------- Phase 5: MTP speculative decoding
    "vllm-v5": Config(
        "vllm", "fp8",
        "--compilation-config '{\"max_cudagraph_capture_size\": 8192}' --mamba-ssm-cache-dtype bfloat16 "
        "--speculative-config '{\"method\": \"mtp\", \"num_speculative_tokens\": 2}'",
        "vllm-v4",
        change="vllm-v4 + MTP speculative decoding, 2 draft tokens (the checkpoint's 1-layer MTP head, applied twice)",
        why="Decode is memory-bound: v2 profile step = 13.3 ms at bs64, 21.6 ms at bs192 -> ~9.1 ms fixed + 0.065 "
            "ms/token. Verifying 2 drafts makes a bs64 step 192 tokens: ~21.6 ms + ~1 ms for 2 draft passes = ~23 ms. "
            "If each draft is accepted with p ~0.8 (README: MTP trained multi-step), a step yields 1 + p + p^2 = ~2.4 "
            "tokens -> ~9.5 ms/token vs 13.3 (-30%). At bs192 the step grows to ~47 ms -> ~19 ms/token vs 21.6: the "
            "gain vanishes near batch ~200, where decode stops being memory-bound. Prediction: TPOT p95 at 8-10 rps "
            "down ~25%; knee stays 10 rps unless 12 rps TPOT (56 ms, mostly prefill stalls) drops under 50 - "
            "unlikely, since mixed steps get heavier too. Greedy-equivalent acceptance should leave quality unchanged; "
            "full gate anyway (GSM8K + 32k needle). Log mean acceptance length from server.log",
        result='CONFIRMED, beyond prediction: GSM8K 96.13%, needle 20/20. Mean acceptance length 2.24-2.28 of 3 (predicted ~2.4; 64% of drafts accepted). Real-text screen: 8 rps TPOT p95 21.4 -> 14.8 ms; 10 rps 31.4 -> 21.0 ms (TTFT 0.84 s); 12 rps 56.3 -> 36.1 ms but TTFT 1.11 s fails; 14 rps PASSES (TTFT 0.89 s, TPOT 37.6 ms, 4050 tok/s). TTFT non-monotonic 12 vs 14 rps = 60 s screen noise from the 10% 16k prompts -> knee is 12-14 rps, settle in finals (extend to 16 rps) || FINAL: 12 rps fails (TTFT 1.87 s, TPOT 55.9 ms; seed 1 1.47 s / 49.3), 14 rps fails (seed 1 saturated, 10.0 s), 16 skipped. Screens were optimistic near the knee. FINAL 2 (6,8,10 rps): knee 10 rps (worse seed TTFT 0.90 s, TPOT 26.3 ms, 2947 out tok/s, $0.47/M out vs $0.79 default = -40%); 8 rps 0.76 s / 20.0 ms; 6 rps 0.50 s / 11.9 ms. RECHECK (fresh container, 2026-12-07, 10 rps seed 0): tokens identical, TTFT p95 0.886 -> 0.901 s, TPOT p95 26.3 -> 27.2 ms, still passes',
        rates="8,10,12,14"),
    "sglang-s4": Config(
        "sglang", "fp8",
        "PATCH=sglang_qsa_sm90_inplace --mamba-ssm-dtype bfloat16 --speculative-algorithm NEXTN "
        "--speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3",
        "sglang-s3",
        change="sglang-s3 + MTP (NEXTN) speculative decoding, 2 draft steps, top-1 chain (3 tokens verified)",
        why="Same arithmetic as vllm-v5: s3 decode step 12.5 ms at bs64; verify of 3 tokens/request ~ the bs192 "
            "step (~17 ms after s3) + 2 draft passes ~1 ms = ~18 ms for ~2.4 tokens -> ~7.5 ms/token vs 12.5 "
            "(-40%). SGLang's knee is TTFT (prefill), and spec decode does not shorten prefill; it may also lower "
            "max_running_requests (draft state slots) - check the startup log. Prediction: TPOT p95 at 8 rps 36.6 -> "
            "~25 ms; 10 rps TPOT 60 -> ~45 ms but TTFT still ~1.2 s -> knee stays 8 rps. Also exercises the s3 "
            "patch on verify rows (several queries per request): full quality gate",
        result="Quality PASSES: GSM8K 95.45% (gate >= 94.75), needle 20/20. Mean acceptance length 2.36 of 3. Screen: 6 rps passes (TTFT 0.58 s, TPOT 15.8 ms vs s3 ~25); 8 rps TPOT 26.3 ms (s3 36.6) but TTFT 2.30 s fails; 10 rps TTFT 14.5 s (saturated). Cause (log): 'Max running requests is reset to 48 for speculative decoding' + CUDA graphs only to bs 48 -> queueing. Knee 8 -> 6 rps: worse than s3 until the cap is raised (sglang-s6)",
        rates="6,8,10,12"),
    # ---------------------------------------------------------------- SGLang prefill (EXPLAINER 5)
    "sglang-s5": Config(
        "sglang", "fp8",
        "PATCH=sglang_s5 --mamba-ssm-dtype bfloat16",
        "sglang-s3",
        change="sglang-s3 + GDN prefill back on FlashInfer with the BF16 state pool (BREAK-005 fix, "
               "serve/patches/sglang_gdn_sm90_bf16_flashinfer.py = fork commit b18c5f9887; PATCH=sglang_s5 applies both "
               "s3 and this one)",
        why="BREAK-005: BF16 state silently moved SM90 GDN prefill to Triton. Traces: GDN prefill kernels 22.5 ms "
            "per 8k prompt on SGLang (Triton) vs 12.2 ms on vLLM (FlashInfer, same kernel this patch selects); 16k "
            "45.9 vs 22.9 ms. The FlashInfer path computes on FP32 state and casts back to the BF16 pool, so numerics "
            "~ Triton's (also FP32 accumulation over a BF16 pool); full gate anyway. Prediction: server log says "
            "'Defaulting SM90 GDN prefill backend to FlashInfer'; GDN prefill 8k 22.5 -> ~12 ms; that is ~4% of an 8k "
            "prefill (246 ms), so prefill slope 25.1 -> ~23.8 us/token and 10 rps TTFT p95 1.19 -> ~1.1 s: probably "
            "still fails, knee likely stays 8 rps. A real but small step; norm/act (17.7 vs 4.2 ms) and the GPU-idle "
            "gaps are the bigger prefill costs",
        result="CONFIRMED: log now says 'Defaulting SM90 GDN prefill backend to FlashInfer'. GDN recurrence kernels 8k 18.5 (Triton) -> 8.4 ms (FlashInfer CPDeltaRule); GDN+helpers 8k 28.2 -> 18.3 ms, 16k 55.7 -> 35.1 ms; prefill fit slope 25.1 -> 23.81 us/token (predicted ~23.8). Quality PASSES: GSM8K 95.68%, needle 20/20. Real-text screen: best 8 rps (TTFT 0.77 s, TPOT 30.8 ms; s3 0.85 s / 36.6 ms); 10 rps TTFT 0.96 s passes now (s3 1.19) but TPOT 50.6 ms misses 50 by 0.6 -> marginal, decide in finals. Caveat: s3's screen had client send-lag p99 78-157 ms (this run 2 ms), so part of the 10 rps TTFT gain is the cleaner client, not the fix; isolated 8k TTFT moved only 246 -> 240 ms || FINAL: 8 rps fails (TTFT 1.04 s, TPOT 85.6 ms; seed 0 0.78 s / 61.8), 10 rps 1.83 s / 84.3 ms, 12 rps saturated. Run preempted once (BREAK-006); repeated rates reproduced within 1-4 ms. FINAL 2 (6,7 rps): knee 7 rps (worse seed TTFT 0.87 s, TPOT 36.5 ms, 2077 out tok/s, $0.67/M out vs $0.79 default = -16%); 6 rps 0.63 s / 27.3 ms. RECHECK (fresh container, 2026-12-07, 7 rps seed 0): tokens identical, TTFT p95 0.868 -> 0.947 s, TPOT p95 33.9 -> 38.3 ms, still passes with less headroom",
        rates="8,10"),
    # ---------------------------------------------------------------- Phase 5 follow-up
    "sglang-s6": Config(
        "sglang", "fp8",
        "PATCH=sglang_qsa_sm90_inplace --mamba-ssm-dtype bfloat16 --speculative-algorithm NEXTN "
        "--speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 "
        "--max-running-requests 144",
        "sglang-s4",
        change="sglang-s4 + max_running_requests 48 -> 144 (SGLang's speculative default overridden)",
        why="s4 log: 'Max running requests is reset to 48 for speculative decoding'; verify/draft CUDA graphs captured "
            "only up to bs 48. Mamba pool with MTP intermediates = 737 slots / 5 per request = 147 possible. s4 at 8 "
            "rps: TPOT p95 26 ms but TTFT p95 2.3 s, at 10 rps 14.5 s = queueing behind the cap, not prefill (s3 at 8 "
            "rps without MTP: 0.85 s). Little's law: 8 rps x ~3.3 s/request = ~27 mean, but Poisson bursts and the 10% "
            "16k prompts push the peak past 48. Prediction: 8 rps TTFT 2.3 -> ~0.7 s, TPOT ~20-25 ms -> passes; 10 rps: "
            "MTP halves decode GPU time per output token, freeing time for prefill, so TTFT 1.19 s (s3) may drop under "
            "1 s -> knee 8 -> maybe 10 rps. Risk: pool may cap below 144 (log says); bigger verify batches cost more per "
            "step. Same numerics as s4: GSM8K re-gated, needle skipped",
        result="Cap fix CONFIRMED (max_running_requests 144, verify/draft graphs to bs 144, mamba pool 739 slots) and GSM8K 96.44%; but MTP does NOT help SGLang at its knee. Screen: 8 rps 0.91 s / 28.8 ms (passes; s4 2.30 s); 10 rps TTFT 1.40 s / TPOT 51.2 ms (fails; s5 without MTP 0.96 s / 50.6 ms); 12 rps saturated (13.6 s, 144 running). Accept length 2.39. At SGLang's knee TTFT is prefill-bound, and verify steps of up to 3x144 tokens are heavier for the prefill riding with them -> MTP trades TTFT for TPOT here. Prediction (10 rps may pass) refuted. s7 (= s6 + s5 patch) skipped: the patch moves 8k prefill ~2.5%, cannot close a 0.44 s TTFT gap",
        rates="8,10,12"),
}
