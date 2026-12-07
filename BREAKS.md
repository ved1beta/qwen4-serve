# Breaks

Every crash, wrong output, silent fallback or version mismatch, numbered. Fields: symptom, root cause, fix or
workaround, worth reporting upstream?

## Watch list (predicted before any run)
- **vLLM `--kv-cache-dtype nvfp4` on Hopper.** The recipe gives the same command for H100/H200/B200, but NVFP4 is
  a Blackwell (SM100) feature. On SM90 expect a refusal, an emulated path, or a silent fallback. Check
  `selection.txt` before trusting any number from it.
- **SGLang state-slot cap.** The GigaChat4 project (same hybrid linear-attention design) capped
  `max_running_requests` at 53 because radix-cache mode kept 5 DeltaNet state slots per request.
- **Reference tokenizer.** The tokenizer needs `trust_remote_code` and tiktoken. The Jinja template in
  `tokenizer-compat/` gives the same text but can produce different token IDs.
- **n-gram layer index.** The weights sit under `layers.1.ple`, but the config says `ple_layer_ids: [2]`.
  Probably 1-based vs 0-based numbering; confirm that outputs are sane.

## BREAK-001: SGLang container crash-loops before the server starts (2026-12-05)
- **Symptom:** `Runner failed with exception: cannot mount volume on non-empty path: "/root/.cache/huggingface"`,
  repeated about 13 times until Modal marked the function as crash-looping. The vLLM image was unaffected.
- **Root cause:** `lmsysorg/sglang:qwen4` ships a non-empty `/root/.cache/huggingface` (14 KB: an
  `.agent_harnesses.json` and Hub refs for `kernels-community/sgl-flash-attn3`). Modal won't mount a volume over a
  non-empty path.
- **Fix:** mount the weights volume at `/hf` with `HF_HOME=/hf`, for both engines.
- **Side finding:** that Hub kernel repo only has builds for torch 2.9–2.11. The image runs torch 2.14.1, so
  SGLang can't use the Hub FA3 kernel on this image even with network access. Check `selection.txt` for the
  attention backend it actually picks.
- **Upstream?** Minor. Baking a cache directory into a serving image breaks volume-mount workflows (Modal, and
  k8s with the same path). Worth a one-line issue on the image only if it bites again.

## BREAK-002: harness bug, load-test prompts reused across rates (2026-12-05)
- **Symptom:** vLLM's prefix-cache hit rate reached 11–35% on random-token prompts that should never repeat.
- **Root cause:** my bug, not the engine's. `make_prompts` was seeded with the seed alone, so every rate on the
  same server replayed the previous rate's prompts, and later rates were measured with a warm cache.
- **Fix:** seed with (seed, rate). The vllm-default load curve from 13:05 is invalid and must be re-run; its
  GSM8K and needle results are unaffected. The SGLang run in flight was stopped and relaunched with the fix.
- **Lesson:** check that the prefix-cache hit rate is ~0% on a workload designed to have none.

## BREAK-003: SGLang multimodal processor falls back to decode + re-tokenize (2026-12-05, open)
- **Symptom:** `Due to 'Qwen4VLProcessor' object has no attribute '_get_num_multimodal_tokens', falling back to
  decode+retokenize, which may change prompt length (token drift).`
- **Impact so far:** the 32k needle prompts have identical token counts on SGLang and vLLM. Load-test prompts are
  random-token text, and decoding then re-encoding them can merge tokens. Not yet measured: the rate-4 screens
  used different prompt sets (the vLLM run predates the BREAK-002 fix). The vLLM rerun with the same seeds will
  give an exact comparison.
- **Upstream?** Possibly: the image's Qwen4 processor lacks a method SGLang expects. Confirm first.

## Note: SGLang uses the Triton 3.6 MoE config on Triton 3.8 (2026-12-05)
- `Config file not found at .../triton_3_8_0/E=256,N=512,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json.
  Fallback to triton version 3.6.0 ... Performance might be sub-optimal!`
- Not a kernel fallback: it's the same Triton fused-MoE kernel with a config tuned on an older Triton. Run
  accepted. A tuned Triton 3.8 config for this shape is a small upstream PR candidate, if a profile shows it matters.

## BREAK-004: one connection reset during a load screen (2026-12-05, fixed 2026-12-06)
- **Symptom:** sglang-s1 at 6 rps: 316/317 ok, `ClientOSError(104, 'Connection reset by peer')`. No matching error in
  the SGLang server log.
- **Likely cause:** client side (aiohttp connection pool or server accept backlog under burst), not the engine. Not yet
  confirmed.
- **Recurred on vLLM** (vllm-v4, 8 rps: 1/427 `ServerDisconnectedError`, nothing in the server log). Two engines,
  same client symptom -> the client. aiohttp reuses idle keep-alive connections from its pool; Poisson arrivals leave
  connections idle for seconds, and a request sent on a connection the server (uvicorn, keep-alive timeout 5 s) is
  closing at that moment dies before the engine sees it.
- **Fix:** `TCPConnector(force_close=True)` in the load generator: a fresh localhost connection per request. Runs
  before 2026-12-06 11:00 may carry at most one such error per rate; the two affected rates (sglang-s1 6 rps,
  vllm-v4 8 rps) are re-measured in finals.

## BREAK-005: SGLang silently drops the FlashInfer GDN prefill kernel with a BF16 state (2026-12-05)
- **Symptom:** sglang-default logs `Linear attention kernel backend: decode=triton, prefill=flashinfer`; sglang-s2
  (`--mamba-ssm-dtype bfloat16`, nothing else changed) logs `prefill=triton`. No warning. Found in the kernel
  trace: `chunk_gated_delta_rule_*` (FLA Triton) instead of FlashInfer's `CPDeltaRule` kernel.
- **Root cause:** `flashinfer_gdn_prefill_default()` in `layers/attention/linear/gdn_backend.py` (commit b69214f)
  picks FlashInfer on SM90 only if the state pool is FP32 (SM100 needs BF16), and returns `None` without logging
  otherwise. It logs only when it does pick FlashInfer, so the fallback is invisible.
- **Cost:** GDN prefill kernels per 8k prompt: SGLang/Triton 23.6 ms vs vLLM/FlashInfer 12.3 ms (2 x 4 = 6% of the
  prefill). BF16 state is still a net win here (concurrency cap 125 -> 244, decode GDN 6.3 -> 3.5 ms at bs192).
- **Upstream?** Yes, small: log the reason when a validated-domain check rejects FlashInfer. Bigger question for
  the issue: is the SM90 kernel really FP32-only, or just not validated with BF16?
- **Answer and fix (2026-12-06):** not FP32-only. On SM90, `FlashInferGDNKernel.extend` always runs the kernel on
  FP32 state: it converts the gathered pool rows to FP32 and casts the final state and checkpoints back to the pool
  dtype. So the check was stricter than the code needs. Fix: fork branch
  `ved1beta/sglang:qwen4-gdn-sm90-bf16-flashinfer-prefill` (commit b18c5f9887; accepts BF16 on SM90, logs each
  rejection reason; unit tests 33 passed). Measured as config sglang-s5: recurrence kernels 18.5 -> 8.4 ms per 8k
  prompt, GSM8K 95.68%, needle 20/20. The PR draft is in upstream/; it has not been opened.

## BREAK-006: Modal preempted a final mid-run, and the budget guard did not see the lost time (2026-12-06, fixed 2026-12-07)
- **What happened:** the sglang-s5 final (300 s × 2 seeds × 3 rates) was preempted after 27 minutes, with rates 8
  and 10 done. Modal restarted the function with the same input, and it re-ran every rate from the start.
- **Cost:** the `Budget` guard measures time from container start, so each container got the full $4.40. The run
  logged $3.77, but the true cost was ~$6.4: the lost ~27 minutes is ~$2.6 more.
- **Upside:** the repeated rates came out nearly identical (8 rps p95 TPOT 60.5/61.8 ms and 81.7/85.6 ms; 10 rps
  84.4/84.3 and 77.5/77.0). A given seed's numbers reproduce across containers; the variance is in the workload
  sample, not the server.
- **Fix (2026-12-07):** `modal_app.Progress` keeps one file per Modal input id (a restarted attempt keeps the same
  id) at `progress/<input id>.json` on the runs volume.
  - **What it records:** the seconds spent, written every 30 s and committed, and every finished (rate, seed) row.
  - **On restart:** `Budget` starts from the earlier attempts' seconds. `loadtest.sweep(done=...)` re-runs only the
    pairs not yet measured, and `summary.json` records `attempts` and `earlier_attempts_s`.
  - **Tested locally** with a stubbed load generator: the skip order, the progress callbacks, and stop-on-saturation
    across a resume.
  - **Known gap:** a preempted attempt under-counts its spend by less than 30 s.

## Note: vLLM runs steps over 512 tokens without CUDA graphs (2026-12-05)
- `max_cudagraph_capture_size: 512` (default). Steps above it run eager: ~2,640 kernel launches, GPU busy 19% for a
  512-token prompt (561 tokens with template) and 41% for 2k. Not a bug; a default sized for decode. Tested as
  vllm-v2.
