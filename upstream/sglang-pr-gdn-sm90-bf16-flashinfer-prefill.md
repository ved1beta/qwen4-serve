<!-- OPENED 2026-12-06 as https://github.com/sgl-project/sglang/pull/55778 (base qwen4).
     Head: ved1beta/sglang:qwen4-gdn-sm90-bf16-flashinfer-prefill (commit b18c5f9887). Replaces the issue draft
     sglang-gdn-flashinfer-prefill-silent-fallback.md. -->

# [Qwen4] Keep FlashInfer GDN prefill on SM90 with `--mamba-ssm-dtype bfloat16`; log why Triton is kept

## Motivation
On H200, `--mamba-ssm-dtype bfloat16` switches GDN prefill from FlashInfer to Triton, and nothing in the log says
so. With the FP32 default the server prints `Defaulting SM90 GDN prefill backend to FlashInfer.`; with BF16 that
line is just absent. We only noticed it in a kernel trace.

BF16 state is worth keeping on this model: it raises `max_running_requests` from 125 to 244 and halves the decode
recurrent-update time. But the Triton prefill kernels take about twice as long as FlashInfer's:

| GDN prefill kernels per prompt (H200) | FlashInfer | Triton (BF16 state today) |
|---|---|---|
| 8,192 tokens | 12.3 ms* | 23.6 ms |
| 16,384 tokens | 22.9 ms* | 45.9 ms |

\* Measured on vLLM with the same FlashInfer kernel. The SGLang numbers with this PR are in Results below.

## Why BF16 is safe here
`flashinfer_gdn_prefill_default()` accepts FlashInfer on SM90 only for an FP32 state pool. But the SM90 FlashInfer
extend path already runs its kernel on FP32 state whatever the pool holds:
- `FlashInferGDNKernel._prefill_state_dtype()` returns `float32` when `not self.use_state_pool`, which is always
  the case on SM90. `extend()` gathers the pool rows and converts them to FP32.
- The final state is written back with `scatter_pool_states`, which does `updates.to(states.dtype)`.
- Prefix-cache checkpoints are converted to the pool dtype by `_track_mamba_state_extend` (`.to(ssm_states.dtype)`)
  and by `gdn_track_ssm_state` (`val.to(ssm_pool.dtype.element_ty)`).

So with a BF16 pool, the kernel computes exactly as it does with an FP32 pool; only the read and the write-back
convert. That matches the Triton path, which also accumulates in FP32 over a BF16 pool.

MTP verify is unaffected. With no `--linear-attn-verify-backend` given, `resolve_linear_attn_backends` picks Triton
for verify unless decode uses FlashInfer, and the default only changes prefill.

## Changes
- `gdn_backend.py`, `flashinfer_gdn_prefill_default()`:
  - SM90 accepts `float32` or `bfloat16` state pools. SM100 is unchanged (`bfloat16` only).
  - Each rejection branch now logs its reason and the override flag, e.g. `GDN prefill: keeping Triton on SM90
    because the SSM state pool is torch.float16, validated: torch.float32, torch.bfloat16. Override with
    --linear-attn-prefill-backend flashinfer.` The "not applicable" exits (explicit backend, non-Triton base,
    deterministic mode, other SM) stay silent, as before.
- `gdn_flashinfer.py`: docstring now says the kernel's state dtype is FP32 and that prefill converts a BF16 pool.
- `test_gdn_prefill_backend_policy.py`:
  - The `hopper` rejection case now uses an FP16 pool.
  - New test: SM90 selects FlashInfer for FP32 and BF16 pools.
  - New test: every rejection reason is logged with the override flag.

## Tests
- `test_gdn_prefill_backend_policy.py` and `test_linear_attn_config.py`: 33 passed (81 subtests), run in
  `lmsysorg/sglang:qwen4` @ `sha256:a574b8c4…`.
- End to end on 1× H200, `Qwen/Qwen4-35B-A3B-FP8`, `--tp 1 --mamba-ssm-dtype bfloat16`, image above plus this
  patch, see Results.

## Results
Same image and flags (`--mamba-ssm-dtype bfloat16`). Before: `qwen4` @ b69214f. After: this PR.
Disclosure: the quality runs, before and after, also carry a separate local patch to QSA sparse decode attention
(it reads the paged KV in place on SM90, and I'll send it as its own PR). It touches decode only, so it doesn't
change these prefill numbers. The "before" kernel profile is plain b69214f.

Startup log after: `Defaulting SM90 GDN prefill backend to FlashInfer.` and
`Linear attention kernel backend: decode=triton, prefill=flashinfer, verify=triton`.

Single isolated prefill of real text (ShareGPT), torch profiler, GPU kernel time:

| | Before (Triton) | After (FlashInfer) |
|---|---|---|
| GDN recurrence kernels, 8k prompt | 18.5 ms | 8.4 ms |
| All GDN kernels (incl. conv1d, qkv split), 8k | 28.2 ms | 18.3 ms |
| All GDN kernels, 16k | 55.7 ms | 35.1 ms |
| All kernels in the prefill, 8k / 16k | 199.6 / 389.9 ms | 191.3 / 368.9 ms |
| TTFT slope, fitted over 512 to 16k tokens | 25.1 µs/token | 23.8 µs/token |

Quality, same harness as before the change:

| | GSM8K (1,319 questions, 0-shot, thinking off) | 32k needle (20 depths) |
|---|---|---|
| Before | 95.60% | 20/20 |
| After | 95.68% | 20/20 |
