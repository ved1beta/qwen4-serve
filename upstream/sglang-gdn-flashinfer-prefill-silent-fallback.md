<!-- DRAFT for review. Not filed. Target: sgl-project/sglang issues. -->

# [Qwen4] `--mamba-ssm-dtype bfloat16` silently switches GDN prefill on SM90 from FlashInfer to Triton (no log line)

## Summary
On H200 (SM90), adding `--mamba-ssm-dtype bfloat16` changes the GDN prefill kernel from FlashInfer to Triton, and
nothing says so in the log. With the FP32 default the server prints `Defaulting SM90 GDN prefill backend to
FlashInfer.`; with BF16 that line is just absent. The kernel trace was the only way we noticed.

## Environment
- Image `lmsysorg/sglang:qwen4` @ `sha256:a574b8c4d271…` (sglang 0.5.24.dev1+gcd1dc28, torch 2.14.1+cu130)
- 1× H200 141 GB (driver 620.70.06)
- Model `Qwen/Qwen4-35B-A3B-FP8`, TP 1, otherwise default flags

## Repro
```
python3 -m sglang.launch_server --model-path Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code --tp 1
#   -> Linear attention kernel backend: decode=triton, prefill=flashinfer, verify=triton
python3 -m sglang.launch_server --model-path Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code --tp 1 --mamba-ssm-dtype bfloat16
#   -> Linear attention kernel backend: decode=triton, prefill=triton, verify=triton   (no reason given)
```

## Cause
`flashinfer_gdn_prefill_default()` in `python/sglang/srt/layers/attention/linear/gdn_backend.py` accepts FlashInfer
on SM90 only for an FP32 state pool (`expected_state_dtype = torch.float32`; SM100 expects BF16). Every rejection
branch returns `None` silently; only the success branch logs.

## Impact (measured, single request, torch profiler, GPU kernels only)
| GDN prefill kernels per prompt | FlashInfer (FP32 state) | Triton (BF16 state) |
|---|---|---|
| 8,192 tokens | 12.3 ms* | 23.6 ms |
| 16,384 tokens | 22.9 ms* | 45.9 ms |

\* FlashInfer numbers are from vLLM on the same GPU and checkpoint (same FlashInfer kernel); I can re-measure on
SGLang with FP32 state if useful.

BF16 state is still worth it for this model (it doubles `max_running_requests`, 125 → 244, and halves the decode
recurrent-update time), so users will want both: BF16 state and the faster prefill kernel.

## Asks
1. Log the reason when the default rejects FlashInfer (one `rank0_log` per branch), e.g. `GDN prefill: keeping
   Triton because the SM90 FlashInfer kernel is validated only with an fp32 state pool (got bfloat16)`.
2. Is the SM90 kernel FP32-only, or only unvalidated with BF16? vLLM runs FlashInfer's SM90 GDN prefill with a BF16
   state (`--mamba-ssm-cache-dtype bfloat16`) and passes our quality gate (GSM8K 96.29%, 32k needle 20/20). If it's
   only validation, I'm happy to run a numerics comparison.
