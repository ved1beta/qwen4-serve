"""Patch: SGLang GDN prefill keeps FlashInfer on SM90 with a BF16 SSM state pool, and logs why when it keeps Triton.

Why (BREAK-005, EXPLAINER §5): flashinfer_gdn_prefill_default() accepts FlashInfer on SM90 only for an FP32 state
pool, so --mamba-ssm-dtype bfloat16 silently moves GDN prefill to Triton (~2x slower). The SM90 FlashInfer extend
path already runs on FP32 state (gathers pool rows into FP32, casts back to the pool dtype), so BF16 is safe.

This is commit b18c5f9887 on ved1beta/sglang branch qwen4-gdn-sm90-bf16-flashinfer-prefill (base: upstream qwen4
b69214f), applied with `patch -p1` to the image's source checkout. Includes the unit-test change.
Applied at container start by modal_app.serve() when a config's flags start with PATCH=sglang_gdn_sm90_bf16_flashinfer.
"""

import hashlib
import os
import subprocess

ROOT = "/sgl-workspace/sglang"
TARGET = "python/sglang/srt/layers/attention/linear/gdn_backend.py"
EXPECTED_MD5 = "42dffe65b1b17d0920d7c53c18d80e85"

DIFF = r'''diff --git a/python/sglang/srt/layers/attention/linear/gdn_backend.py b/python/sglang/srt/layers/attention/linear/gdn_backend.py
index fd670daf40..bb2f343c4d 100644
--- a/python/sglang/srt/layers/attention/linear/gdn_backend.py
+++ b/python/sglang/srt/layers/attention/linear/gdn_backend.py
@@ -297,45 +297,73 @@ def flashinfer_gdn_prefill_default(model_runner: ModelRunner) -> Optional[str]:
     ):
         return None
 
-    # SM100 runs the CUDA>=13 CuTe-DSL chunk kernel on a bf16 state pool;
-    # SM90 runs the fused Hopper kernel on an fp32 state pool and tolerates
-    # larger chunks. Everything outside these validated domains keeps Triton.
+    # SM100 runs the CUDA>=13 CuTe-DSL chunk kernel on a bf16 state pool.
+    # SM90 runs the fused Hopper kernel on fp32 state and tolerates larger
+    # chunks; FlashInferGDNKernel.extend gathers the pool rows into fp32 for it
+    # and casts the final state and checkpoints back to the pool dtype, so a
+    # bf16 pool (--mamba-ssm-dtype bfloat16) is as valid as fp32 there.
+    # Everything outside these validated domains keeps Triton.
     cuda_version = torch.version.cuda
     if sm_major == 10:
         if cuda_version is None or int(cuda_version.split(".", 1)[0]) < 13:
-            return None
+            return _keep_triton_gdn_prefill(
+                sm_major, f"the SM100 kernel needs CUDA >= 13 (have {cuda_version})"
+            )
         max_chunk = 8192
-        expected_state_dtype = torch.bfloat16
+        state_dtypes = (torch.bfloat16,)
     else:
         max_chunk = 32768
-        expected_state_dtype = torch.float32
+        state_dtypes = (torch.float32, torch.bfloat16)
 
     chunk_size = get_schedule().chunked_prefill_size
     config = hybrid_gdn_config(model_runner.model_config)
-    if (
-        get_schedule().enable_dynamic_chunking
-        or chunk_size is None
-        or not 1 <= chunk_size <= max_chunk
-        or getattr(config, "linear_key_head_dim", None) != 128
-        or getattr(config, "linear_value_head_dim", None) != 128
-        or model_runner.token_to_kv_pool.layer_router.part_view(
-            STATE_PART
-        ).mamba_cache.temporal.dtype
-        != expected_state_dtype
-    ):
-        return None
+    head_dims = (
+        getattr(config, "linear_key_head_dim", None),
+        getattr(config, "linear_value_head_dim", None),
+    )
+    if get_schedule().enable_dynamic_chunking:
+        return _keep_triton_gdn_prefill(sm_major, "dynamic chunking is enabled")
+    if chunk_size is None or not 1 <= chunk_size <= max_chunk:
+        return _keep_triton_gdn_prefill(
+            sm_major, f"chunked_prefill_size {chunk_size} is outside [1, {max_chunk}]"
+        )
+    if head_dims != (128, 128):
+        return _keep_triton_gdn_prefill(
+            sm_major, f"linear key/value head dims {head_dims} are not (128, 128)"
+        )
+    state_dtype = model_runner.token_to_kv_pool.layer_router.part_view(
+        STATE_PART
+    ).mamba_cache.temporal.dtype
+    if state_dtype not in state_dtypes:
+        return _keep_triton_gdn_prefill(
+            sm_major,
+            f"the SSM state pool is {state_dtype}, validated: "
+            + ", ".join(str(d) for d in state_dtypes),
+        )
 
     from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
         is_flashinfer_gdn_prefill_available,
     )
 
     if not is_flashinfer_gdn_prefill_available():
-        return None
+        return _keep_triton_gdn_prefill(
+            sm_major, "the FlashInfer GDN prefill kernel is unavailable"
+        )
 
     rank0_log(f"Defaulting SM{sm_major}0 GDN prefill backend to FlashInfer.")
     return "flashinfer"
 
 
+def _keep_triton_gdn_prefill(sm_major: int, reason: str) -> None:
+    # The FlashInfer prefill kernel is ~2x faster than Triton where it applies,
+    # so say why it was passed over instead of switching silently.
+    rank0_log(
+        f"GDN prefill: keeping Triton on SM{sm_major}0 because {reason}. "
+        "Override with --linear-attn-prefill-backend flashinfer."
+    )
+    return None
+
+
 def _validate_gdn_linear_attn_backends(backends: LinearAttnBackends) -> None:
     if (
         get_exec().deterministic.enable_deterministic_inference
diff --git a/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py b/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py
index 75e1a139b2..f4153e517c 100644
--- a/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py
+++ b/python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py
@@ -2,7 +2,8 @@
 
 Both SM90 and SM100 use the same pool layout: [pool, HV, V, K] (K-last).
 
-SM90 (Hopper): full support — decode, prefill, MTP.  State dtype: fp32.
+SM90 (Hopper): full support — decode, prefill, MTP.  Kernel state dtype: fp32
+(prefill casts a bf16 state pool to fp32 and back at the boundary).
 SM100 (Blackwell): full support — decode, prefill, MTP.
 
 Requires flashinfer >= 0.6.14.
diff --git a/test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py b/test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py
index 14827ef797..98e88a5fb9 100644
--- a/test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py
+++ b/test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py
@@ -335,7 +335,11 @@ class TestFlashInferGDNPrefillBackendPolicy(CustomTestCase):
     def test_rejects_unsupported_capability(self):
         cases = (
             ("non_cuda", {}, {"cuda": False}),
-            ("hopper", {}, {"capability": (9, 0)}),
+            (
+                "hopper_fp16_state",
+                {"state_dtype": torch.float16},
+                {"capability": (9, 0)},
+            ),
             ("future_sm", {}, {"capability": (12, 0)}),
             ("cuda_12", {}, {"cuda_version": "12.9"}),
             ("fp32_state", {"state_dtype": torch.float32}, {}),
@@ -349,6 +353,41 @@ class TestFlashInferGDNPrefillBackendPolicy(CustomTestCase):
                     self.apply_policy(make_runner(self, **runner_args), **hardware)
                 )
 
+    def test_selects_flashinfer_on_sm90_for_fp32_and_bf16_state(self):
+        """SM90 FlashInfer prefill gathers the pool rows into fp32 and casts the
+        final state back, so --mamba-ssm-dtype bfloat16 keeps the fast kernel."""
+        for state_dtype in (torch.float32, torch.bfloat16):
+            with self.subTest(state_dtype=state_dtype):
+                runner = make_runner(self, state_dtype=state_dtype)
+                self.assertEqual(
+                    self.apply_policy(runner, capability=(9, 0), cuda_version="12.9"),
+                    "flashinfer",
+                )
+
+    def test_logs_why_it_keeps_triton(self):
+        """A rejected default must say so; it used to fall back silently."""
+        cases = (
+            ("state", {"state_dtype": torch.float16}, {}, "SSM state pool"),
+            ("cuda_12", {}, {"cuda_version": "12.9"}, "CUDA >= 13"),
+            ("chunk", {"chunked_prefill_size": 8193}, {}, "chunked_prefill_size"),
+            ("head_dim", {"key_dim": 64}, {}, "head dims"),
+            ("dynamic", {"enable_dynamic_chunking": True}, {}, "dynamic chunking"),
+            ("missing_api", {}, {"flashinfer_available": False}, "unavailable"),
+        )
+        for name, runner_args, hardware, reason in cases:
+            with (
+                self.subTest(name=name),
+                patch.object(gdn_backend, "rank0_log") as log,
+            ):
+                self.assertIsNone(
+                    self.apply_policy(make_runner(self, **runner_args), **hardware)
+                )
+                log.assert_called_once()
+                message = log.call_args.args[0]
+                self.assertIn("keeping Triton", message)
+                self.assertIn(reason, message)
+                self.assertIn("--linear-attn-prefill-backend flashinfer", message)
+
     def test_selects_flashinfer_for_a_page_major_pool(self):
         """The unified pool runs page-major. FlashInfer prefill gathers and
         scatters each request's state by pool index, whatever the pool's slot
'''


def main():
    md5 = hashlib.md5(open(os.path.join(ROOT, TARGET), "rb").read()).hexdigest()
    assert md5 == EXPECTED_MD5, f"unexpected {TARGET} md5 {md5}; re-check the patch against this engine version"
    subprocess.run(["patch", "-p1", "--forward", "--batch"], cwd=ROOT, input=DIFF, text=True, check=True)
    for f in (TARGET, "test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py"):
        compile(open(os.path.join(ROOT, f)).read(), f, "exec")
    print("patched (sglang_gdn_sm90_bf16_flashinfer)")


if __name__ == "__main__":
    main()
