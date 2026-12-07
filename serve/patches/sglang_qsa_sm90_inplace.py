"""Patch: QSA sparse decode on SM90 reads the paged KV pool in place (FA3 + page-size-1 page table) instead of first
gathering the selected K/V rows into a scratch buffer (`_compact_kv`) and running FA varlen over the copy.

Why (EXPLAINER §4): at decode batch 192 the gather costs 3.44 ms/step and the attention over the copy 1.73 ms; the
gather is a read + write of the selected KV and attention reads it again, ~3x the bytes of reading once in place.

Applied at container start by modal_app.serve() when a config's flags start with PATCH=sglang_qsa_sm90_inplace.
Edits the installed file in this container only. Anchors are asserted: if the engine source moves, this fails loudly
rather than silently running unpatched. Target: sglang qwen_sparse_attn_backend.py md5 cc19613f7978c2775466d2a11cc44518
(sglang 0.5.24.dev1+gcd1dc28 / PR #55182 head b69214f).
"""

import hashlib
import os

import sglang

F = os.path.join(os.path.dirname(sglang.__file__), "srt/layers/attention/qwen_sparse_attn_backend.py")
EXPECTED_MD5 = "cc19613f7978c2775466d2a11cc44518"

# Inserted right after valid_counts / cu_seqlens_k are computed in _forward_paged_attention, before the scratch
# gather. Rows here are one query each (decode: one per request; MTP verify: one per draft position).
NEW = '''
        # --- patch sglang_qsa_sm90_inplace (qwen4-serve) ---
        # Read the selected K/V where they sit in the paged pool: the selected tokens' pool slots become a
        # page-size-1 page table for FA3, valid entries first (expand_qsa_block_indices sorts them that way), and
        # valid_counts is each row's length. Skips the _compact_kv gather (read + write) entirely.
        if (
            kv_scales is None
            and not is_hip()
            and q.dtype == torch.bfloat16
            and k_buffer.dtype == q.dtype
            and k_buffer.shape[-1] <= 256
            and q.shape[0] == batch
        ):
            from sglang.kernels.ops.attention.flash_attention_v3 import (
                flash_attn_with_kvcache as _fa3_with_kvcache,
            )

            # Same slot lookup _compact_kv does: req_to_token[request row, selected position].
            req_rows = (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ).long()
            req_to_token = self.req_to_token_pool.req_to_token
            positions = topk_indices.clamp(min=0, max=req_to_token.shape[1] - 1).long()
            slots = req_to_token[req_rows[:, None], positions].to(torch.int32)
            out = _fa3_with_kvcache(
                q=q.unsqueeze(1),
                k_cache=k_buffer.unsqueeze(1),
                v_cache=v_buffer.unsqueeze(1),
                page_table=slots,
                cache_seqlens=valid_counts,
                max_seqlen_q=1,
                softmax_scale=layer.scaling,
                causal=False,
            )
            if isinstance(out, tuple):
                out = out[0]
            return out.reshape(q.shape[0], -1)
        # --- end patch ---
'''

ANCHOR = '''        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        packed_k, packed_v = self._get_fa2_scratch('''


def main():
    src = open(F).read()
    md5 = hashlib.md5(src.encode()).hexdigest()
    assert md5 == EXPECTED_MD5, f"unexpected source md5 {md5}; re-check the patch against this engine version"
    assert src.count(ANCHOR) == 1, f"anchor found {src.count(ANCHOR)} times"
    src = src.replace(ANCHOR, NEW.lstrip("\n") + ANCHOR)
    open(F, "w").write(src)
    compile(src, F, "exec")
    print(f"patched {F} (sglang_qsa_sm90_inplace)")


if __name__ == "__main__":
    main()
