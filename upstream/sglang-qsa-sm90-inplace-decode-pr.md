<!-- DRAFT for review. Not filed. Target: sgl-project/sglang PR against the branch carrying qwen_sparse_attn_backend.py
     (PR #55182 head b69214f). Code: serve/patches/sglang_qsa_sm90_inplace.py (the inserted block). -->

# [Qwen4][QSA] SM90 sparse decode: read the paged KV in place (FA3 page table) instead of gathering it first

## Motivation
On Hopper (SM90), QSA sparse decode currently does this in `_forward_paged_attention`:
1. It gathers the top-k selected K/V rows from the paged pool into a scratch buffer
   (`qwen_sparse_kv_extraction_compact_triton`).
2. It runs FA varlen over that copy.

The gather reads the selected KV and writes it out again, and attention then reads it a third time. That is about 3×
the bytes of attending to the selected rows where they already sit.

## Change
When the cache is BF16 with no KV scales, the head dim is ≤ 256, the path is not HIP, and there is one query row per
top-k row, the change does the following:
- Look up the selected tokens' pool slots (`req_to_token[row_req, topk_pos]`, exactly as the compact kernel does).
- Pass those slots to FA3 `flash_attn_with_kvcache` as a page-size-1 `page_table`, with `cache_seqlens = valid_counts`.
- `expand_qsa_block_indices` already sorts valid entries first, so the first `valid_counts[i]` slots of row i are the
  valid ones.

Everything else, including FP8 KV and HIP, keeps the existing path. The diff is about 30 lines with no new kernel.

## Results (1× H200, Qwen4-35B-A3B-FP8, BF16 mamba state, ShareGPT text, torch profiler, kernel time per decode step)

| | before | after |
|---|---|---|
| attention, batch 64 | 1.89 ms | 0.71 ms |
| attention, batch 192 | 4.86 ms | 1.71 ms |
| whole step, batch 192 | 24.16 ms | 21.35 ms (−11.6%) |
| whole step, batch 64 | 15.35 ms | 14.33 ms (−6.6%) |

- For reference, vLLM's in-place sparse decode on the same GPU and checkpoint takes 1.77 ms at batch 192.
- Prefill is unchanged.

**Serving, Poisson load:** 90% of prompts ~1k tokens and 10% ~16k, 300 output tokens. At 10 req/s, p95 TPOT
went from 82 to 60 ms.

**Quality:**
- GSM8K (all 1,319 questions): 95.60% vs 96.21% before, about one standard error (0.55 pt). The only numerical
  difference is the softmax reduction order.
- 32k-token needle test: 20/20.
- With MTP (NEXTN, 3 rows per request in verify) on top: GSM8K 95.45–96.44%, needle 20/20.

## Testing
- [ ] Unit test: compare the in-place path with the compact path on random paged KV and top-k indices, including rows
  with `valid_counts < topk`, rows with `valid_counts == 0`, and the CUDA-graph metadata path.
- [ ] GSM8K and the needle test, as above (done locally).

## Open questions for maintainers
- Should this live behind the existing SM90 check in `_resolve_flash_attn_varlen_func`, or as its own branch as in
  this draft?
- An FP8 KV variant should work the same way with FA3's descale arguments, but I have not measured it.
