# Video script: Serving Qwen4-35B-A3B on one GPU (about 60 seconds)

For the one-slide summary (16:9, white). Pan or zoom across the three columns as you go. About 160 words at a relaxed
pace.

| Time | On screen | Narration |
|---|---|---|
| 0–5 s | Title | "I served Qwen4, the new 35-billion-parameter mixture-of-experts model, on one H200, with vLLM and SGLang, and tried to make it as fast and cheap as possible." |
| 5–14 s | Column 1, the layer strip | "This model is different. Thirty of its forty layers keep a fixed state, about 63 megabytes per request, instead of a growing KV cache. And the attention layers read only 2,048 tokens." |
| 14–20 s | Column 1, the grey box | "Out of the box, both engines top out at six requests per second." |
| 20–30 s | Column 2, the before/after diagram | "On SGLang, attention copied the KV cache before reading it: three passes over the data. Reading it in place made attention almost three times faster." |
| 30–38 s | Column 2, the fix list | "BF16 state doubled SGLang's request cap. On vLLM, CUDA graphs cut about 100 milliseconds of launch overhead per prefill step, and the built-in draft head cut token time by a third." |
| 38–46 s | Column 3, bars and table | "Result: vLLM went from six to ten requests per second. That's 26,000 prompt tokens and about 3,000 output tokens every second, at 47 cents per million tokens." |
| 46–51 s | Column 3, the prefill line | "Prompts outweigh answers almost nine to one, so prefill takes about 60% of the GPU." |
| 51–60 s | Column 3, short-tests bars and re-check line | "Two lessons. Sixty-second tests were too optimistic; five-minute runs caught the bursts. And I re-ran everything on fresh machines: same token counts, latency within 13%, both still pass. Full write-up on my blog." |

## A 30-second cut
Keep 0–5, 14–20, 38–46 and 51–60, and replace the last beat with: "Five-minute runs, re-checked on fresh machines.
Full write-up on my blog."
