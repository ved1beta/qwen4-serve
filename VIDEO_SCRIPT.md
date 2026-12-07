# Video script: Serving Qwen4-35B-A3B on one GPU (about 55 seconds)

Vertical video, 1080×1920. Each beat names the infographic section to show or zoom into. About 145 words of
narration at a relaxed pace.

| Time | On screen | Narration |
|---|---|---|
| 0–5 s | Title | "I tried to serve Qwen4, the new 35B mixture-of-experts model, on a single H200, as fast and as cheap as I could." |
| 5–14 s | 01, the layer strip | "This model is different. Thirty of its forty layers don't keep a growing KV cache; they keep a fixed state, about 63 megabytes per request. And the attention layers only read 2,048 tokens." |
| 14–22 s | 02, the baselines | "Out of the box, vLLM and SGLang both top out at six requests per second. vLLM's running requests slow down, and SGLang caps itself at 125 requests and starts queueing." |
| 22–32 s | 03, SGLang column | "On SGLang: storing that state in BF16 doubled the cap. Reading the KV cache in place instead of copying it made attention three times faster. And I got its fast prefill kernel back." |
| 32–42 s | 03, vLLM column | "On vLLM: CUDA graphs for prefill steps killed about 100 milliseconds of launch overhead, and the model's built-in draft head cut token time by a third." |
| 42–50 s | 04, short tests | "One lesson: my sixty-second tests were too optimistic. Five-minute runs caught bursts of long prompts the short ones missed." |
| 50–57 s | The two result cards, then the footer | "Final result: vLLM went from six to ten requests per second, forty percent cheaper per token. Full write-up on my blog." |

## A 30-second cut
Keep the 0–5, 14–22, 32–42 and 50–57 beats. For the SGLang beat, use this one line: "On SGLang, BF16 state and
reading the cache in place got it to seven."
