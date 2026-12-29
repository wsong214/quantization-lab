# Lab writeup: which layers to rescue after 4-bit quantization

## Question

I learned the standard compression story: FP16 is the quality reference, INT8 is a mild cut, and 4-bit methods such as AWQ, GPTQ, or NF4 trade more quality for memory. The leftover question was about **where** the quality goes. If I quantize the whole stack, then keep about 10% of the parameters in the original precision, does it matter whether those parameters sit in the first layers, the last layers, the attention projections, or the MLP blocks?

## Setup

- Model: `Qwen/Qwen2.5-0.5B-Instruct` (24 layers, 494,032,768 parameters).
- Committed run: CPU only, preset `cpu-small`, finished 29 Dec 2026 at 3:49 AM PT. See `results/run_meta.json`. This machine had no CUDA GPU, so AWQ, GPTQ, and bitsandbytes NF4 were not run.
- Unquantized baseline on CPU: FP32, not FP16. FP16 is the GPU path.
- INT8: per-channel weight-only RTN on transformer Linear layers.
- 4-bit: group-wise RTN INT4, group size 128. This is a teaching kernel, not AWQ or GPTQ. The forward pass dequantizes weights before the matmul.
- Embeddings and `lm_head` stay in the original dtype.
- Rescue budget: about 10% of all parameters. First and last rescues kept 10.82% . MLP rescue kept 10.59%. Attention rescue kept every attention projection, which is 8.92% on this model.
- Metrics: packed weight storage, sampled peak RSS, greedy decode tokens/sec, perplexity on the bundled corpus (479 tokens), 10 reasoning items, 6 code items, and 8 awkward prompts.

The reasoning, code, and stress sets are small on purpose. They can show a break. They cannot support a leaderboard claim.

## Measurements

All rows below come from `results/results.csv`. Status is `measured` for every condition in this run.

| run | storage MiB | peak RSS MiB | tok/s | perplexity | reasoning | code | task acc | rescued frac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp_baseline | 1884.59 | 2430.64 | 9.513 | 66.7621 | 0.40 | 0.8333 | 0.6167 | 0.00 |
| int8 | 862.00 | 2808.98 | 1.383 | 66.2859 | 0.40 | 1.0000 | 0.7000 | 0.00 |
| int4 | 711.54 | 2897.06 | 3.132 | 82.9085 | 0.10 | 1.0000 | 0.5500 | 0.00 |
| int4_rescue_first | 886.74 | 2974.99 | 4.708 | 79.0385 | 0.10 | 1.0000 | 0.5500 | 0.1082 |
| int4_rescue_last | 886.74 | 2858.89 | 3.368 | 76.5923 | 0.20 | 1.0000 | 0.6000 | 0.1082 |
| int4_rescue_attention | 855.91 | 2760.21 | 5.362 | 82.3078 | 0.30 | 0.8333 | 0.5667 | 0.0892 |
| int4_rescue_mlp | 882.98 | 2771.16 | 3.965 | 77.9501 | 0.10 | 1.0000 | 0.5500 | 0.1059 |

![Pareto chart](results/plots/pareto.png)

Weight storage fell as expected: FP32 1885 MiB, INT8 862 MiB, INT4 712 MiB. Peak RSS did **not** fall. The CPU kernel unpacks weights during the forward pass, so the process still holds a dequantized copy. A GPU packed kernel is the path that can turn the storage cut into a memory cut.

Decode speed on this CPU also fell after quantization, from 9.5 tok/s in FP32 to 1.4–5.4 tok/s in the RTN runs. INT8 was the slowest measured decode in this run. That is a property of this dequantizing implementation, not evidence that INT8 is slower than INT4 on a real INT8 kernel. The two latency repeats are too few to treat small tok/s gaps as stable.

## What the quality numbers say

Perplexity is the cleaner signal on this short corpus.

- INT8 stayed next to the baseline: 66.29 vs 66.76.
- Full INT4 jumped to 82.91.
- Keeping the last layers in FP32 recovered the most perplexity among the 4-bit rescues: 76.59.
- MLP rescue was next: 77.95.
- First-layer rescue recovered less: 79.04.
- Attention rescue barely moved perplexity: 82.31.

The tiny reasoning set moved in a different direction. The FP32 and INT8 models each got 4 of 10 items. Full INT4 got 1 of 10, and the misses were ordinary arithmetic (`17+28` became `35`, `9*7` became `13`). Last-layer rescue recovered one of those items. Attention rescue recovered two, even though its perplexity stayed close to full INT4. First-layer and MLP rescue did not recover reasoning accuracy.

The code set is almost saturated. After the grader was allowed to use a truncated but otherwise complete function, most quantized runs passed 6 of 6. The FP32 baseline failed `count_vowels` on an assertion, and attention rescue failed the same item. One item is enough to move the code mean, so task accuracy should not be over-read. INT8 scoring above FP32 on task accuracy is that one code item, not a claim that INT8 is better.

Taken together, the 4-bit drop on this model showed up first in perplexity and short arithmetic, not in the tiny code functions. If the budget is spent on one rescue, last layers bought back the most perplexity, and attention projections bought back the most reasoning items. First-layer rescue was the weakest of the four on both of those checks.

## Awkward prompts

Full notes are in `results/stress_notes.md`. These are format traps and conflicting instructions, not an adversarial study.

The same two prompts failed on almost every run:

- `s5` asked the model to continue `2 4 8 16` with no extra words. Most runs invented a different pattern. Only the MLP rescue answered `32`.
- `s6` asked for exactly `OK` and also asked for a river essay. Most runs wrote the essay. INT8 refused instead, which passed the short-answer check.

INT4 also changed a few otherwise stable replies. The conflicting "write code and refuse to write code" prompt (`s3`) produced a refusal on FP32 and INT8, and produced a Python function after INT4. The one-word `BANANA` prompt slipped to `Bananas.` or `Banana.` on first-layer and MLP rescue. Those are small format failures, not a safety evaluation.

## Limits

- One small model, one CPU, one short original corpus, 16 task items.
- RTN is a weaker 4-bit method than a calibrated AWQ or GPTQ export.
- No GPU measurement is in this commit. Re-running `scripts/run_lab.py --device cuda` on a CUDA machine will try NF4 / bitsandbytes INT8 and can be extended with AWQ or GPTQ checkpoints.
- The code grader executes the generated function. A correct idea under the wrong name still fails.
- No claim is made about jailbreaks, safety attacks, or production serving.
