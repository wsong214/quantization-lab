# Lab writeup: which layers to rescue after 4-bit quantization

## Question

I learned the standard compression story: FP16 is the quality reference, INT8 is a mild cut, and 4-bit methods such as AWQ, GPTQ, or NF4 trade more quality for memory. The leftover question was about **where** the quality goes. If I quantize the whole stack, then keep about 10% of the parameters in the original precision, does it matter whether those parameters sit in the first layers, the last layers, the attention projections, or the MLP blocks?

## What this repo currently shows

The public table and chart are from an **earlier CPU run**. They are real measurements, but they are not the final GPU result.

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Device: CPU, FP32 baseline
- 4-bit method: lab RTN INT4, not AWQ or GPTQ
- Perplexity: short bundled corpus, 479 scored tokens
- Tasks: 10 reasoning items and 6 code items
- Archive: `experiments/earlier-cpu-run/`

A Colab GPU run is the intended public measurement for WikiText-2 perplexity, a larger GSM8K/MBPP subset, and packed AWQ or GPTQ. The notebook now defaults to `Qwen/Qwen2.5-1.5B-Instruct`, with 0.5B still selectable. Those GPU numbers are not filled in here, because this writeup only reports runs that were actually committed. A previous 0.5B GPU task score near zero is not used as a result.

## Earlier CPU measurements

All rows below come from `results/results.csv`. Status is `measured` for every condition in that earlier run.

| run | storage MiB | peak RSS MiB | tok/s | perplexity | reasoning | code | task acc | rescued frac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp_baseline | 1884.59 | 2430.64 | 9.513 | 66.7621 | 0.40 | 0.8333 | 0.6167 | 0.00 |
| int8 | 862.00 | 2808.98 | 1.383 | 66.2859 | 0.40 | 1.0000 | 0.7000 | 0.00 |
| int4 | 711.54 | 2897.06 | 3.132 | 82.9085 | 0.10 | 1.0000 | 0.5500 | 0.00 |
| int4_rescue_first | 886.74 | 2974.99 | 4.708 | 79.0385 | 0.10 | 1.0000 | 0.5500 | 0.1082 |
| int4_rescue_last | 886.74 | 2858.89 | 3.368 | 76.5923 | 0.20 | 1.0000 | 0.6000 | 0.1082 |
| int4_rescue_attention | 855.91 | 2760.21 | 5.362 | 82.3078 | 0.30 | 0.8333 | 0.5667 | 0.0892 |
| int4_rescue_mlp | 882.98 | 2771.16 | 3.965 | 77.9501 | 0.10 | 1.0000 | 0.5500 | 0.1059 |

![Earlier CPU Pareto chart](results/pareto.png)

On that short CPU check, INT8 stayed close to the baseline perplexity, full INT4 raised perplexity, and last-layer rescue recovered more of that perplexity than first-layer rescue. The 16-item task set is a sanity check only. RTN tokens/sec fell because the teaching kernel unpacks weights before the matmul.

## Limits

- One small model.
- The committed public numbers are from one CPU run with a short corpus and 16 task items.
- RTN is a weaker 4-bit method than a calibrated AWQ or GPTQ export.
- No GPU measurement is committed in this release. Run the Colab notebook for that grid.
- No claim is made about jailbreaks, safety attacks, or production serving.
