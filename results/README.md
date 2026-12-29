# Results shown in this repo

The table and chart in this folder are from an **earlier CPU run**. They are not the final GPU result.

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Device: CPU
- Preset: `cpu-small`
- Perplexity corpus: short bundled sample, 479 scored tokens
- Task set: 10 reasoning + 6 code items
- 4-bit method: lab RTN INT4, not AWQ or GPTQ

A later Colab GPU run is the one that should be read for WikiText-2 perplexity, the larger public task subset, and packed AWQ/GPTQ rows. That run writes a new `results/results.csv` and `results/pareto.png` in the Colab session.

Full internals of the earlier CPU run, including per-item outputs, are in `experiments/earlier-cpu-run/`.
