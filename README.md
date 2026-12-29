# Quantization Lab: Selective Layer Rescue

This is a semester coursework experiment. After learning the usual model-compression methods, the question was narrower than "does 4-bit work?":

**When a small language model is quantized to 4-bit, which layers actually cause the quality drop, and does keeping about 10% of the model in the original precision buy back that quality?**

The lab uses one small public model, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), so the whole grid can run on a single consumer GPU or on CPU if no GPU is present.

## What is compared

Baselines:

- Unquantized weights (FP16 on GPU, FP32 on CPU)
- INT8 weight-only RTN on CPU; bitsandbytes INT8 when a CUDA GPU is available
- 4-bit: official packed AWQ, or GPTQ if AWQ cannot load; bitsandbytes NF4 is a separate GPU comparison row; otherwise group-wise RTN INT4 that runs on CPU

Sensitivity runs start from 4-bit and keep about 10% of parameters in the original dtype:

- first transformer layers
- last transformer layers
- attention projections
- MLP projections, earliest layers first, until the same parameter budget

Embeddings and `lm_head` stay in the original dtype.

The CPU 4-bit path is round-to-nearest quantization written for this lab. It is **not** AWQ or GPTQ. Packed INT4 saves storage, but the forward pass dequantizes weights before the matmul, so CPU tokens/sec can fall even when the file size shrinks. That limitation is part of the writeup, not a hidden detail.

## Colab

Open the notebook in Colab:

[https://colab.research.google.com/github/wsong214/quantization-lab/blob/main/colab_quantization_lab.ipynb](https://colab.research.google.com/github/wsong214/quantization-lab/blob/main/colab_quantization_lab.ipynb)

Then click **Runtime → Change runtime type**, set the hardware accelerator to **GPU**, save, and **Runtime → Run all**. A T4 run is expected to take about 45–90 minutes. The notebook clones this repo, installs `requirements.txt` plus GPU extras Colab can install, runs `scripts/run_lab.py --device cuda --preset gpu-small`, and redraws the Pareto chart.

The GPU preset scores perplexity on a WikiText-2 test slice and records the token count. Task accuracy uses a GSM8K + MBPP subset when those public sets download; otherwise it falls back to the tiny bundled set and is labeled a sanity check. The lab tries official packed AWQ, then GPTQ. If both fail, that row stays `not_measured`. NF4 is a separate comparison and is not labeled AWQ or GPTQ. RTN tokens/sec is reported separately from packed-kernel speed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU
# pip install torch                                               # GPU, use the CUDA wheel that matches the machine
pip install -r requirements.txt
```

Optional GPU extras are listed in `requirements-gpu.txt`. AWQ and GPTQ are left unpinned there because their wheels depend on the CUDA version.

## Run the experiment

```bash
python scripts/run_lab.py --device auto
python scripts/plot_pareto.py
```

Useful flags:

- `--preset cpu-small` or `--preset gpu-small`
- `--placeholder` writes a CSV whose rows are marked `not_measured`
- `--model Qwen/Qwen2.5-0.5B-Instruct`

The runner writes:

- `results/results.csv` — one row per condition
- `results/details.json` — per-item reasoning, code, and stress outputs
- `results/stress_notes.md` — awkward-prompt notes
- `results/run_meta.json` — device, preset, and any backend that failed
- `results/plots/pareto.png` — after the plot script

If a backend cannot run, that row stays `not_measured`. The tables in `WRITEUP.md` are filled only from measured rows.

## What the plots mean

`scripts/plot_pareto.py` reads the CSV and draws two panels.

1. **Weight storage vs perplexity.** Storage is the actual bytes of parameters and packed quant buffers after the recipe is applied. Perplexity is the main quality number. Lower is better on both axes.
2. **Decode tokens/sec vs perplexity.** Speed is greedy generation of a short continuation. Square markers are RTN unpack-before-matmul rows; their tokens/sec is not comparable to packed AWQ/GPTQ/NF4 kernels.

Dark points are on the Pareto front for the comparable rows. Task accuracy is printed in the CSV as a sanity check, or as a public-subset score when GSM8K and MBPP load.

Peak RSS and, on GPU, peak CUDA memory are in the CSV. They include the Python runtime, so they are larger than weight storage alone.

## Evaluation sets

- **Perplexity:** GPU preset uses WikiText-2 raw test, sliced to 8192 scored tokens, and records `ppl_tokens`. CPU preset can stay on the short bundled sample.
- **Reasoning:** GPU preset uses 50 GSM8K test items when the download works; otherwise `data/reasoning.jsonl`.
- **Code:** GPU preset uses 24 MBPP sanitized test items when the download works; otherwise `data/code_tasks.jsonl`.
- **Stress:** 8 awkward prompts in `data/stress_prompts.jsonl` (format traps, mixed language, conflicting instructions). Failures are noted in `results/stress_notes.md`. This is not adversarial research.

## Tests

```bash
pip install pytest
pytest -q
```

The tests check INT4 pack/unpack, a rough Linear replacement, rescue name selection, and that the plot script can redraw from a CSV without loading the model.

## Committed CPU run

This repository includes an older measured CPU run of `cpu-small` on `Qwen2.5-0.5B-Instruct`. That run used the short bundled corpus and the 16-item task set. A new Colab GPU run is needed for WikiText-2 perplexity, the larger public task subset, and packed AWQ/GPTQ rows. Numbers from a new run should be read from that session's `results/results.csv`, not invented in advance.

## Writeup

See [WRITEUP.md](WRITEUP.md) for the lab report: method, measurements, and what the rescue comparison showed.
