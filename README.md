# Quantization Lab: Selective Layer Rescue

This is a semester coursework experiment. After learning the usual model-compression methods, the question was narrower than "does 4-bit work?":

**When a small language model is quantized to 4-bit, which layers actually cause the quality drop, and does keeping about 10% of the model in the original precision buy back that quality?**

The lab uses one small public model, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), so the whole grid can run on a single consumer GPU or on CPU if no GPU is present.

## What is compared

Baselines:

- Unquantized weights (FP16 on GPU, FP32 on CPU)
- INT8 weight-only RTN on CPU; bitsandbytes INT8 when a CUDA GPU is available
- 4-bit: AWQ or GPTQ if those packages and a GPU are present; otherwise bitsandbytes NF4 on GPU; otherwise group-wise RTN INT4 that runs on CPU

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

Then click **Runtime → Change runtime type**, set the hardware accelerator to **GPU**, save, and **Runtime → Run all**. The notebook clones this repo, installs `requirements.txt` plus GPU extras Colab can install, runs `scripts/run_lab.py --device cuda --preset gpu-small`, and redraws the Pareto chart. If AWQ or GPTQ does not install, it prints the fallback and continues with bitsandbytes NF4 / INT8, which the lab already supports.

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

1. **Weight storage vs task accuracy.** Storage is the actual bytes of parameters and packed quant buffers after the recipe is applied. Task accuracy is the mean of a tiny reasoning set and a tiny code set. Lower storage and higher accuracy are better.
2. **Decode tokens/sec vs task accuracy.** Speed is greedy generation of a short continuation. Higher is better on both axes.

Dark points are on the Pareto front: no other measured run is at least as good on both axes and strictly better on one. Each label also shows perplexity on the bundled corpus. Perplexity is lower-is-better, so it is printed rather than used as the vertical axis.

Peak RSS and, on GPU, peak CUDA memory are in the CSV. They include the Python runtime, so they are larger than weight storage alone.

## Evaluation sets

- **Perplexity:** next-token loss on `data/eval_corpus.txt`, a short original sample. This is a lab check, not WikiText.
- **Reasoning:** 10 short questions in `data/reasoning.jsonl`.
- **Code:** 6 tiny Python functions in `data/code_tasks.jsonl`, graded by running asserts.
- **Stress:** 8 awkward prompts in `data/stress_prompts.jsonl` (format traps, mixed language, conflicting instructions). Failures are noted in `results/stress_notes.md`. This is not adversarial research.

## Tests

```bash
pip install pytest
pytest -q
```

The tests check INT4 pack/unpack, a rough Linear replacement, rescue name selection, and that the plot script can redraw from a CSV without loading the model.

## Committed CPU run

This repository includes a measured CPU run of `cpu-small` on `Qwen2.5-0.5B-Instruct`. The machine used for that run had no CUDA GPU, so the 4-bit and INT8 rows are the lab's RTN kernels, not AWQ, GPTQ, or bitsandbytes. Numbers and the reading of the chart are in [WRITEUP.md](WRITEUP.md). Re-run on a GPU if you want the packed 4-bit backends.

## Writeup

See [WRITEUP.md](WRITEUP.md) for the lab report: method, measurements, and what the rescue comparison showed.
