# Quantization Lab: Selective Layer Rescue

This is a semester coursework experiment. After learning the usual compression methods, the question was narrower than "does 4-bit work?":

**When a small language model is quantized to 4-bit, which layers actually cause the quality drop, and does keeping about 10% of the model in the original precision buy back that quality?**

The Colab notebook defaults to [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), with the official AWQ checkpoint when it loads. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) stays selectable. Both fit a Colab T4 for this grid.

## Open in Colab

[https://colab.research.google.com/github/wsong214/quantization-lab/blob/main/colab_quantization_lab.ipynb](https://colab.research.google.com/github/wsong214/quantization-lab/blob/main/colab_quantization_lab.ipynb)

1. Open the link.
2. Click **Runtime → Change runtime type**.
3. Set the hardware accelerator to **GPU**.
4. Click **Runtime → Run all**.

A T4 run of the 1.5B default takes about 1.5–2.5 hours. The 0.5B option is closer to 45–90 minutes. The notebook clones this repo, installs the requirements, checks answer extraction, runs the GPU preset, and shows the table and chart. If 1.5B will not fit, it falls back to 0.5B.

## What a visitor should look at

| File | Why it is here |
| --- | --- |
| [WRITEUP.md](WRITEUP.md) | Short lab writeup |
| [colab_quantization_lab.ipynb](colab_quantization_lab.ipynb) | Runnable GPU notebook |
| [results/results.csv](results/results.csv) | Earlier CPU table, labeled as such |
| [results/pareto.png](results/pareto.png) | Chart from that earlier CPU run |
| [LICENSE](LICENSE) | MIT |

The files currently in `results/` are **not** the final GPU result. They come from an earlier CPU run on a short bundled corpus and a 16-item task set. A new Colab or Modal GPU run writes fresh numbers for that session. This repo does not invent those GPU numbers in advance.

## Run on Modal

After `modal setup`, and with a Modal secret named `huggingface-secret`:

```bash
modal run modal_quantization_lab.py
```

To cancel a running job:

```bash
modal app stop quantization-lab --yes
```

That command requests one T4, installs `requirements.txt` and the GPU extras, and runs the same `gpu-small` preset as the Colab notebook. The default model is `Qwen/Qwen2.5-1.5B-Instruct`. To use 0.5B:

```bash
modal run modal_quantization_lab.py --model Qwen/Qwen2.5-0.5B-Instruct
```

The remote job prints the results table. Downloaded files land in `results/modal-t4/`. After each finished config the job checkpoints to a Modal volume, so a timeout or interrupt can still leave a partial `results.csv`. Rerun the same command to resume unfinished rows. Pull latest `main` before rerunning.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU
# pip install torch                                               # GPU: use the CUDA wheel for the machine
pip install -r requirements.txt
python scripts/run_lab.py --device auto
python scripts/plot_pareto.py
```

Useful flags:

- `--preset cpu-small` or `--preset gpu-small`
- `--device cpu` or `--device cuda`

The runner writes `results/results.csv`. The plot script writes `results/pareto.png`.

GPU extras are listed in `lab/requirements-gpu.txt`. If AWQ and GPTQ both fail to load, the packed 4-bit row stays `not_measured`. NF4 is a separate comparison and is not labeled AWQ or GPTQ.

## How to read the chart

The current plot script draws:

1. Weight storage vs perplexity. Lower is better on both axes.
2. Decode tokens/sec vs perplexity. Square markers are RTN unpack-before-matmul rows. Those speeds are not comparable to packed AWQ/GPTQ/NF4 kernels.

Task accuracy is a sanity check, or a public-subset score when GSM8K and MBPP load. Perplexity is the main quality number on a GPU run.

## Repo layout

```
README.md, WRITEUP.md, LICENSE, colab_quantization_lab.ipynb, modal_quantization_lab.py
results/          public table and chart
src/              lab package
scripts/          run and plot entrypoints
lab/              data, tests, GPU extras
experiments/      archived measured runs
```

Internals are in `src/`, `scripts/`, `lab/`, and `experiments/`. They are not required to read the writeup or open the notebook.

## Tests

```bash
pip install pytest
pytest -q lab/tests
```
