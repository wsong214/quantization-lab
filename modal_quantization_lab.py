"""Run the updated GPU quantization lab on one Modal T4.

After `modal setup`:

    modal run modal_quantization_lab.py

Optional:

    modal run modal_quantization_lab.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/root/quantization-lab"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ALLOWED_MODELS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
)

app = modal.App("quantization-lab")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install("bitsandbytes>=0.43")
    .run_commands(
        "pip install autoawq || echo 'autoawq install failed; packed AWQ may fall back to GPTQ'",
        "pip install gptqmodel || pip install optimum auto-gptq || echo 'GPTQ install failed; packed row may be not_measured'",
    )
    .add_local_dir(
        str(ROOT),
        remote_path=REMOTE_ROOT,
        ignore=[
            ".git",
            ".venv",
            "**/__pycache__",
            "**/.pytest_cache",
            "results/modal-t4",
        ],
    )
)


def _read_tree(directory: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    if not directory.exists():
        return files
    for path in directory.rglob("*"):
        if path.is_file():
            files[str(path.relative_to(directory))] = path.read_bytes()
    return files


@app.function(image=image, gpu="T4", timeout=4 * 60 * 60, memory=16384)
def run_gpu_lab(model_id: str = DEFAULT_MODEL) -> dict[str, bytes]:
    import torch

    if model_id not in ALLOWED_MODELS:
        raise ValueError(f"Unsupported model_id: {model_id}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    gpu_name = torch.cuda.get_device_name(0)
    print("GPU:", gpu_name)
    print("CUDA device count:", torch.cuda.device_count())
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This entrypoint is pinned to one GPU")
    if "T4" not in gpu_name:
        raise RuntimeError(f"Expected a T4, got {gpu_name}")

    os.chdir(REMOTE_ROOT)
    out_dir = Path(REMOTE_ROOT) / "results" / "modal-t4"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_cmd = [
        sys.executable,
        "scripts/run_lab.py",
        "--model",
        model_id,
        "--device",
        "cuda",
        "--preset",
        "gpu-small",
        "--out",
        str(out_dir),
    ]
    print("+", " ".join(run_cmd), flush=True)
    subprocess.check_call(run_cmd)

    plot_cmd = [
        sys.executable,
        "scripts/plot_pareto.py",
        "--csv",
        str(out_dir / "results.csv"),
        "--out",
        str(out_dir / "pareto.png"),
    ]
    print("+", " ".join(plot_cmd), flush=True)
    subprocess.check_call(plot_cmd)

    import pandas as pd

    table = pd.read_csv(out_dir / "results.csv")
    print(table.to_string(index=False))
    return _read_tree(out_dir)


@app.local_entrypoint()
def main(model: str = DEFAULT_MODEL) -> None:
    artifacts = run_gpu_lab.remote(model)
    local_dir = ROOT / "results" / "modal-t4"
    local_dir.mkdir(parents=True, exist_ok=True)
    for relative, payload in artifacts.items():
        dest = local_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        print("wrote", dest)
    csv_path = local_dir / "results.csv"
    if csv_path.exists():
        print(csv_path.read_text(encoding="utf-8"))
    print("Downloadable Modal results are in", local_dir)
