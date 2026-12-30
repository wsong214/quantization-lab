"""Run the updated GPU quantization lab on one Modal T4.

After `modal setup`:

    modal run modal_quantization_lab.py

Optional:

    modal run modal_quantization_lab.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import os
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
RESULTS_MOUNT = "/vol"
HF_MOUNT = "/root/.cache/huggingface"

app = modal.App("quantization-lab")
results_vol = modal.Volume.from_name(
    "quantization-lab-results", create_if_missing=True, version=2
)
hf_vol = modal.Volume.from_name(
    "quantization-lab-hf-cache", create_if_missing=True, version=2
)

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
    .env({"HF_HOME": HF_MOUNT, "HF_HUB_CACHE": f"{HF_MOUNT}/hub"})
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


def _download_volume(local_dir: Path) -> list[Path]:
    local_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        entries = results_vol.listdir("/", recursive=True)
    except Exception as exc:
        print("Could not list Modal results volume:", exc)
        return written
    for entry in entries:
        path = getattr(entry, "path", str(entry))
        type_name = str(getattr(entry, "type", "")).lower()
        if "dir" in type_name:
            continue
        relative = path.lstrip("/")
        if not relative or relative.endswith("/"):
            continue
        dest = local_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = b"".join(results_vol.read_file(path))
        dest.write_bytes(payload)
        written.append(dest)
        print("wrote", dest)
    return written


def _ensure_hf_token() -> None:
    """Make sure Hugging Face sees HF_TOKEN. Never print secret values."""
    if os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])
        print("HF_TOKEN is set")
        return
    for key in (
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HF_API_TOKEN",
        "HUGGING_FACE_TOKEN",
    ):
        value = os.environ.get(key)
        if value:
            os.environ["HF_TOKEN"] = value
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", value)
            print(f"Mapped {key} to HF_TOKEN")
            return
    print("No Hugging Face token found in the environment")


@app.function(
    image=image,
    gpu="T4",
    timeout=6 * 60 * 60,
    memory=16384,
    volumes={RESULTS_MOUNT: results_vol, HF_MOUNT: hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_gpu_lab(model_id: str = DEFAULT_MODEL) -> str:
    import torch

    _ensure_hf_token()
    sys.path.insert(0, str(Path(REMOTE_ROOT) / "src"))
    from quantlab.experiment import run_lab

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
    out_dir = Path(RESULTS_MOUNT)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _commit() -> None:
        results_vol.commit()
        hf_vol.commit()
        print("checkpoint committed to Modal volume", flush=True)

    csv_path = run_lab(
        model_id=model_id,
        device_name="cuda",
        preset_name="gpu-small",
        out_dir=out_dir,
        resume=True,
        on_checkpoint=_commit,
    )

    plot_script = Path(REMOTE_ROOT) / "scripts" / "plot_pareto.py"
    import subprocess

    plot_cmd = [
        sys.executable,
        str(plot_script),
        "--csv",
        str(csv_path),
        "--out",
        str(out_dir / "pareto.png"),
    ]
    print("+", " ".join(plot_cmd), flush=True)
    subprocess.check_call(plot_cmd)
    _commit()

    import pandas as pd

    table = pd.read_csv(csv_path)
    print(table.to_string(index=False))
    return str(csv_path)


@app.local_entrypoint()
def main(model: str = DEFAULT_MODEL) -> None:
    local_dir = ROOT / "results" / "modal-t4"
    try:
        run_gpu_lab.remote(model)
    except Exception as exc:
        print("Remote run did not finish:", exc)
        print("Downloading any checkpoints already committed to the Modal volume.")
    written = _download_volume(local_dir)
    csv_path = local_dir / "results.csv"
    plot_path = local_dir / "pareto.png"
    if csv_path.exists():
        print(csv_path.read_text(encoding="utf-8"))
        print("Downloadable Modal results are in", local_dir)
        if not plot_path.exists():
            print("pareto.png is not on the volume yet; rerun to finish remaining configs.")
    elif not written:
        raise SystemExit("No Modal results were available to download")
