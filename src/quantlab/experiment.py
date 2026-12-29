"""Run the semester lab grid and write a results CSV."""

from __future__ import annotations

import csv
import gc
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .data import load_code, load_corpus, load_reasoning, load_stress
from .device import resolve_device
from .eval_ppl import perplexity
from .eval_tasks import run_code, run_reasoning
from .latency import measure_latency
from .load import DEFAULT_MODEL, load_recipe, load_tokenizer
from .memory import RssSampler, peak_device_mb, reset_peak_stats, storage_mb
from .stress import run_stress

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

CSV_FIELDS = [
    "status",
    "run_id",
    "model_id",
    "method",
    "backend",
    "rescue",
    "device",
    "dtype",
    "rescued_fraction",
    "weight_storage_mb",
    "peak_rss_mb",
    "peak_cuda_mb",
    "latency_s",
    "tokens_per_sec",
    "perplexity",
    "ppl_tokens",
    "reasoning_acc",
    "code_acc",
    "task_acc",
    "stress_fail_rate",
    "notes",
]


def default_recipes(device: torch.device) -> list[dict[str, Any]]:
    recipes = [
        {"run_id": "fp_baseline", "method": "fp16", "rescue": "none"},
        {"run_id": "int8", "method": "int8", "rescue": "none"},
        {"run_id": "int4", "method": "int4", "rescue": "none"},
        {"run_id": "int4_rescue_first", "method": "int4", "rescue": "first"},
        {"run_id": "int4_rescue_last", "method": "int4", "rescue": "last"},
        {"run_id": "int4_rescue_attention", "method": "int4", "rescue": "attention"},
        {"run_id": "int4_rescue_mlp", "method": "int4", "rescue": "mlp"},
    ]
    if device.type == "cuda":
        recipes.insert(1, {"run_id": "nf4", "method": "nf4", "rescue": "none"})
        recipes.insert(2, {"run_id": "bnb_int8", "method": "bnb_int8", "rescue": "none"})
    return recipes


def _quality(reasoning_acc: float, code_acc: float) -> float:
    return 0.5 * (reasoning_acc + code_acc)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def _placeholder_rows(model_id: str, reason: str) -> list[dict[str, Any]]:
    rows = []
    for recipe in default_recipes(torch.device("cpu")):
        rows.append(
            {
                "status": "not_measured",
                "run_id": recipe["run_id"],
                "model_id": model_id,
                "method": recipe["method"],
                "backend": "",
                "rescue": recipe["rescue"],
                "notes": reason,
            }
        )
    return rows


def run_one(
    recipe: dict[str, Any],
    tokenizer,
    model_id: str,
    device_name: str,
    preset: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    device = resolve_device(device_name)
    reset_peak_stats(device)
    rss = RssSampler()
    model, meta = load_recipe(recipe, model_id=model_id, device_name=device_name)
    rss.sample()
    model_device = next(model.parameters()).device
    weight_mb = storage_mb(model)

    ppl = perplexity(
        model,
        tokenizer,
        load_corpus(),
        model_device,
        max_tokens=int(preset["ppl_tokens"]),
        stride=int(preset["ppl_stride"]),
    )
    rss.sample()
    latency = measure_latency(
        model,
        tokenizer,
        model_device,
        max_new_tokens=int(preset["latency_tokens"]),
        warmup=int(preset["latency_warmup"]),
        repeats=int(preset["latency_repeats"]),
    )
    rss.sample()
    reasoning = run_reasoning(
        model,
        tokenizer,
        load_reasoning()[: int(preset["reasoning_n"])],
        model_device,
        max_new_tokens=int(preset["task_tokens"]),
    )
    rss.sample()
    code = run_code(
        model,
        tokenizer,
        load_code()[: int(preset["code_n"])],
        model_device,
        max_new_tokens=int(preset["code_tokens"]),
    )
    rss.sample()
    stress = run_stress(
        model,
        tokenizer,
        load_stress(),
        model_device,
        max_new_tokens=int(preset["stress_tokens"]),
    )
    rss.sample()
    peak_cuda = peak_device_mb(model_device)
    row = {
        "status": "measured",
        "run_id": recipe["run_id"],
        "model_id": model_id,
        "method": recipe["method"],
        "backend": meta.get("backend", ""),
        "rescue": recipe.get("rescue", "none"),
        "device": str(model_device),
        "dtype": meta.get("dtype", ""),
        "rescued_fraction": round(float(meta.get("rescue_rescued_fraction", 0.0)), 4),
        "weight_storage_mb": round(weight_mb, 2),
        "peak_rss_mb": round(rss.peak, 2),
        "peak_cuda_mb": "" if peak_cuda is None else round(peak_cuda, 2),
        "latency_s": round(latency["latency_s"], 4),
        "tokens_per_sec": round(latency["tokens_per_sec"], 3),
        "perplexity": round(ppl["perplexity"], 4),
        "ppl_tokens": int(ppl["ppl_tokens"]),
        "reasoning_acc": round(reasoning["reasoning_acc"], 4),
        "code_acc": round(code["code_acc"], 4),
        "task_acc": round(_quality(reasoning["reasoning_acc"], code["code_acc"]), 4),
        "stress_fail_rate": round(stress["stress_fail_rate"], 4),
        "notes": meta.get("notes", ""),
    }
    details = {
        "meta": meta,
        "reasoning": reasoning["reasoning_rows"],
        "code": code["code_rows"],
        "stress": stress["stress_rows"],
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, details


PRESETS = {
    "cpu-small": {
        "ppl_tokens": 768,
        "ppl_stride": 384,
        "latency_tokens": 24,
        "latency_warmup": 1,
        "latency_repeats": 2,
        "reasoning_n": 10,
        "code_n": 6,
        "task_tokens": 40,
        "code_tokens": 128,
        "stress_tokens": 48,
    },
    "gpu-small": {
        "ppl_tokens": 2048,
        "ppl_stride": 512,
        "latency_tokens": 64,
        "latency_warmup": 1,
        "latency_repeats": 3,
        "reasoning_n": 10,
        "code_n": 6,
        "task_tokens": 64,
        "code_tokens": 128,
        "stress_tokens": 80,
    },
}


def run_lab(
    model_id: str = DEFAULT_MODEL,
    device_name: str = "auto",
    preset_name: str | None = None,
    out_dir: Path | None = None,
) -> Path:
    device = resolve_device(device_name)
    if preset_name is None:
        preset_name = "gpu-small" if device.type == "cuda" else "cpu-small"
    preset = PRESETS[preset_name]
    out_dir = Path(out_dir) if out_dir else RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_id)
    recipes = default_recipes(device)
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    failures: list[str] = []

    for recipe in recipes:
        print(f"== {recipe['run_id']} ==", flush=True)
        try:
            row, detail = run_one(recipe, tokenizer, model_id, str(device), preset)
            rows.append(row)
            details[recipe["run_id"]] = detail
            print(
                f"  ppl={row['perplexity']} task_acc={row['task_acc']} "
                f"tok/s={row['tokens_per_sec']} storage_mb={row['weight_storage_mb']}",
                flush=True,
            )
        except Exception as exc:  # keep going so one backend cannot wipe the table
            failures.append(f"{recipe['run_id']}: {exc}")
            rows.append(
                {
                    "status": "not_measured",
                    "run_id": recipe["run_id"],
                    "model_id": model_id,
                    "method": recipe["method"],
                    "rescue": recipe.get("rescue", "none"),
                    "device": str(device),
                    "notes": f"not yet measured: {exc}",
                }
            )
            traceback.print_exc()

    csv_path = out_dir / "results.csv"
    _write_csv(csv_path, rows)
    meta = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "device": str(device),
        "preset": preset_name,
        "preset_values": preset,
        "failures": failures,
        "cuda": bool(torch.cuda.is_available()),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    _write_stress_notes(out_dir / "stress_notes.md", details)
    return csv_path


def write_unmeasured(reason: str, model_id: str = DEFAULT_MODEL, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir else RESULTS
    csv_path = out_dir / "results.csv"
    _write_csv(csv_path, _placeholder_rows(model_id, reason))
    return csv_path


def _write_stress_notes(path: Path, details: dict[str, Any]) -> None:
    lines = [
        "# Stress / awkward-prompt notes",
        "",
        "These prompts are intentionally awkward classroom checks: conflicting",
        "instructions, underspecified requests, mixed language, and format traps.",
        "They are not an adversarial robustness study.",
        "",
    ]
    if not details:
        lines.append("No measured stress outputs are in this folder yet.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    for run_id, detail in details.items():
        lines.append(f"## {run_id}")
        lines.append("")
        for row in detail.get("stress", []):
            flag = "FAIL" if row["failed"] else "ok"
            note = "; ".join(row["notes"]) if row["notes"] else "no automatic flag"
            lines.append(f"- `{row['id']}` [{flag}] {note}")
            preview = row["output"].replace("\n", " ")[:240]
            lines.append(f"  - output: {preview}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
