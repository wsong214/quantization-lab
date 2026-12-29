"""Load the base model and apply a quantization recipe."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .device import resolve_device, resolve_dtype
from .quant import apply_weight_only_quant
from .rescue import rescue_names

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
COLAB_DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SUPPORTED_MODELS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
)


def packed_checkpoint_ids(model_id: str) -> tuple[str, str]:
    """Official Qwen AWQ / GPTQ repos follow '<instruct-id>-AWQ' and '-GPTQ-Int4'."""
    return f"{model_id}-AWQ", f"{model_id}-GPTQ-Int4"


def load_tokenizer(model_id: str = DEFAULT_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _from_pretrained(model_id: str, dtype: torch.dtype, device: torch.device, **kwargs):
    load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        **kwargs,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
    if "quantization_config" not in kwargs and "device_map" not in kwargs:
        model.to(device)
    model.eval()
    return model


def _try_awq_checkpoint(model_id: str, device: torch.device):
    errors: list[str] = []
    try:
        return _from_pretrained(
            model_id,
            dtype=torch.float16,
            device=device,
            device_map="auto",
        )
    except Exception as exc:
        errors.append(f"transformers AWQ load failed: {exc}")
    try:
        from awq import AutoAWQForCausalLM  # type: ignore
    except ImportError as exc:
        errors.append(f"autoawq is not installed: {exc}")
        raise RuntimeError("; ".join(errors)) from exc
    try:
        model = AutoAWQForCausalLM.from_quantized(
            model_id,
            fuse_layers=False,
            trust_remote_code=True,
            safetensors=True,
        )
        return model.to(device).eval()
    except Exception as exc:
        errors.append(f"autoawq load failed: {exc}")
        raise RuntimeError("; ".join(errors)) from exc


def _gpu_bnb_config(bits: int):
    from transformers import BitsAndBytesConfig

    if bits == 4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError("bitsandbytes path supports 4 or 8 bits")


def kernel_kind_for(method: str, backend: str) -> str:
    if method in {"fp16", "fp32", "baseline"} or backend in {"fp16", "fp32"}:
        return "fp16"
    if backend.startswith("rtn-") or method in {"int4", "int8"}:
        return "rtn_dequant"
    if method in {"nf4", "bnb_int8", "awq", "gptq", "packed_4bit"} or backend.startswith(
        ("bitsandbytes", "awq", "gptq")
    ):
        return "packed"
    return "unknown"


def load_recipe(
    recipe: dict[str, Any],
    model_id: str = DEFAULT_MODEL,
    device_name: str = "auto",
    dtype_name: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load one experimental condition.

    recipe keys:
      method: fp16 | int8 | int4 | nf4 | awq | gptq | packed_4bit
      rescue: none | first | last | attention | mlp
    """
    device = resolve_device(device_name)
    dtype = resolve_dtype(device, dtype_name)
    method = recipe["method"]
    rescue = recipe.get("rescue", "none")
    meta: dict[str, Any] = {
        "method": method,
        "rescue": rescue,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "backend": method,
        "notes": "",
        "kernel_kind": "unknown",
    }

    if method == "packed_4bit":
        if device.type != "cuda":
            raise RuntimeError("Packed AWQ/GPTQ needs a CUDA GPU")
        awq_error = None
        default_awq, default_gptq = packed_checkpoint_ids(model_id)
        try:
            awq_id = recipe.get("awq_id", default_awq)
            model = _try_awq_checkpoint(awq_id, device)
            meta["backend"] = "awq"
            meta["kernel_kind"] = "packed"
            meta["notes"] = f"Official packed AWQ checkpoint {awq_id}"
            return model, meta
        except Exception as exc:
            awq_error = str(exc)
        try:
            gptq_id = recipe.get("gptq_id", default_gptq)
            model = _from_pretrained(
                gptq_id,
                dtype=torch.float16,
                device=device,
                device_map="auto",
            )
            meta["backend"] = "gptq"
            meta["kernel_kind"] = "packed"
            meta["notes"] = (
                f"AWQ unavailable ({awq_error}). "
                f"Loaded official packed GPTQ checkpoint {gptq_id}."
            )
            return model, meta
        except Exception as exc:
            raise RuntimeError(
                "Packed 4-bit AWQ and GPTQ both failed. "
                f"AWQ: {awq_error}. GPTQ: {exc}. "
                "NF4 is a separate comparison row and is not labeled AWQ/GPTQ."
            ) from exc

    if method == "awq":
        if device.type != "cuda":
            raise RuntimeError("AWQ needs a CUDA GPU")
        awq_id = recipe.get("awq_id", packed_checkpoint_ids(model_id)[0])
        model = _try_awq_checkpoint(awq_id, device)
        meta["backend"] = "awq"
        meta["kernel_kind"] = "packed"
        meta["notes"] = f"Official packed AWQ checkpoint {awq_id}"
        return model, meta

    if method == "gptq":
        if device.type != "cuda":
            raise RuntimeError("GPTQ needs a CUDA GPU")
        gptq_id = recipe.get("gptq_id", packed_checkpoint_ids(model_id)[1])
        model = _from_pretrained(
            gptq_id,
            dtype=torch.float16,
            device=device,
            device_map="auto",
        )
        meta["backend"] = "gptq"
        meta["kernel_kind"] = "packed"
        meta["notes"] = f"Official packed GPTQ checkpoint {gptq_id}"
        return model, meta

    if method == "nf4":
        if device.type != "cuda":
            raise RuntimeError("bitsandbytes NF4 needs a CUDA GPU")
        model = _from_pretrained(
            model_id,
            dtype=torch.float16,
            device=device,
            quantization_config=_gpu_bnb_config(4),
            device_map="auto",
        )
        meta["backend"] = "bitsandbytes-nf4"
        meta["kernel_kind"] = "packed"
        meta["notes"] = "bitsandbytes NF4 comparison row. This is not AWQ or GPTQ."
        return model, meta

    if method == "bnb_int8":
        if device.type != "cuda":
            raise RuntimeError("bitsandbytes INT8 needs a CUDA GPU")
        model = _from_pretrained(
            model_id,
            dtype=torch.float16,
            device=device,
            quantization_config=_gpu_bnb_config(8),
            device_map="auto",
        )
        meta["backend"] = "bitsandbytes-int8"
        meta["kernel_kind"] = "packed"
        meta["notes"] = "bitsandbytes INT8 packed kernel."
        return model, meta

    model = _from_pretrained(model_id, dtype=dtype, device=device)

    if method in ("fp16", "fp32", "baseline"):
        meta["backend"] = "fp16" if dtype == torch.float16 else "fp32"
        meta["kernel_kind"] = "fp16"
        meta["notes"] = "Unquantized baseline. On CPU this lab uses FP32 for stability."
        return model, meta

    if method not in ("int8", "int4"):
        raise ValueError(f"Unknown method: {method}")

    bits = 8 if method == "int8" else 4
    skip, rescue_summary = rescue_names(model, rescue, fraction=float(recipe.get("rescue_fraction", 0.10)))
    tally = apply_weight_only_quant(model, bits=bits, skip_names=skip)
    meta["backend"] = f"rtn-int{bits}"
    meta["kernel_kind"] = "rtn_dequant"
    meta["notes"] = (
        "RTN weight-only path. Forward dequantizes weights before the matmul, "
        "so tokens/sec is not comparable to packed AWQ/GPTQ/NF4 kernels."
    )
    meta.update({f"rescue_{k}": v for k, v in rescue_summary.items()})
    meta.update(tally)
    model.to(device)
    model.eval()
    return model, meta
