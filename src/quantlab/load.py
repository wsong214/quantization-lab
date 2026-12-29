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
    # transformers 4.x used torch_dtype; 5.x prefers dtype.
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
    if "quantization_config" not in kwargs:
        model.to(device)
    model.eval()
    return model


def _try_awq(model_id: str, device: torch.device):
    try:
        from awq import AutoAWQForCausalLM  # type: ignore
    except ImportError as exc:
        raise RuntimeError("autoawq is not installed") from exc
    model = AutoAWQForCausalLM.from_quantized(
        model_id,
        fuse_layers=False,
        trust_remote_code=True,
        safetensors=True,
    )
    return model.to(device).eval()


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


def load_recipe(
    recipe: dict[str, Any],
    model_id: str = DEFAULT_MODEL,
    device_name: str = "auto",
    dtype_name: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load one experimental condition.

    recipe keys:
      method: fp16 | int8 | int4 | nf4 | awq | gptq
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
    }

    if method == "awq":
        if device.type != "cuda":
            raise RuntimeError("AWQ needs a CUDA GPU")
        model = _try_awq(recipe.get("awq_id", model_id), device)
        meta["backend"] = "awq"
        return model, meta

    if method == "gptq":
        if device.type != "cuda":
            raise RuntimeError("GPTQ needs a CUDA GPU")
        gptq_id = recipe.get("gptq_id")
        if not gptq_id:
            raise RuntimeError("GPTQ recipe needs recipe['gptq_id'] pointing at a pre-quantized checkpoint")
        model = _from_pretrained(gptq_id, dtype=torch.float16, device=device)
        meta["backend"] = "gptq"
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
        return model, meta

    model = _from_pretrained(model_id, dtype=dtype, device=device)

    if method in ("fp16", "fp32", "baseline"):
        meta["backend"] = "fp16" if dtype == torch.float16 else "fp32"
        meta["notes"] = "Unquantized baseline. On CPU this lab uses FP32 for stability."
        return model, meta

    if method not in ("int8", "int4"):
        raise ValueError(f"Unknown method: {method}")

    bits = 8 if method == "int8" else 4
    skip, rescue_summary = rescue_names(model, rescue, fraction=float(recipe.get("rescue_fraction", 0.10)))
    tally = apply_weight_only_quant(model, bits=bits, skip_names=skip)
    meta["backend"] = f"rtn-int{bits}"
    meta["notes"] = (
        "CPU/GPU fallback: group-wise RTN INT4 or per-channel RTN INT8. "
        "Not AWQ/GPTQ. Forward dequantizes weights."
    )
    meta.update({f"rescue_{k}": v for k, v in rescue_summary.items()})
    meta.update(tally)
    model.to(device)
    model.eval()
    return model, meta
