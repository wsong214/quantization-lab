"""Device and dtype helpers."""

from __future__ import annotations

import torch


def cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if cuda_available() else "cpu")
    return torch.device(requested)


def resolve_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if requested == "auto":
        if device.type == "cuda":
            return torch.float16
        return torch.float32
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if requested not in mapping:
        raise ValueError(f"Unknown dtype: {requested}")
    return mapping[requested]
