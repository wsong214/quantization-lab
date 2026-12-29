"""Memory accounting for weights and process peaks."""

from __future__ import annotations

import gc
import os
from typing import Any

import psutil
import torch
from torch import nn


def process_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def peak_rss_mb() -> float:
    """Peak resident set size in MiB (Linux VmHWM when available).

    VmHWM is the process lifetime peak, so it does not fall between
    experiment conditions. Prefer RssSampler for per-condition peaks.
    """
    status = "/proc/self/status"
    if os.path.exists(status):
        with open(status, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    return process_rss_mb()


class RssSampler:
    """Track the highest RSS seen while one condition is running."""

    def __init__(self) -> None:
        self.peak = process_rss_mb()

    def sample(self) -> float:
        self.peak = max(self.peak, process_rss_mb())
        return self.peak


def reset_peak_stats(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)


def peak_device_mb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def module_storage_bytes(module: nn.Module) -> int:
    total = 0
    seen: set[int] = set()
    for tensor in list(module.parameters()) + list(module.buffers()):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += tensor_nbytes(tensor)
    return total


def storage_mb(module: nn.Module) -> float:
    return module_storage_bytes(module) / (1024 * 1024)


def snapshot_memory(device: torch.device) -> dict[str, Any]:
    return {
        "rss_mb": round(process_rss_mb(), 2),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "peak_cuda_mb": None
        if peak_device_mb(device) is None
        else round(peak_device_mb(device), 2),
    }
