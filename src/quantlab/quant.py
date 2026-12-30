"""Weight-only integer quantization used as the CPU 4-bit / INT8 path.

This is round-to-nearest (RTN) quantization, not AWQ or GPTQ. Packed INT4
weights are stored densely; the forward pass dequantizes to the activation
dtype and runs a normal linear. That is enough to study quality and which
layers to rescue. It is not a production 4-bit kernel, so CPU latency can
be worse than FP32 even when storage shrinks.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


def _pad_last_dim(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int]:
    in_features = weight.shape[-1]
    remainder = in_features % group_size
    if remainder == 0:
        return weight, 0
    pad = group_size - remainder
    padded = F.pad(weight, (0, pad))
    return padded, pad


def quantize_weight_int4(
    weight: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Asymmetric group-wise INT4. Returns packed weights, scales, zeros, pad."""
    orig_dtype = weight.dtype
    w = weight.detach().to(torch.float32)
    padded, pad = _pad_last_dim(w, group_size)
    out_features, in_padded = padded.shape
    groups = in_padded // group_size
    grouped = padded.view(out_features, groups, group_size)
    w_min = grouped.amin(dim=-1, keepdim=True)
    w_max = grouped.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / 15.0
    zero = torch.round(-w_min / scale).clamp(0, 15)
    q = torch.round(grouped / scale + zero).clamp(0, 15).to(torch.uint8)
    flat = q.view(out_features, in_padded)
    if flat.shape[-1] % 2 == 1:
        flat = F.pad(flat, (0, 1))
    packed = flat[..., 0::2] | (flat[..., 1::2] << 4)
    scales = scale.squeeze(-1).to(orig_dtype)
    zeros = zero.squeeze(-1).to(orig_dtype)
    return packed.contiguous(), scales.contiguous(), zeros.contiguous(), pad


def dequantize_weight_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    in_features: int,
    group_size: int,
    pad: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    out_features = packed.shape[0]
    low = packed & 0x0F
    high = packed >> 4
    unpacked = torch.stack((low, high), dim=-1).reshape(out_features, -1)
    in_padded = in_features + pad
    unpacked = unpacked[:, :in_padded].to(torch.float32)
    groups = in_padded // group_size
    grouped = unpacked.view(out_features, groups, group_size)
    scale = scales.to(torch.float32).unsqueeze(-1)
    zero = zeros.to(torch.float32).unsqueeze(-1)
    weight = (grouped - zero) * scale
    weight = weight.reshape(out_features, in_padded)[:, :in_features]
    return weight.to(dtype)


def quantize_weight_int8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8."""
    w = weight.detach().to(torch.float32)
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.squeeze(-1).to(weight.dtype).contiguous()


def dequantize_weight_int8(
    qweight: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    weight = qweight.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    return weight.to(dtype)


class QuantLinear(nn.Module):
    """Drop-in Linear replacement with packed INT4 or INT8 weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        bias: torch.Tensor | None,
        group_size: int = 128,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.pad = 0
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int, group_size: int = 128) -> "QuantLinear":
        quant = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            bias=linear.bias,
            group_size=group_size,
        )
        weight = linear.weight.detach()
        if bits == 4:
            packed, scales, zeros, pad = quantize_weight_int4(weight, group_size)
            quant.pad = pad
            quant.register_buffer("qweight", packed)
            quant.register_buffer("scales", scales)
            quant.register_buffer("zeros", zeros)
        else:
            qweight, scales = quantize_weight_int8(weight)
            quant.register_buffer("qweight", qweight)
            quant.register_buffer("scales", scales)
        return quant

    def dequantized_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 4:
            return dequantize_weight_int4(
                self.qweight,
                self.scales,
                self.zeros,
                self.in_features,
                self.group_size,
                self.pad,
                dtype,
            )
        return dequantize_weight_int8(self.qweight, self.scales, dtype)

    def _apply(self, fn, recurse=True):
        # Drop the unpacked cache if the module moves device or dtype.
        self._cached_weight = None
        self._cached_dtype = None
        return super()._apply(fn, recurse=recurse)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Unpack once per dtype. The teaching kernel still stores INT4/INT8,
        # but dequantizing on every generated token made T4 decode too slow
        # for the GSM8K/MBPP grid.
        cached = getattr(self, "_cached_weight", None)
        if cached is None or getattr(self, "_cached_dtype", None) != inputs.dtype:
            cached = self.dequantized_weight(inputs.dtype)
            self._cached_weight = cached
            self._cached_dtype = inputs.dtype
        bias = None if self.bias is None else self.bias.to(dtype=inputs.dtype)
        return F.linear(inputs, cached, bias)


def iter_named_linears(module: nn.Module) -> Iterable[tuple[str, nn.Linear]]:
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear):
            yield name, child


def replace_module(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def apply_weight_only_quant(
    model: nn.Module,
    bits: int,
    skip_names: set[str] | None = None,
    group_size: int = 128,
    skip_lm_head: bool = True,
) -> dict[str, int]:
    """Replace selected Linear layers with QuantLinear. Returns a small tally."""
    skip_names = skip_names or set()
    replaced = 0
    skipped = 0
    for name, linear in list(iter_named_linears(model)):
        if skip_lm_head and (name == "lm_head" or name.endswith(".lm_head")):
            skipped += 1
            continue
        if name in skip_names:
            skipped += 1
            continue
        replace_module(model, name, QuantLinear.from_linear(linear, bits=bits, group_size=group_size))
        replaced += 1
    return {"replaced": replaced, "skipped": skipped}
