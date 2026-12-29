"""Choose which Linear layers stay in the original dtype."""

from __future__ import annotations

import re
from typing import Iterable

from torch import nn

from .quant import iter_named_linears

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
ATTN_MARKERS = (".self_attn.", ".attn.")
MLP_MARKERS = (".mlp.", ".feed_forward.")


def linear_param_count(linear: nn.Linear) -> int:
    total = linear.weight.numel()
    if linear.bias is not None:
        total += linear.bias.numel()
    return total


def model_param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def layer_index(name: str) -> int | None:
    match = LAYER_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def is_attention_linear(name: str) -> bool:
    return any(marker in name for marker in ATTN_MARKERS)


def is_mlp_linear(name: str) -> bool:
    return any(marker in name for marker in MLP_MARKERS)


def _linears(model: nn.Module) -> list[tuple[str, nn.Linear, int]]:
    rows = []
    for name, linear in iter_named_linears(model):
        if name == "lm_head" or name.endswith(".lm_head"):
            continue
        rows.append((name, linear, linear_param_count(linear)))
    return rows


def _take_until_budget(
    candidates: Iterable[tuple[str, nn.Linear, int]],
    budget: int,
) -> set[str]:
    kept: set[str] = set()
    used = 0
    for name, _linear, count in candidates:
        if used >= budget:
            break
        kept.add(name)
        used += count
    return kept


def rescue_names(
    model: nn.Module,
    strategy: str,
    fraction: float = 0.10,
) -> tuple[set[str], dict[str, float]]:
    """Return Linear names kept in the original dtype and a small summary.

    Strategies
    ----------
    none:
        Quantize every block Linear.
    first:
        Keep the earliest transformer blocks until about `fraction` of all
        model parameters are rescued.
    last:
        Same budget, but start from the last block.
    attention:
        Keep attention projections. On Qwen2.5-0.5B this is already close
        to 10% of parameters, so the budget is not applied a second time.
    mlp:
        Keep MLP projections, earliest layers first, until the parameter
        budget is reached.
    """
    total = model_param_count(model)
    budget = int(round(total * fraction))
    rows = _linears(model)
    names: set[str]
    if strategy in ("none", "", None):
        names = set()
    elif strategy == "attention":
        names = {name for name, _linear, _count in rows if is_attention_linear(name)}
    elif strategy == "first":
        ordered = sorted(
            rows,
            key=lambda row: (
                layer_index(row[0]) is None,
                layer_index(row[0]) if layer_index(row[0]) is not None else 10**9,
                row[0],
            ),
        )
        names = _take_until_budget(ordered, budget)
    elif strategy == "last":
        ordered = sorted(
            rows,
            key=lambda row: (
                layer_index(row[0]) is None,
                -(layer_index(row[0]) if layer_index(row[0]) is not None else -1),
                row[0],
            ),
        )
        names = _take_until_budget(ordered, budget)
    elif strategy == "mlp":
        mlp_rows = [row for row in rows if is_mlp_linear(row[0])]
        ordered = sorted(
            mlp_rows,
            key=lambda row: (
                layer_index(row[0]) is None,
                layer_index(row[0]) if layer_index(row[0]) is not None else 10**9,
                row[0],
            ),
        )
        names = _take_until_budget(ordered, budget)
    else:
        raise ValueError(f"Unknown rescue strategy: {strategy}")

    rescued = 0
    lookup = {name: count for name, _linear, count in rows}
    for name in names:
        rescued += lookup.get(name, 0)
    summary = {
        "rescued_params": float(rescued),
        "rescued_fraction": rescued / total if total else 0.0,
        "budget_params": float(budget),
        "total_params": float(total),
        "rescued_linears": float(len(names)),
    }
    return names, summary
