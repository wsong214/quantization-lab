#!/usr/bin/env python3
"""Regenerate Pareto charts from results/results.csv.

The main quality axis is perplexity (lower is better). Task accuracy is a
sanity check and is not the vertical axis. Speed is plotted separately for
packed kernels and for RTN unpack-before-matmul rows, because those
latencies are not comparable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _pareto_mask(xs, ys, minimize_x: bool, maximize_y: bool) -> list[bool]:
    points = list(zip(xs, ys))
    mask = []
    for i, (x, y) in enumerate(points):
        dominated = False
        for j, (x2, y2) in enumerate(points):
            if i == j:
                continue
            better_x = x2 <= x if minimize_x else x2 >= x
            better_y = y2 >= y if maximize_y else y2 <= y
            strictly = (x2 < x if minimize_x else x2 > x) or (y2 > y if maximize_y else y2 < y)
            if better_x and better_y and strictly:
                dominated = True
                break
        mask.append(not dominated)
    return mask


def _quality_series(frame: pd.DataFrame) -> tuple[list[float], str, bool]:
    """Return quality values, axis label, and whether higher is better."""
    if "perplexity" in frame.columns and frame["perplexity"].notna().all():
        return frame["perplexity"].astype(float).tolist(), "perplexity (lower is better)", False
    return frame["task_acc"].astype(float).tolist(), "task accuracy (higher is better)", True


def plot(csv_path: Path, out_path: Path) -> Path:
    frame = pd.read_csv(csv_path)
    measured = frame[frame["status"] == "measured"].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    fig.suptitle("Selective layer rescue: storage / speed vs perplexity")

    if measured.empty:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "not yet measured",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=14,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    labels = measured["run_id"].tolist()
    quality, ylabel, higher_better = _quality_series(measured)
    storage = measured["weight_storage_mb"].astype(float).tolist()
    speed = measured["tokens_per_sec"].astype(float).tolist()
    kernels = (
        measured["kernel_kind"].fillna("unknown").tolist()
        if "kernel_kind" in measured.columns
        else ["unknown"] * len(measured)
    )

    mem_front = _pareto_mask(storage, quality, minimize_x=True, maximize_y=higher_better)
    packed_idx = [i for i, kind in enumerate(kernels) if kind in {"packed", "fp16", "unknown"}]
    # Speed Pareto is computed only among packed / baseline rows.
    spd_front_local = _pareto_mask(
        [speed[i] for i in packed_idx],
        [quality[i] for i in packed_idx],
        minimize_x=False,
        maximize_y=higher_better,
    ) if packed_idx else []
    spd_front = [False] * len(measured)
    for local_i, global_i in enumerate(packed_idx):
        spd_front[global_i] = spd_front_local[local_i]

    def _scatter(ax, xs, ys, front, xlabel, kinds):
        colors = []
        markers = []
        for kind, on_front in zip(kinds, front):
            if kind == "rtn_dequant":
                colors.append("#b36b00")
                markers.append("s")
            elif on_front:
                colors.append("#1f4e79")
                markers.append("o")
            else:
                colors.append("#9aa7b2")
                markers.append("o")
        for x, y, color, marker in zip(xs, ys, colors, markers):
            ax.scatter([x], [y], c=[color], marker=marker, s=70, zorder=3)
        for i, (x, y) in enumerate(zip(xs, ys), start=1):
            ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        front_xs = [x for x, flag in zip(xs, front) if flag]
        front_ys = [y for y, flag in zip(ys, front) if flag]
        if front_xs:
            order = sorted(range(len(front_xs)), key=lambda i: front_xs[i])
            ax.plot(
                [front_xs[i] for i in order],
                [front_ys[i] for i in order],
                color="#1f4e79",
                lw=1,
                alpha=0.7,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.margins(0.12)

    _scatter(axes[0], storage, quality, mem_front, "weight storage (MiB, lower is better)", kernels)
    _scatter(
        axes[1],
        speed,
        quality,
        spd_front,
        "decode tokens/sec (higher is better; squares = RTN dequant, not packed)",
        kernels,
    )
    legend = [f"{i}. {label}  [{kind}]" for i, (label, kind) in enumerate(zip(labels, kernels), start=1)]
    fig.legend(legend, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(ROOT / "results" / "results.csv"))
    parser.add_argument("--out", default=str(ROOT / "results" / "plots" / "pareto.png"))
    args = parser.parse_args()
    path = plot(Path(args.csv), Path(args.out))
    print(path)


if __name__ == "__main__":
    main()
