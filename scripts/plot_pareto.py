#!/usr/bin/env python3
"""Regenerate Pareto charts from results/results.csv.

Quality is task_acc (mean of the tiny reasoning and code probes).
The left panel plots weight storage against quality. The right panel plots
decode tokens/sec against quality. A point is on the Pareto front if no
other measured point is at least as good on both axes and strictly better
on one of them. Perplexity is printed in the legend because lower
perplexity is better, while task_acc goes the other way.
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


def plot(csv_path: Path, out_path: Path) -> Path:
    frame = pd.read_csv(csv_path)
    measured = frame[frame["status"] == "measured"].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    fig.suptitle("Selective layer rescue: memory / speed vs quality")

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
    quality = measured["task_acc"].astype(float).tolist()
    storage = measured["weight_storage_mb"].astype(float).tolist()
    speed = measured["tokens_per_sec"].astype(float).tolist()
    ppl = measured["perplexity"].astype(float).tolist()

    mem_front = _pareto_mask(storage, quality, minimize_x=True, maximize_y=True)
    spd_front = _pareto_mask(speed, quality, minimize_x=False, maximize_y=True)

    def _scatter(ax, xs, ys, front, xlabel):
        for i, (x, y, label, p, on_front) in enumerate(zip(xs, ys, labels, ppl, front), start=1):
            ax.scatter(
                [x],
                [y],
                c=["#1f4e79" if on_front else "#9aa7b2"],
                s=70,
                zorder=3,
            )
            ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        if any(front):
            fx = [x for x, flag in zip(xs, front) if flag]
            fy = [y for y, flag in zip(ys, front) if flag]
            order = sorted(range(len(fx)), key=lambda i: fx[i])
            ax.plot([fx[i] for i in order], [fy[i] for i in order], color="#1f4e79", lw=1, alpha=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("task accuracy (higher is better)")
        ax.grid(True, alpha=0.3)
        ax.margins(0.12)

    _scatter(axes[0], storage, quality, mem_front, "weight storage (MiB, lower is better)")
    _scatter(axes[1], speed, quality, spd_front, "decode tokens/sec (higher is better)")
    legend = [
        f"{i}. {label}  ppl {p:.1f}"
        for i, (label, p) in enumerate(zip(labels, ppl), start=1)
    ]
    fig.legend(legend, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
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
