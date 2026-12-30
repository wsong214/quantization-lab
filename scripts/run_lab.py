#!/usr/bin/env python3
"""Run the quantization lab and write results/results.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.experiment import PRESETS, run_lab, write_unmeasured  # noqa: E402
from quantlab.load import DEFAULT_MODEL  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None)
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Write a not-yet-measured CSV without loading a model",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip run_ids already marked measured for this model in the output CSV",
    )
    args = parser.parse_args()
    if args.placeholder:
        path = write_unmeasured(
            "not yet measured: run scripts/run_lab.py on a machine that can load the model",
            model_id=args.model,
            out_dir=Path(args.out),
        )
        print(path)
        return
    path = run_lab(
        model_id=args.model,
        device_name=args.device,
        preset_name=args.preset,
        out_dir=Path(args.out),
        resume=args.resume,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
