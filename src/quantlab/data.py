"""Load the small bundled evaluation files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus() -> str:
    return read_text(DATA / "eval_corpus.txt")


def load_reasoning() -> list[dict]:
    return read_jsonl(DATA / "reasoning.jsonl")


def load_code() -> list[dict]:
    return read_jsonl(DATA / "code_tasks.jsonl")


def load_stress() -> list[dict]:
    return read_jsonl(DATA / "stress_prompts.jsonl")
