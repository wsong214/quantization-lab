"""Load evaluation text and task sets.

GPU / Colab runs prefer public sets:
- WikiText-2 raw test for perplexity
- GSM8K test for reasoning
- MBPP sanitized test for code

If a public set cannot be downloaded, the bundled lab files are used and
the caller is told that task accuracy is only a sanity check.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "lab" / "data"

GSM8K_ANSWER = re.compile(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")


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


def _try_load_dataset(*args, **kwargs):
    from datasets import load_dataset

    return load_dataset(*args, **kwargs)


def load_wikitext2_test() -> tuple[str, str]:
    """Return (text, source_name). Falls back to the short bundled corpus."""
    try:
        dataset = _try_load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(row for row in dataset["text"] if row and row.strip())
        if len(text) < 1000:
            raise RuntimeError("WikiText-2 test download was too short")
        return text, "wikitext-2-raw-v1/test"
    except Exception as exc:  # network / datasets missing
        print(f"WikiText-2 unavailable ({exc}); falling back to lab/data/eval_corpus.txt")
        return load_corpus(), "bundled/eval_corpus.txt"


def _gsm8k_gold(answer: str) -> str:
    match = GSM8K_ANSWER.search(answer)
    if not match:
        raise ValueError(f"Could not parse GSM8K answer: {answer!r}")
    return match.group(1).replace(",", "")


def load_gsm8k(limit: int) -> tuple[list[dict], str]:
    try:
        dataset = _try_load_dataset("openai/gsm8k", "main", split="test")
        items = []
        for i, row in enumerate(dataset):
            if i >= limit:
                break
            gold = _gsm8k_gold(row["answer"])
            items.append(
                {
                    "id": f"gsm8k-{i}",
                    "prompt": (
                        row["question"].strip()
                        + "\n\nSolve this step by step. After the reasoning, write a final line "
                        "exactly in the form: #### <number>"
                    ),
                    "answers": [gold],
                }
            )
        if len(items) < min(limit, 20):
            raise RuntimeError("GSM8K subset was too small")
        return items, "openai/gsm8k/test"
    except Exception as exc:
        print(f"GSM8K unavailable ({exc}); falling back to lab/data/reasoning.jsonl")
        return load_reasoning()[:limit], "bundled/reasoning.jsonl"


def load_mbpp(limit: int) -> tuple[list[dict], str]:
    try:
        dataset = _try_load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        items = []
        for i, row in enumerate(dataset):
            if i >= limit:
                break
            tests = "\n".join(row.get("test_imports") or [])
            if tests:
                tests += "\n"
            tests += "\n".join(row["test_list"])
            fn_match = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", tests)
            fn_name = fn_match.group(1) if fn_match else None
            hint = f" Name the function `{fn_name}`." if fn_name else ""
            items.append(
                {
                    "id": f"mbpp-{row.get('task_id', i)}",
                    "prompt": (
                        row["prompt"].strip()
                        + hint
                        + "\nWrite only the Python function. Do not add example calls."
                    ),
                    "tests": tests,
                    "fn_name": fn_name,
                }
            )
        if len(items) < min(limit, 10):
            raise RuntimeError("MBPP subset was too small")
        return items, "mbpp/sanitized/test"
    except Exception as exc:
        print(f"MBPP unavailable ({exc}); falling back to lab/data/code_tasks.jsonl")
        return load_code()[:limit], "bundled/code_tasks.jsonl"


def load_eval_bundle(preset: dict[str, Any], prefer_public: bool) -> dict[str, Any]:
    if prefer_public:
        corpus, ppl_source = load_wikitext2_test()
        reasoning, reasoning_source = load_gsm8k(int(preset["reasoning_n"]))
        code, code_source = load_mbpp(int(preset["code_n"]))
    else:
        corpus, ppl_source = load_corpus(), "bundled/eval_corpus.txt"
        reasoning, reasoning_source = load_reasoning()[: int(preset["reasoning_n"])], "bundled/reasoning.jsonl"
        code, code_source = load_code()[: int(preset["code_n"])], "bundled/code_tasks.jsonl"

    public_tasks = reasoning_source.startswith("openai/") and code_source.startswith("mbpp/")
    task_n = len(reasoning) + len(code)
    # A 16-item bundled set is a sanity check. A public subset of dozens of
    # items is still not a leaderboard score, but it is no longer a 16-item anecdote.
    task_claim = "public_subset" if public_tasks and task_n >= 40 else "sanity_check"
    return {
        "corpus": corpus,
        "ppl_source": ppl_source,
        "reasoning": reasoning,
        "reasoning_source": reasoning_source,
        "code": code,
        "code_source": code_source,
        "stress": load_stress(),
        "task_n": task_n,
        "task_claim": task_claim,
    }
