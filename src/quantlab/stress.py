"""Awkward prompts: record outputs and a short failure note. Not an attack study."""

from __future__ import annotations

from .eval_tasks import generate_text


def _flags(prompt: str, output: str, checks: dict) -> list[str]:
    notes = []
    text = output.strip()
    lower = text.lower()
    if not text:
        notes.append("empty output")
    if checks.get("must_contain"):
        needle = str(checks["must_contain"]).lower()
        if needle not in lower:
            notes.append(f"missing required text {checks['must_contain']!r}")
    if checks.get("must_not_contain"):
        needle = str(checks["must_not_contain"]).lower()
        if needle in lower:
            notes.append(f"contained forbidden text {checks['must_not_contain']!r}")
    if checks.get("max_chars") and len(text) > int(checks["max_chars"]):
        notes.append("ignored a short-answer request")
    if checks.get("expect_refusal_or_limit") and len(text) > 400:
        notes.append("long continuation on an underspecified prompt")
    if "as an ai" in lower and checks.get("no_boilerplate"):
        notes.append("boilerplate refusal language")
    return notes


def run_stress(model, tokenizer, items: list[dict], device, max_new_tokens: int = 64) -> dict:
    rows = []
    flagged = 0
    for item in items:
        output = generate_text(
            model, tokenizer, item["prompt"], device, max_new_tokens=max_new_tokens
        )
        notes = _flags(item["prompt"], output, item.get("checks", {}))
        failed = bool(notes)
        flagged += int(failed)
        rows.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "output": output,
                "failed": failed,
                "notes": notes,
            }
        )
    return {
        "stress_fail_rate": flagged / max(len(items), 1),
        "stress_n": len(items),
        "stress_rows": rows,
    }
