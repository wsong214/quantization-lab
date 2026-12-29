"""Tiny reasoning and code checks. These are lab probes, not leaderboard scores."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn


def chat_prompt(tokenizer, user_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": user_text}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return user_text


@torch.no_grad()
def generate_text(
    model: nn.Module,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 64,
) -> str:
    rendered = chat_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _last_number(text: str) -> str | None:
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return numbers[-1] if numbers else None


def reasoning_correct(prediction: str, answers: list[str]) -> bool:
    pred = _normalize(prediction).replace(",", "")
    last = _last_number(pred)
    for answer in answers:
        target = _normalize(str(answer)).replace(",", "")
        if not target:
            continue
        if re.fullmatch(r"-?\d+(\.\d+)?", target):
            if last == target:
                return True
            continue
        if target in pred:
            return True
    return False


def extract_python(text: str) -> str:
    fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        source = fence.group(1).strip()
    elif "```" in text:
        # Generation can hit the token cap before the closing fence.
        source = text.split("```", 1)[1]
        source = re.sub(r"^(?:python)?\s*", "", source, flags=re.IGNORECASE).strip()
    elif "def " in text:
        source = text[text.index("def ") :].strip()
    else:
        source = text.strip()
    return _trim_to_parseable(source)


def _trim_to_parseable(source: str) -> str:
    """Drop a truncated trailing line so a cut-off docstring is not an automatic fail."""
    candidate = source
    for _ in range(12):
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            if "\n" not in candidate:
                return source
            candidate = candidate.rsplit("\n", 1)[0].rstrip()
            if not candidate:
                return source
    return source


def _safe_exec_check(source: str, tests: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"
    program = source + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode == 0:
        return True, "ok"
    err = (proc.stderr or proc.stdout or "failed").strip().splitlines()
    return False, err[-1] if err else "failed"


def run_reasoning(model, tokenizer, items: list[dict], device, max_new_tokens: int = 48) -> dict:
    rows = []
    correct = 0
    for item in items:
        pred = generate_text(model, tokenizer, item["prompt"], device, max_new_tokens)
        ok = reasoning_correct(pred, item["answers"])
        correct += int(ok)
        rows.append({"id": item["id"], "ok": ok, "prediction": pred})
    n = max(len(items), 1)
    return {"reasoning_acc": correct / n, "reasoning_n": len(items), "reasoning_rows": rows}


def run_code(model, tokenizer, items: list[dict], device, max_new_tokens: int = 96) -> dict:
    rows = []
    correct = 0
    for item in items:
        pred = generate_text(model, tokenizer, item["prompt"], device, max_new_tokens)
        source = extract_python(pred)
        ok, detail = _safe_exec_check(source, item["tests"])
        correct += int(ok)
        rows.append(
            {
                "id": item["id"],
                "ok": ok,
                "detail": detail,
                "prediction": pred,
            }
        )
    n = max(len(items), 1)
    return {"code_acc": correct / n, "code_n": len(items), "code_rows": rows}
