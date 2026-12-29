"""Greedy decode timing."""

from __future__ import annotations

import time

import torch
from torch import nn

from .eval_tasks import chat_prompt


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    prompt: str = "Write one sentence about why careful measurement matters.",
    max_new_tokens: int = 32,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, float]:
    rendered = chat_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    def _once() -> tuple[float, int]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        new_tokens = int(output.shape[-1] - inputs["input_ids"].shape[-1])
        return elapsed, new_tokens

    for _ in range(warmup):
        _once()
    times = []
    tokens = []
    for _ in range(repeats):
        elapsed, new_tokens = _once()
        times.append(elapsed)
        tokens.append(new_tokens)
    mean_time = sum(times) / len(times)
    mean_tokens = sum(tokens) / len(tokens)
    tps = mean_tokens / mean_time if mean_time > 0 else 0.0
    return {
        "latency_s": mean_time,
        "tokens_per_sec": tps,
        "gen_tokens": mean_tokens,
    }
