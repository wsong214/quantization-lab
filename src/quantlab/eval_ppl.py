"""Perplexity on a text sample. Token count is the scored next-token count."""

from __future__ import annotations

import math

import torch
from torch import nn


@torch.no_grad()
def perplexity(
    model: nn.Module,
    tokenizer,
    text: str,
    device: torch.device,
    max_tokens: int = 1024,
    stride: int = 512,
) -> dict[str, float]:
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"][0]
    if input_ids.numel() < 8:
        raise ValueError("Evaluation corpus is too short")
    input_ids = input_ids[: max_tokens + 1]
    nll_sum = 0.0
    token_count = 0
    seq_len = input_ids.size(0)
    prev_end = 0
    window = max(stride, 2)
    for start in range(0, seq_len - 1, stride):
        end = min(start + window, seq_len)
        chunk = input_ids[start:end].unsqueeze(0).to(device)
        outputs = model(chunk)
        logits = outputs.logits[:, :-1, :].contiguous()
        labels = chunk[:, 1:].contiguous()
        overlap = max(0, prev_end - start - 1)
        if overlap > 0:
            logits = logits[:, overlap:, :]
            labels = labels[:, overlap:]
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        nll_sum += float((-token_log_probs).sum().item())
        token_count += int(labels.numel())
        prev_end = end
        if end == seq_len:
            break
    mean_nll = nll_sum / max(token_count, 1)
    return {
        "perplexity": math.exp(mean_nll),
        "nll": mean_nll,
        "ppl_tokens": float(token_count),
        "ppl_input_tokens": float(seq_len),
    }
