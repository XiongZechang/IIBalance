from __future__ import annotations

import math

import torch


def top1_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean()


def normalized_entropy_from_logits(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    return entropy / math.log(logits.shape[-1])


def softmax_temperature(values: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(values / temperature, dim=0)
