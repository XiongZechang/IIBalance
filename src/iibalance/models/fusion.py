from __future__ import annotations

import torch


def compute_bayesian_fusion_weights(
    beta: torch.Tensor,
    uncertainty: torch.Tensor,
    gate_logits: torch.Tensor,
    available_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute alpha and normalized fusion weights.

    Shapes:
      beta: [M]
      uncertainty: [B, M]
      gate_logits: [B, M]
      available_mask: [B, M] (1 for available modality, 0 for missing)
    """
    beta = beta.view(1, -1).to(uncertainty.device)
    alpha = beta * torch.exp(-uncertainty) * torch.sigmoid(gate_logits)
    if available_mask is not None:
        alpha = alpha * available_mask.to(alpha.dtype)
    denom = alpha.sum(dim=1, keepdim=True).clamp_min(eps)
    weights = alpha / denom
    return alpha, weights
