from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.iibalance.utils.distributed import all_reduce_tensor, get_world_size


class AnchorPrototypeBank(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int, momentum: float = 0.9) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_classes, embed_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        # features: [B, D], labels: [B]
        device = features.device
        sums = torch.zeros(self.num_classes, self.embed_dim, device=device, dtype=features.dtype)
        counts = torch.zeros(self.num_classes, device=device, dtype=features.dtype)
        sums.index_add_(0, labels, features)
        counts.index_add_(0, labels, torch.ones_like(labels, dtype=features.dtype))
        sums = all_reduce_tensor(sums)
        counts = all_reduce_tensor(counts)
        valid = counts > 0
        means = torch.zeros_like(sums)
        means[valid] = sums[valid] / counts[valid].unsqueeze(1)
        for class_idx in range(self.num_classes):
            if not bool(valid[class_idx]):
                continue
            if not bool(self.initialized[class_idx]):
                self.prototypes[class_idx] = means[class_idx]
                self.initialized[class_idx] = True
                continue
            self.prototypes[class_idx] = (
                self.momentum * self.prototypes[class_idx] + (1.0 - self.momentum) * means[class_idx]
            )
        if get_world_size() > 1:
            self.prototypes[:] = all_reduce_tensor(self.prototypes) / get_world_size()


def prototype_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    tau_p: float = 0.5,
) -> torch.Tensor:
    if features.shape[0] == 0:
        return torch.zeros((), device=features.device)
    norm_features = F.normalize(features, dim=-1)
    norm_prototypes = F.normalize(prototypes, dim=-1)
    logits = torch.matmul(norm_features, norm_prototypes.t()) / tau_p
    return F.cross_entropy(logits, labels)
