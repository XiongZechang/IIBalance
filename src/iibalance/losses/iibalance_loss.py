from __future__ import annotations

import torch
import torch.nn.functional as F

from src.iibalance.losses.pra import prototype_contrastive_loss
from src.iibalance.models.iibalance import IIBalanceOutputs


def stage_i_loss(
    outputs: IIBalanceOutputs,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    beta_prior: torch.Tensor,
    anchor_index: int,
    tau_p: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ce_audio = F.cross_entropy(outputs.audio_logits, labels)
    ce_video = F.cross_entropy(outputs.video_logits, labels)
    non_anchor_idx = 1 - anchor_index
    lambda_non_anchor = torch.relu(beta_prior[anchor_index] - beta_prior[non_anchor_idx])
    non_anchor_features = outputs.audio_embed if non_anchor_idx == 0 else outputs.video_embed
    pra = prototype_contrastive_loss(
        features=non_anchor_features,
        labels=labels,
        prototypes=prototypes,
        tau_p=tau_p,
    )
    total = ce_audio + ce_video + lambda_non_anchor * pra
    metrics = {
        "ce_audio": ce_audio.detach(),
        "ce_video": ce_video.detach(),
        "pra": pra.detach(),
        "lambda_non_anchor": lambda_non_anchor.detach(),
    }
    return total, metrics


def stage_ii_loss(outputs: IIBalanceOutputs, labels: torch.Tensor, gamma: float = 0.5) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ce_fused = F.cross_entropy(outputs.fused_logits, labels)
    ce_audio = F.cross_entropy(outputs.audio_logits, labels, reduction="none")
    ce_video = F.cross_entropy(outputs.video_logits, labels, reduction="none")
    weighted_unimodal = outputs.fusion_weights[:, 0] * ce_audio + outputs.fusion_weights[:, 1] * ce_video
    aux = weighted_unimodal.mean()
    total = ce_fused + gamma * aux
    metrics = {
        "ce_fused": ce_fused.detach(),
        "aux_unimodal": aux.detach(),
    }
    return total, metrics


def blend_stage_losses(
    stage_i: torch.Tensor,
    stage_ii: torch.Tensor,
    epoch: int,
    total_epochs: int,
    lambda_start: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive.")
    lambda_t = lambda_start * (1.0 - float(epoch) / float(total_epochs))
    lambda_tensor = torch.tensor(lambda_t, device=stage_i.device, dtype=stage_i.dtype)
    total = lambda_tensor * stage_i + (1.0 - lambda_tensor) * stage_ii
    return total, lambda_tensor
