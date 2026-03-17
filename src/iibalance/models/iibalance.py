from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from src.iibalance.models.encoders import AudioEncoderBiGRU, VideoEncoderMobileNetV2
from src.iibalance.models.fusion import compute_bayesian_fusion_weights


@dataclass
class IIBalanceOutputs:
    audio_embed: torch.Tensor
    video_embed: torch.Tensor
    audio_logits: torch.Tensor
    video_logits: torch.Tensor
    fused_logits: torch.Tensor
    fusion_alpha: torch.Tensor
    fusion_weights: torch.Tensor
    uncertainty: torch.Tensor
    available_mask: torch.Tensor


class IIBalanceModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        n_mels: int = 64,
        video_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.audio_encoder = AudioEncoderBiGRU(n_mels=n_mels, hidden_dim=128, num_layers=2, embed_dim=embed_dim)
        self.video_encoder = VideoEncoderMobileNetV2(embed_dim=embed_dim, pretrained=video_pretrained)
        self.audio_head = nn.Linear(embed_dim, num_classes)
        self.video_head = nn.Linear(embed_dim, num_classes)
        self.fused_head = nn.Linear(embed_dim, num_classes)
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2 + 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

    def _uncertainty(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
        return entropy / math.log(self.num_classes)

    def forward(
        self,
        *,
        audio_mel: torch.Tensor,
        audio_lengths: torch.Tensor,
        video_clip: torch.Tensor,
        beta_prior: torch.Tensor,
        mode: str = "av",
    ) -> IIBalanceOutputs:
        audio_embed = self.audio_encoder(audio_mel, audio_lengths)
        video_embed = self.video_encoder(video_clip)
        audio_logits = self.audio_head(audio_embed)
        video_logits = self.video_head(video_embed)
        uncertainty = torch.stack([self._uncertainty(audio_logits), self._uncertainty(video_logits)], dim=1)
        gate_uncertainty = uncertainty.clone()
        gate_audio_embed = audio_embed
        gate_video_embed = video_embed
        available_mask = torch.ones_like(uncertainty)
        if mode == "audio":
            available_mask[:, 1] = 0.0
            gate_uncertainty[:, 1] = 1.0
            gate_video_embed = torch.zeros_like(video_embed)
        elif mode == "video":
            available_mask[:, 0] = 0.0
            gate_uncertainty[:, 0] = 1.0
            gate_audio_embed = torch.zeros_like(audio_embed)

        gate_input = torch.cat([gate_uncertainty, gate_audio_embed, gate_video_embed], dim=1)
        gate_logits = self.gate_mlp(gate_input)
        alpha, fusion_weights = compute_bayesian_fusion_weights(
            beta=beta_prior, uncertainty=uncertainty, gate_logits=gate_logits, available_mask=available_mask
        )
        fused_embed = fusion_weights[:, 0:1] * audio_embed + fusion_weights[:, 1:2] * video_embed
        fused_logits = self.fused_head(fused_embed)
        return IIBalanceOutputs(
            audio_embed=audio_embed,
            video_embed=video_embed,
            audio_logits=audio_logits,
            video_logits=video_logits,
            fused_logits=fused_logits,
            fusion_alpha=alpha,
            fusion_weights=fusion_weights,
            uncertainty=uncertainty,
            available_mask=available_mask,
        )
