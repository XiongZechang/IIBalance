from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torchvision
from torchvision.models import MobileNet_V2_Weights


class VideoEncoderMobileNetV2(nn.Module):
    def __init__(self, embed_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights: Optional[MobileNet_V2_Weights]
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = torchvision.models.mobilenet_v2(weights=weights)
        except Exception:
            backbone = torchvision.models.mobilenet_v2(weights=None)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(1280, embed_dim)

    def forward(self, video_clip: torch.Tensor) -> torch.Tensor:
        # video_clip: [B, T, 3, H, W]
        batch_size, clip_len = video_clip.shape[:2]
        x = video_clip.reshape(batch_size * clip_len, *video_clip.shape[2:])
        feats = self.features(x)
        pooled = self.pool(feats).flatten(1)
        pooled = pooled.reshape(batch_size, clip_len, -1).mean(dim=1)
        return self.proj(pooled)


class AudioEncoderBiGRU(nn.Module):
    def __init__(
        self,
        n_mels: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.rnn = nn.GRU(
            input_size=n_mels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_dim * 2, embed_dim)

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # mel: [B, n_mels, T]
        mel = mel.transpose(1, 2)  # [B, T, n_mels]
        lengths_cpu = lengths.detach().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            mel, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        rnn_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        max_len = rnn_out.shape[1]
        mask = torch.arange(max_len, device=rnn_out.device).unsqueeze(0) < lengths.unsqueeze(1)
        mask = mask.unsqueeze(-1).to(rnn_out.dtype)
        summed = (rnn_out * mask).sum(dim=1)
        denom = lengths.clamp_min(1).unsqueeze(1).to(rnn_out.dtype)
        pooled = summed / denom
        return self.proj(pooled)
