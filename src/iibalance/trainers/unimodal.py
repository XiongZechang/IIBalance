from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.iibalance.models.encoders import AudioEncoderBiGRU, VideoEncoderMobileNetV2


class UnimodalModel(nn.Module):
    def __init__(
        self,
        modality: str,
        num_classes: int,
        embed_dim: int = 256,
        n_mels: int = 64,
        video_pretrained: bool = True,
    ) -> None:
        super().__init__()
        if modality not in {"audio", "video"}:
            raise ValueError(f"Unsupported modality: {modality}")
        self.modality = modality
        if modality == "audio":
            self.encoder = AudioEncoderBiGRU(n_mels=n_mels, hidden_dim=128, num_layers=2, embed_dim=embed_dim)
        else:
            self.encoder = VideoEncoderMobileNetV2(embed_dim=embed_dim, pretrained=video_pretrained)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.modality == "audio":
            emb = self.encoder(batch["audio"], batch["audio_lengths"])
        else:
            emb = self.encoder(batch["video"])
        logits = self.head(emb)
        return emb, logits


@dataclass
class EpochMetrics:
    loss: float
    acc: float
    samples: int
    correct: int


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    modality: str,
    use_tqdm: bool = False,
) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    iterator = tqdm(loader, desc="train", leave=False) if use_tqdm else loader
    for batch in iterator:
        labels = batch["labels"].to(device, non_blocking=True)
        inputs = {
            "audio": None,
            "audio_lengths": None,
            "video": None,
        }
        if modality == "audio":
            inputs["audio"] = batch["audio"].to(device, non_blocking=True)
            inputs["audio_lengths"] = batch["audio_lengths"].to(device, non_blocking=True)
        else:
            inputs["video"] = batch["video"].to(device, non_blocking=True)
        _, logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        preds = torch.argmax(logits, dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct += int((preds == labels).sum().item())
        total_samples += labels.size(0)
    return EpochMetrics(
        loss=total_loss / total_samples,
        acc=total_correct / total_samples,
        samples=total_samples,
        correct=total_correct,
    )


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    modality: str,
    use_tqdm: bool = False,
) -> EpochMetrics:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    iterator = tqdm(loader, desc="eval", leave=False) if use_tqdm else loader
    for batch in iterator:
        labels = batch["labels"].to(device, non_blocking=True)
        inputs = {
            "audio": None,
            "audio_lengths": None,
            "video": None,
        }
        if modality == "audio":
            inputs["audio"] = batch["audio"].to(device, non_blocking=True)
            inputs["audio_lengths"] = batch["audio_lengths"].to(device, non_blocking=True)
        else:
            inputs["video"] = batch["video"].to(device, non_blocking=True)
        _, logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        preds = torch.argmax(logits, dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct += int((preds == labels).sum().item())
        total_samples += labels.size(0)
    return EpochMetrics(
        loss=total_loss / total_samples,
        acc=total_correct / total_samples,
        samples=total_samples,
        correct=total_correct,
    )
