from __future__ import annotations

from dataclasses import dataclass

import torch
from tqdm import tqdm

from src.iibalance.losses.iibalance_loss import blend_stage_losses, stage_i_loss, stage_ii_loss
from src.iibalance.losses.pra import AnchorPrototypeBank
from src.iibalance.models.iibalance import IIBalanceModel


@dataclass
class MultiEpochMetrics:
    loss: float
    acc_av: float
    acc_audio: float
    acc_video: float
    samples: int
    correct_av: int
    correct_audio: int
    correct_video: int


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    result = dict(batch)
    result["labels"] = batch["labels"].to(device, non_blocking=True)
    if batch["audio"] is not None:
        result["audio"] = batch["audio"].to(device, non_blocking=True)
        result["audio_lengths"] = batch["audio_lengths"].to(device, non_blocking=True)
    if batch["video"] is not None:
        result["video"] = batch["video"].to(device, non_blocking=True)
    return result


def train_epoch(
    model: IIBalanceModel,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta_prior: torch.Tensor,
    anchor_index: int,
    prototype_bank: AnchorPrototypeBank,
    epoch: int,
    total_epochs: int,
    gamma: float,
    tau_p: float,
    lambda_start: float,
    use_tqdm: bool = False,
) -> MultiEpochMetrics:
    model.train()
    total_loss = 0.0
    total_correct_av = 0
    total_correct_a = 0
    total_correct_v = 0
    total_samples = 0
    iterator = tqdm(loader, desc="train", leave=False) if use_tqdm else loader
    for batch in iterator:
        batch = _to_device(batch, device)
        labels = batch["labels"]
        outputs = model(
            audio_mel=batch["audio"],
            audio_lengths=batch["audio_lengths"],
            video_clip=batch["video"],
            beta_prior=beta_prior,
            mode="av",
        )
        anchor_features = outputs.audio_embed if anchor_index == 0 else outputs.video_embed
        with torch.no_grad():
            prototype_bank.update(anchor_features.detach(), labels.detach())
        loss_i, _ = stage_i_loss(
            outputs=outputs,
            labels=labels,
            prototypes=prototype_bank.prototypes.detach(),
            beta_prior=beta_prior,
            anchor_index=anchor_index,
            tau_p=tau_p,
        )
        loss_ii, _ = stage_ii_loss(outputs=outputs, labels=labels, gamma=gamma)
        loss, _ = blend_stage_losses(
            stage_i=loss_i,
            stage_ii=loss_ii,
            epoch=epoch,
            total_epochs=total_epochs,
            lambda_start=lambda_start,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        preds_av = torch.argmax(outputs.fused_logits, dim=1)
        preds_a = torch.argmax(outputs.audio_logits, dim=1)
        preds_v = torch.argmax(outputs.video_logits, dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct_av += int((preds_av == labels).sum().item())
        total_correct_a += int((preds_a == labels).sum().item())
        total_correct_v += int((preds_v == labels).sum().item())
        total_samples += labels.size(0)
    return MultiEpochMetrics(
        loss=total_loss / total_samples,
        acc_av=total_correct_av / total_samples,
        acc_audio=total_correct_a / total_samples,
        acc_video=total_correct_v / total_samples,
        samples=total_samples,
        correct_av=total_correct_av,
        correct_audio=total_correct_a,
        correct_video=total_correct_v,
    )


@torch.no_grad()
def eval_epoch(
    model: IIBalanceModel,
    loader,
    device: torch.device,
    beta_prior: torch.Tensor,
    mode: str = "av",
    use_tqdm: bool = False,
) -> MultiEpochMetrics:
    model.eval()
    total_loss = 0.0
    total_correct_av = 0
    total_correct_a = 0
    total_correct_v = 0
    total_samples = 0
    iterator = tqdm(loader, desc=f"eval-{mode}", leave=False) if use_tqdm else loader
    for batch in iterator:
        batch = _to_device(batch, device)
        labels = batch["labels"]
        outputs = model(
            audio_mel=batch["audio"],
            audio_lengths=batch["audio_lengths"],
            video_clip=batch["video"],
            beta_prior=beta_prior,
            mode=mode,
        )
        logits = outputs.fused_logits
        if mode == "audio":
            logits = outputs.audio_logits
        elif mode == "video":
            logits = outputs.video_logits
        preds_av = torch.argmax(logits, dim=1)
        preds_a = torch.argmax(outputs.audio_logits, dim=1)
        preds_v = torch.argmax(outputs.video_logits, dim=1)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total_correct_av += int((preds_av == labels).sum().item())
        total_correct_a += int((preds_a == labels).sum().item())
        total_correct_v += int((preds_v == labels).sum().item())
        total_samples += labels.size(0)
    return MultiEpochMetrics(
        loss=total_loss / total_samples,
        acc_av=total_correct_av / total_samples,
        acc_audio=total_correct_a / total_samples,
        acc_video=total_correct_v / total_samples,
        samples=total_samples,
        correct_av=total_correct_av,
        correct_audio=total_correct_a,
        correct_video=total_correct_v,
    )
