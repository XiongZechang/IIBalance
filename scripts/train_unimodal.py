#!/usr/bin/env python

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.iibalance.config import deep_merge, load_yaml_config
from src.iibalance.data.dataset import CremaCacheDataset, crema_collate_fn
from src.iibalance.trainers.unimodal import UnimodalModel, eval_epoch, train_epoch
from src.iibalance.utils.distributed import (
    cleanup_distributed,
    get_rank,
    is_distributed,
    is_main_process,
    setup_distributed,
)
from src.iibalance.utils.io import ensure_dir, save_checkpoint
from src.iibalance.utils.scheduler import build_warmup_cosine_scheduler
from src.iibalance.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train unimodal model on cached features.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--manifest", type=str, required=False)
    parser.add_argument("--modality", type=str, choices=["audio", "video"], required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--n-mels", type=int, default=None)
    parser.add_argument("--clip-frames", type=int, default=None)
    parser.add_argument("--max-audio-frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--video-pretrained", action="store_true")
    parser.add_argument("--no-video-pretrained", dest="video_pretrained", action="store_false")
    parser.set_defaults(video_pretrained=True)
    return parser.parse_args()


def _merge_config(args: argparse.Namespace) -> dict:
    config = {}
    if args.config is not None:
        config = load_yaml_config(args.config)
    cli = {
        "manifest": args.manifest,
        "modality": args.modality,
        "output_dir": args.output_dir,
        "train": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "seed": args.seed,
        },
        "model": {
            "embed_dim": args.embed_dim,
            "n_mels": args.n_mels,
            "clip_frames": args.clip_frames,
            "max_audio_frames": args.max_audio_frames,
            "video_pretrained": args.video_pretrained,
        },
    }
    merged = deep_merge(config, cli)
    # prune None values
    def _prune(value):
        if isinstance(value, dict):
            return {k: _prune(v) for k, v in value.items() if v is not None}
        return value

    return _prune(merged)


def _distributed_backend() -> str:
    if torch.cuda.is_available():
        return "nccl"
    return "gloo"


def _aggregate(loss: float, correct: int, samples: int, device: torch.device) -> tuple[float, float]:
    tensor = torch.tensor([loss * samples, float(correct), float(samples)], device=device)
    if is_distributed():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    loss_avg = (tensor[0] / tensor[2].clamp_min(1.0)).item()
    acc = (tensor[1] / tensor[2].clamp_min(1.0)).item()
    return loss_avg, acc


def main() -> None:
    args = parse_args()
    config = _merge_config(args)
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})

    manifest = config.get("manifest")
    if manifest is None:
        raise ValueError("manifest path is required.")
    output_dir = ensure_dir(config["output_dir"])
    epochs = int(train_cfg.get("epochs", 50))
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 4))
    lr = float(train_cfg.get("lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    seed = int(train_cfg.get("seed", 3407))
    embed_dim = int(model_cfg.get("embed_dim", 256))
    n_mels = int(model_cfg.get("n_mels", 64))
    clip_frames = int(model_cfg.get("clip_frames", 16))
    max_audio_frames = model_cfg.get("max_audio_frames")
    video_pretrained = bool(model_cfg.get("video_pretrained", True))

    dist_ctx = setup_distributed(backend=_distributed_backend())
    seed_everything(seed + get_rank())
    device = dist_ctx.device

    train_dataset = CremaCacheDataset(
        manifest_path=manifest,
        split="train",
        mode=args.modality,
        clip_frames=clip_frames,
        max_audio_frames=max_audio_frames,
    )
    val_dataset = CremaCacheDataset(
        manifest_path=manifest,
        split="val",
        mode=args.modality,
        clip_frames=clip_frames,
        max_audio_frames=max_audio_frames,
    )
    num_classes = int(train_dataset.df["label_id"].nunique())

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_distributed() else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_distributed() else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=crema_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=crema_collate_fn,
        drop_last=False,
    )

    model = UnimodalModel(
        modality=args.modality,
        num_classes=num_classes,
        embed_dim=embed_dim,
        n_mels=n_mels,
        video_pretrained=video_pretrained,
    ).to(device)
    if is_distributed():
        model = DDP(model, device_ids=[dist_ctx.local_rank] if torch.cuda.is_available() else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs
    )

    best_acc = -1.0
    for epoch in range(epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = train_epoch(model, train_loader, optimizer, device=device, modality=args.modality)
        val_metrics = eval_epoch(model, val_loader, device=device, modality=args.modality)
        scheduler.step()

        train_loss, train_acc = _aggregate(
            train_metrics.loss, train_metrics.correct, train_metrics.samples, device=device
        )
        val_loss, val_acc = _aggregate(val_metrics.loss, val_metrics.correct, val_metrics.samples, device=device)

        if is_main_process():
            print(
                f"[train_unimodal][{args.modality}] epoch={epoch + 1}/{epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )
            if val_acc > best_acc:
                best_acc = val_acc
                state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
                save_checkpoint(
                    output_dir / f"best_{args.modality}.pt",
                    {
                        "modality": args.modality,
                        "epoch": epoch + 1,
                        "val_acc": val_acc,
                        "state_dict": state_dict,
                        "num_classes": num_classes,
                        "embed_dim": embed_dim,
                        "n_mels": n_mels,
                    },
                )

    cleanup_distributed()


if __name__ == "__main__":
    main()
