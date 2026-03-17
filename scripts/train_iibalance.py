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
from src.iibalance.losses.pra import AnchorPrototypeBank
from src.iibalance.models.iibalance import IIBalanceModel
from src.iibalance.trainers.multimodal import eval_epoch, train_epoch
from src.iibalance.utils.distributed import (
    cleanup_distributed,
    get_rank,
    is_distributed,
    is_main_process,
    setup_distributed,
)
from src.iibalance.utils.io import ensure_dir, load_json, save_checkpoint, strip_ddp_prefix
from src.iibalance.utils.scheduler import build_warmup_cosine_scheduler
from src.iibalance.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IIBalance model on cached features.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--manifest", type=str, required=False)
    parser.add_argument("--iib-prior", type=str, required=False)
    parser.add_argument("--audio-checkpoint", type=str, required=False)
    parser.add_argument("--video-checkpoint", type=str, required=False)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--clip-frames", type=int, default=None)
    parser.add_argument("--max-audio-frames", type=int, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--n-mels", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--tau-p", type=float, default=None)
    parser.add_argument("--lambda-start", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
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
        "iib_prior": args.iib_prior,
        "audio_checkpoint": args.audio_checkpoint,
        "video_checkpoint": args.video_checkpoint,
        "output_dir": args.output_dir,
        "train": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "seed": args.seed,
            "gamma": args.gamma,
            "tau_p": args.tau_p,
            "lambda_start": args.lambda_start,
            "rho": args.rho,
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

    def _prune(value):
        if isinstance(value, dict):
            return {k: _prune(v) for k, v in value.items() if v is not None}
        return value

    return _prune(merged)


def _distributed_backend() -> str:
    return "nccl" if torch.cuda.is_available() else "gloo"


def _aggregate_multimodal(metrics, device: torch.device) -> tuple[float, float, float, float]:
    local = torch.tensor(
        [
            metrics.loss * metrics.samples,
            float(metrics.correct_av),
            float(metrics.correct_audio),
            float(metrics.correct_video),
            float(metrics.samples),
        ],
        device=device,
    )
    if is_distributed():
        dist.all_reduce(local, op=dist.ReduceOp.SUM)
    loss = (local[0] / local[4].clamp_min(1.0)).item()
    acc_av = (local[1] / local[4].clamp_min(1.0)).item()
    acc_a = (local[2] / local[4].clamp_min(1.0)).item()
    acc_v = (local[3] / local[4].clamp_min(1.0)).item()
    return loss, acc_av, acc_a, acc_v


def _load_unimodal_into_multimodal(
    model: IIBalanceModel,
    audio_ckpt_path: str | Path,
    video_ckpt_path: str | Path,
) -> None:
    audio_ckpt = torch.load(audio_ckpt_path, map_location="cpu")
    video_ckpt = torch.load(video_ckpt_path, map_location="cpu")
    audio_state = strip_ddp_prefix(audio_ckpt["state_dict"])
    video_state = strip_ddp_prefix(video_ckpt["state_dict"])
    audio_encoder_state = {k[len("encoder.") :]: v for k, v in audio_state.items() if k.startswith("encoder.")}
    audio_head_state = {k[len("head.") :]: v for k, v in audio_state.items() if k.startswith("head.")}
    video_encoder_state = {k[len("encoder.") :]: v for k, v in video_state.items() if k.startswith("encoder.")}
    video_head_state = {k[len("head.") :]: v for k, v in video_state.items() if k.startswith("head.")}
    model.audio_encoder.load_state_dict(audio_encoder_state, strict=True)
    model.audio_head.load_state_dict(audio_head_state, strict=True)
    model.video_encoder.load_state_dict(video_encoder_state, strict=True)
    model.video_head.load_state_dict(video_head_state, strict=True)


def main() -> None:
    args = parse_args()
    config = _merge_config(args)
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})
    manifest = config.get("manifest")
    iib_prior_path = config.get("iib_prior")
    audio_ckpt_path = config.get("audio_checkpoint")
    video_ckpt_path = config.get("video_checkpoint")
    if manifest is None or iib_prior_path is None or audio_ckpt_path is None or video_ckpt_path is None:
        raise ValueError("manifest, iib_prior, audio_checkpoint and video_checkpoint are required.")

    output_dir = ensure_dir(config["output_dir"])
    epochs = int(train_cfg.get("epochs", 50))
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 4))
    lr = float(train_cfg.get("lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    seed = int(train_cfg.get("seed", 3407))
    gamma = float(train_cfg.get("gamma", 0.5))
    tau_p = float(train_cfg.get("tau_p", 0.5))
    lambda_start = float(train_cfg.get("lambda_start", 1.0))
    rho = float(train_cfg.get("rho", 0.9))
    embed_dim = int(model_cfg.get("embed_dim", 256))
    n_mels = int(model_cfg.get("n_mels", 64))
    clip_frames = int(model_cfg.get("clip_frames", 16))
    max_audio_frames = model_cfg.get("max_audio_frames")
    video_pretrained = bool(model_cfg.get("video_pretrained", True))

    dist_ctx = setup_distributed(backend=_distributed_backend())
    seed_everything(seed + get_rank())
    device = dist_ctx.device

    prior = load_json(iib_prior_path)
    beta_prior = torch.tensor([prior["beta"]["audio"], prior["beta"]["video"]], dtype=torch.float32, device=device)
    anchor_index = int(prior.get("anchor_index", int(torch.argmax(beta_prior).item())))

    train_dataset = CremaCacheDataset(
        manifest_path=manifest,
        split="train",
        mode="av",
        clip_frames=clip_frames,
        max_audio_frames=max_audio_frames,
    )
    val_dataset = CremaCacheDataset(
        manifest_path=manifest,
        split="val",
        mode="av",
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

    model = IIBalanceModel(
        num_classes=num_classes,
        embed_dim=embed_dim,
        n_mels=n_mels,
        video_pretrained=video_pretrained,
    ).to(device)
    _load_unimodal_into_multimodal(model, audio_ckpt_path=audio_ckpt_path, video_ckpt_path=video_ckpt_path)
    prototype_bank = AnchorPrototypeBank(num_classes=num_classes, embed_dim=embed_dim, momentum=rho).to(device)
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
        train_metrics = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            beta_prior=beta_prior,
            anchor_index=anchor_index,
            prototype_bank=prototype_bank,
            epoch=epoch,
            total_epochs=epochs,
            gamma=gamma,
            tau_p=tau_p,
            lambda_start=lambda_start,
        )
        val_metrics = eval_epoch(
            model=model,
            loader=val_loader,
            device=device,
            beta_prior=beta_prior,
            mode="av",
        )
        scheduler.step()
        train_loss, train_acc_m, train_acc_a, train_acc_v = _aggregate_multimodal(train_metrics, device=device)
        val_loss, val_acc_m, val_acc_a, val_acc_v = _aggregate_multimodal(val_metrics, device=device)
        if is_main_process():
            print(
                f"[train_iibalance] epoch={epoch + 1}/{epochs} "
                f"train_loss={train_loss:.4f} train_acc_m={train_acc_m:.4f} "
                f"train_acc_a={train_acc_a:.4f} train_acc_v={train_acc_v:.4f} "
                f"val_loss={val_loss:.4f} val_acc_m={val_acc_m:.4f} "
                f"val_acc_a={val_acc_a:.4f} val_acc_v={val_acc_v:.4f}"
            )
            if val_acc_m > best_acc:
                best_acc = val_acc_m
                state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
                save_checkpoint(
                    output_dir / "best_iibalance.pt",
                    {
                        "epoch": epoch + 1,
                        "val_acc_m": val_acc_m,
                        "val_acc_a": val_acc_a,
                        "val_acc_v": val_acc_v,
                        "state_dict": state_dict,
                        "num_classes": num_classes,
                        "embed_dim": embed_dim,
                        "n_mels": n_mels,
                        "beta_prior": beta_prior.detach().cpu().tolist(),
                        "anchor_index": anchor_index,
                        "gamma": gamma,
                        "tau_p": tau_p,
                        "rho": rho,
                        "lambda_start": lambda_start,
                        "prototype_bank": prototype_bank.prototypes.detach().cpu(),
                    },
                )

    cleanup_distributed()


if __name__ == "__main__":
    main()
