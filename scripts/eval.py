#!/usr/bin/env python

from __future__ import annotations

import argparse
import sys

import torch
from torch.utils.data import DataLoader

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.iibalance.data.dataset import CremaCacheDataset, crema_collate_fn
from src.iibalance.models.iibalance import IIBalanceModel
from src.iibalance.trainers.multimodal import eval_epoch
from src.iibalance.utils.io import strip_ddp_prefix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate IIBalance checkpoint.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["av", "audio", "video"], default="av")
    parser.add_argument("--split", type=str, choices=["train", "val"], default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--clip-frames", type=int, default=16)
    parser.add_argument("--max-audio-frames", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    dataset = CremaCacheDataset(
        manifest_path=args.manifest,
        split=args.split,
        mode="av",
        clip_frames=args.clip_frames,
        max_audio_frames=args.max_audio_frames,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=crema_collate_fn,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = IIBalanceModel(
        num_classes=int(ckpt["num_classes"]),
        embed_dim=int(ckpt.get("embed_dim", 256)),
        n_mels=int(ckpt.get("n_mels", 64)),
        video_pretrained=False,
    )
    model.load_state_dict(strip_ddp_prefix(ckpt["state_dict"]), strict=True)
    model.to(device)
    beta_prior = torch.tensor(ckpt.get("beta_prior", [0.5, 0.5]), dtype=torch.float32, device=device)
    metrics = eval_epoch(
        model=model,
        loader=loader,
        device=device,
        beta_prior=beta_prior,
        mode=args.mode,
    )
    primary_name = "Acc_m" if args.mode == "av" else ("Acc_a" if args.mode == "audio" else "Acc_v")
    print(
        f"[eval] mode={args.mode} {primary_name}={metrics.acc_av:.4f} "
        f"branch_audio_acc={metrics.acc_audio:.4f} branch_video_acc={metrics.acc_video:.4f}"
    )


if __name__ == "__main__":
    main()
