#!/usr/bin/env python

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.iibalance.data.dataset import CremaCacheDataset, crema_collate_fn
from src.iibalance.trainers.unimodal import UnimodalModel
from src.iibalance.utils.io import save_json, strip_ddp_prefix
from src.iibalance.utils.metrics import normalized_entropy_from_logits, softmax_temperature


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate IIB prior from unimodal predictions.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--audio-checkpoint", type=str, required=True)
    parser.add_argument("--video-checkpoint", type=str, required=True)
    parser.add_argument("--output-path", type=str, default="artifacts/iib_prior.json")
    parser.add_argument("--tau", type=float, default=0.07, help="Budget normalization temperature.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--clip-frames", type=int, default=16)
    parser.add_argument("--max-audio-frames", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def _load_model(checkpoint_path: str | Path, modality: str, device: torch.device) -> UnimodalModel:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = UnimodalModel(
        modality=modality,
        num_classes=int(ckpt["num_classes"]),
        embed_dim=int(ckpt.get("embed_dim", 256)),
        n_mels=int(ckpt.get("n_mels", 64)),
        video_pretrained=False,
    )
    model.load_state_dict(strip_ddp_prefix(ckpt["state_dict"]), strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda:0" if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    dataset = CremaCacheDataset(
        manifest_path=args.manifest,
        split="train",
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
    audio_model = _load_model(args.audio_checkpoint, modality="audio", device=device)
    video_model = _load_model(args.video_checkpoint, modality="video", device=device)

    entropy_audio: list[torch.Tensor] = []
    entropy_video: list[torch.Tensor] = []
    for batch in loader:
        audio_inputs = {
            "audio": batch["audio"].to(device, non_blocking=True),
            "audio_lengths": batch["audio_lengths"].to(device, non_blocking=True),
            "video": None,
        }
        video_inputs = {
            "audio": None,
            "audio_lengths": None,
            "video": batch["video"].to(device, non_blocking=True),
        }
        _, audio_logits = audio_model(audio_inputs)
        _, video_logits = video_model(video_inputs)
        entropy_audio.append(normalized_entropy_from_logits(audio_logits).cpu())
        entropy_video.append(normalized_entropy_from_logits(video_logits).cpu())

    e_audio = torch.cat(entropy_audio, dim=0)
    e_video = torch.cat(entropy_video, dim=0)
    b_audio = torch.mean(1.0 - e_audio)
    b_video = torch.mean(1.0 - e_video)
    B = torch.stack([b_audio, b_video], dim=0)
    beta = softmax_temperature(B, temperature=args.tau)
    anchor_index = int(torch.argmax(beta).item())
    anchor_modality = "audio" if anchor_index == 0 else "video"
    output = {
        "tau": args.tau,
        "B": {"audio": float(b_audio.item()), "video": float(b_video.item())},
        "beta": {"audio": float(beta[0].item()), "video": float(beta[1].item())},
        "anchor_index": anchor_index,
        "anchor_modality": anchor_modality,
        "num_train_samples": len(dataset),
        "formula": "B_m = E[1 - H(p_m)], beta = softmax(B / tau)",
    }
    save_json(args.output_path, output)
    print(f"[estimate_iib] saved IIB prior to {args.output_path}")
    print(
        f"[estimate_iib] B_audio={output['B']['audio']:.6f}, B_video={output['B']['video']:.6f}, "
        f"beta_audio={output['beta']['audio']:.6f}, beta_video={output['beta']['video']:.6f}, "
        f"anchor={anchor_modality}"
    )


if __name__ == "__main__":
    main()
