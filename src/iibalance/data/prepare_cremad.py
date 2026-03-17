"""
Usage:
python -m src.iibalance.data.prepare_cremad \
  --raw-root data/raw/test_videos \
  --cache-root data/cache/test_videos \
  --split-seed 3407
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from facenet_pytorch import MTCNN
from tqdm import tqdm

from src.iibalance.data.audio import preprocess_audio_feature
from src.iibalance.data.metadata import discover_cremad_samples
from src.iibalance.data.split import build_stratified_split
from src.iibalance.data.video import preprocess_video_feature
from src.iibalance.utils.io import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cached features from raw videos.")
    parser.add_argument("--raw-root", type=str, required=True, help="Root directory containing raw video files.")
    parser.add_argument("--cache-root", type=str, required=True, help="Output cache root.")
    parser.add_argument("--split-seed", type=int, default=3407, help="Random seed for fixed 9:1 split.")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train ratio for fixed split.")
    parser.add_argument("--target-fps", type=float, default=16.0, help="Frame sampling FPS.")
    parser.add_argument("--frame-size", type=int, default=224, help="Video frame size.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Audio sample rate.")
    parser.add_argument("--n-mels", type=int, default=64, help="Log-Mel bins.")
    parser.add_argument("--win-length-ms", type=float, default=25.0, help="Window size in ms.")
    parser.add_argument("--hop-length-ms", type=float, default=10.0, help="Hop size in ms.")
    parser.add_argument("--device", type=str, default="cuda", help="Device for MTCNN: cuda or cpu.")
    parser.add_argument("--overwrite", action="store_true", help="Re-generate existing features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    cache_root = Path(args.cache_root)
    video_out_root = ensure_dir(cache_root / "video")
    audio_out_root = ensure_dir(cache_root / "audio")
    manifest_root = ensure_dir(cache_root / "manifests")
    samples = discover_cremad_samples(raw_root)
    split_map, split_stats = build_stratified_split(samples, train_ratio=args.train_ratio, seed=args.split_seed)

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    mtcnn = MTCNN(keep_all=True, device=torch.device("cuda:0" if use_cuda else "cpu"))

    records: list[dict[str, object]] = []
    progress = tqdm(samples, desc="Preparing cache", total=len(samples))
    for sample in progress:
        video_feature_path = video_out_root / f"{sample.sample_id}.pt"
        audio_feature_path = audio_out_root / f"{sample.sample_id}.pt"
        if args.overwrite or not video_feature_path.exists():
            preprocess_video_feature(
                sample.raw_video_path,
                output_path=video_feature_path,
                mtcnn=mtcnn,
                target_fps=args.target_fps,
                output_size=args.frame_size,
            )
        if args.overwrite or not audio_feature_path.exists():
            preprocess_audio_feature(
                sample.raw_video_path,
                output_path=audio_feature_path,
                sample_rate=args.sample_rate,
                n_mels=args.n_mels,
                win_length_ms=args.win_length_ms,
                hop_length_ms=args.hop_length_ms,
            )
        records.append(
            {
                "sample_id": sample.sample_id,
                "split": split_map[sample.sample_id],
                "label_id": sample.label_id,
                "emotion_code": sample.emotion_code,
                "actor_id": sample.actor_id,
                "sentence_code": sample.sentence_code,
                "intensity_code": sample.intensity_code,
                "raw_video_path": sample.raw_video_path,
                "video_feature_path": str(video_feature_path.resolve()),
                "audio_feature_path": str(audio_feature_path.resolve()),
            }
        )

    manifest_path = manifest_root / "cremad_manifest.csv"
    stats_path = manifest_root / "split_stats.json"
    pd.DataFrame(records).sort_values("sample_id").to_csv(manifest_path, index=False)
    save_json(
        stats_path,
        {
            "seed": args.split_seed,
            "train_ratio": args.train_ratio,
            "train_count": split_stats.train_count,
            "val_count": split_stats.val_count,
            "label_distribution_train": split_stats.label_distribution_train,
            "label_distribution_val": split_stats.label_distribution_val,
        },
    )
    print(f"[prepare_cremad] manifest saved to {manifest_path}")
    print(f"[prepare_cremad] split stats saved to {stats_path}")


if __name__ == "__main__":
    main()
