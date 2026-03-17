from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset


def uniform_sample_frames(video: torch.Tensor, clip_frames: int = 16) -> torch.Tensor:
    total_frames = video.shape[0]
    if total_frames <= 0:
        raise ValueError("Video tensor must have at least one frame.")
    if total_frames >= clip_frames:
        idx = torch.linspace(0, total_frames - 1, steps=clip_frames).long()
        return video[idx]
    pad_count = clip_frames - total_frames
    tail = video[-1:].repeat(pad_count, 1, 1, 1)
    return torch.cat([video, tail], dim=0)


class CremaCacheDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        mode: str = "av",
        clip_frames: int = 16,
        max_audio_frames: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.mode = mode
        self.clip_frames = clip_frames
        self.max_audio_frames = max_audio_frames
        df = pd.read_csv(self.manifest_path)
        if split not in {"train", "val"}:
            raise ValueError(f"Unsupported split: {split}")
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise RuntimeError(f"No samples found for split '{split}' in {manifest_path}")

    def __len__(self) -> int:
        return len(self.df)

    def _load_video(self, path: str) -> torch.Tensor:
        video = torch.load(path, map_location="cpu")
        if video.ndim != 4:
            raise ValueError(f"Unexpected video feature shape for {path}: {tuple(video.shape)}")
        return uniform_sample_frames(video, clip_frames=self.clip_frames)

    def _load_audio(self, path: str) -> tuple[torch.Tensor, int]:
        audio = torch.load(path, map_location="cpu")
        if audio.ndim != 2:
            raise ValueError(f"Unexpected audio feature shape for {path}: {tuple(audio.shape)}")
        if self.max_audio_frames is not None:
            audio = audio[:, : self.max_audio_frames]
        return audio, audio.shape[-1]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        item: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "label": int(row["label_id"]),
            "video": None,
            "audio": None,
            "audio_length": 0,
        }
        if self.mode in {"av", "video"}:
            item["video"] = self._load_video(row["video_feature_path"])
        if self.mode in {"av", "audio"}:
            audio, audio_length = self._load_audio(row["audio_feature_path"])
            item["audio"] = audio
            item["audio_length"] = audio_length
        return item


def crema_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    labels = torch.tensor([sample["label"] for sample in batch], dtype=torch.long)
    sample_ids = [sample["sample_id"] for sample in batch]
    has_video = batch[0]["video"] is not None
    has_audio = batch[0]["audio"] is not None
    result: dict[str, Any] = {
        "sample_ids": sample_ids,
        "labels": labels,
        "video": None,
        "audio": None,
        "audio_lengths": None,
    }
    if has_video:
        videos = [sample["video"] for sample in batch]
        result["video"] = torch.stack(videos, dim=0)
    if has_audio:
        audios = [sample["audio"] for sample in batch]
        lengths = torch.tensor([sample["audio_length"] for sample in batch], dtype=torch.long)
        max_len = int(lengths.max().item())
        n_mels = audios[0].shape[0]
        padded = torch.zeros(len(batch), n_mels, max_len, dtype=audios[0].dtype)
        for i, audio in enumerate(audios):
            padded[i, :, : audio.shape[-1]] = audio
        result["audio"] = padded
        result["audio_lengths"] = lengths
    return result
