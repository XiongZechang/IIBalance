from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from src.iibalance.constants import CREMAD_EMOTION_TO_ID, SUPPORTED_VIDEO_EXTENSIONS


@dataclass(frozen=True)
class CremaSample:
    sample_id: str
    actor_id: str
    sentence_code: str
    emotion_code: str
    intensity_code: str
    label_id: int
    raw_video_path: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def parse_cremad_filename(path: str | Path) -> CremaSample:
    path = Path(path)
    stem = path.stem
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected filename format: {path.name}")
    actor_id, sentence_code, emotion_code = parts[0], parts[1], parts[2]
    intensity_code = parts[3] if len(parts) > 3 else "UNK"
    if emotion_code not in CREMAD_EMOTION_TO_ID:
        raise ValueError(f"Unknown emotion code '{emotion_code}' in {path.name}")
    return CremaSample(
        sample_id=stem,
        actor_id=actor_id,
        sentence_code=sentence_code,
        emotion_code=emotion_code,
        intensity_code=intensity_code,
        label_id=CREMAD_EMOTION_TO_ID[emotion_code],
        raw_video_path=str(path.resolve()),
    )


def discover_cremad_samples(raw_root: str | Path) -> list[CremaSample]:
    raw_root = Path(raw_root)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw data root not found: {raw_root}")
    candidates: Iterable[Path] = (
        path
        for path in raw_root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )
    samples: list[CremaSample] = []
    for path in sorted(candidates):
        try:
            samples.append(parse_cremad_filename(path))
        except ValueError:
            # Ignore files that do not match the expected naming format.
            continue
    if not samples:
        raise RuntimeError(f"No valid video files found under {raw_root}")
    return samples
