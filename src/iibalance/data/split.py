from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from sklearn.model_selection import StratifiedShuffleSplit

from .metadata import CremaSample


@dataclass(frozen=True)
class SplitStats:
    train_count: int
    val_count: int
    label_distribution_train: dict[int, int]
    label_distribution_val: dict[int, int]


def build_stratified_split(
    samples: list[CremaSample], train_ratio: float = 0.9, seed: int = 3407
) -> tuple[dict[str, str], SplitStats]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    labels = [sample.label_id for sample in samples]
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    indices = list(range(len(samples)))
    train_indices, val_indices = next(splitter.split(indices, labels))
    split_map: dict[str, str] = {}
    for idx in train_indices:
        split_map[samples[idx].sample_id] = "train"
    for idx in val_indices:
        split_map[samples[idx].sample_id] = "val"
    train_dist = Counter(samples[idx].label_id for idx in train_indices)
    val_dist = Counter(samples[idx].label_id for idx in val_indices)
    stats = SplitStats(
        train_count=len(train_indices),
        val_count=len(val_indices),
        label_distribution_train=dict(train_dist),
        label_distribution_val=dict(val_dist),
    )
    return split_map, stats
