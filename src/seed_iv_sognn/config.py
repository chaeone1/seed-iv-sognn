from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SESSION_LABELS: dict[int, list[int]] = {
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}

CLASS_NAMES = {
    0: "neutral",
    1: "sad",
    2: "fear",
    3: "happy",
}


@dataclass(frozen=True)
class DataConfig:
    data_root: Path = Path("dataset/eeg_feature_smooth")
    feature_prefix: str = "de_LDS"
    max_time: int = 64
    electrodes: int = 62
    bands: int = 5
    trials_per_session: int = 24
    normalization: str = "trial_time"

