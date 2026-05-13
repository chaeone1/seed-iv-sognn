from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from torch.utils.data import Dataset

from .config import DataConfig, SESSION_LABELS


@dataclass(frozen=True)
class TrialMeta:
    subject: int
    session: int
    trial: int
    file: str


@dataclass
class SeedIVArrays:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    trials: np.ndarray
    metas: list[TrialMeta]


class SeedIVDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32, copy=False)
        self.y = y.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def find_session_files(data_root: Path) -> list[Path]:
    files = sorted(data_root.glob("*/*.mat"), key=lambda p: (int(p.parent.name), _subject_from_path(p), p.name))
    if not files:
        raise FileNotFoundError(f"No .mat files found under {data_root}")
    return files


def _subject_from_path(path: Path) -> int:
    return int(path.name.split("_", 1)[0])


def _normalize_trial_time(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / np.maximum(std, eps)


def _pad_or_crop(x: np.ndarray, max_time: int) -> np.ndarray:
    channels, time, bands = x.shape
    out = np.zeros((channels, max_time, bands), dtype=np.float32)
    keep = min(time, max_time)
    out[:, :keep, :] = x[:, :keep, :]
    return out


def load_seed_iv(config: DataConfig) -> SeedIVArrays:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    subjects: list[int] = []
    sessions: list[int] = []
    trials: list[int] = []
    metas: list[TrialMeta] = []

    for file_path in find_session_files(config.data_root):
        session = int(file_path.parent.name)
        subject = _subject_from_path(file_path)
        mat = loadmat(file_path)
        labels = SESSION_LABELS[session]

        for trial in range(1, config.trials_per_session + 1):
            key = f"{config.feature_prefix}{trial}"
            if key not in mat:
                raise KeyError(f"{file_path} does not contain {key}")
            trial_x = np.asarray(mat[key], dtype=np.float32)
            if trial_x.shape[0] != config.electrodes or trial_x.shape[2] != config.bands:
                raise ValueError(f"Unexpected shape for {file_path}:{key}: {trial_x.shape}")
            if config.normalization == "trial_time":
                trial_x = _normalize_trial_time(trial_x)
            trial_x = _pad_or_crop(trial_x, config.max_time)
            xs.append(np.transpose(trial_x, (0, 2, 1)))
            ys.append(labels[trial - 1])
            subjects.append(subject)
            sessions.append(session)
            trials.append(trial)
            metas.append(TrialMeta(subject, session, trial, str(file_path)))

    x = np.stack(xs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    return SeedIVArrays(
        x=x,
        y=y,
        subjects=np.asarray(subjects, dtype=np.int64),
        sessions=np.asarray(sessions, dtype=np.int64),
        trials=np.asarray(trials, dtype=np.int64),
        metas=metas,
    )


def apply_train_zscore(train_x: np.ndarray, test_x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=(0, 3), keepdims=True)
    std = train_x.std(axis=(0, 3), keepdims=True)
    return (train_x - mean) / np.maximum(std, eps), (test_x - mean) / np.maximum(std, eps)

