from __future__ import annotations

from pathlib import Path

import pandas as pd

STANDARD_1020_19 = [
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
    "T7", "C3", "CZ", "C4", "T8",
    "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
]

EMOTIV_EPOC_14 = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
]

MUSE_APPROX_4 = ["FP1", "FP2", "TP7", "TP8"]

PRESETS = {
    "10-20": STANDARD_1020_19,
    "emotiv14": EMOTIV_EPOC_14,
    "muse4": MUSE_APPROX_4,
}


def load_channel_names(path: Path = Path("dataset/Channel Order.xlsx")) -> list[str]:
    df = pd.read_excel(path, header=None)
    return [str(value).strip().upper() for value in df.iloc[:, 0].dropna().tolist()]


def channel_indices_from_names(names: list[str], requested: list[str]) -> list[int]:
    lookup = {name: index for index, name in enumerate(names)}
    missing = [name for name in requested if name.upper() not in lookup]
    if missing:
        raise ValueError(f"Unknown channels: {missing}")
    return [lookup[name.upper()] for name in requested]


def parse_channels(spec: str, channel_names: list[str]) -> list[int]:
    if spec in PRESETS:
        return channel_indices_from_names(channel_names, PRESETS[spec])
    tokens = [token.strip() for token in spec.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Empty channel specification")
    if all(token.isdigit() for token in tokens):
        indices = [int(token) - 1 for token in tokens]
        if min(indices) < 0 or max(indices) >= len(channel_names):
            raise ValueError("1-based channel index out of range")
        return indices
    return channel_indices_from_names(channel_names, tokens)

