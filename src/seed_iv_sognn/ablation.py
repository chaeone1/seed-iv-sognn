from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .channels import load_channel_names, parse_channels
from .config import DataConfig
from .data import SeedIVDataset, apply_train_zscore, load_seed_iv
from .model import SOGNN
from .train import evaluate, get_device


def evaluate_channel_subset(
    checkpoint_path: Path,
    keep_channels: list[int],
    data_root: Path = Path("dataset/eeg_feature_smooth"),
    channel_order: Path = Path("dataset/Channel Order.xlsx"),
    batch_size: int = 16,
    normalization: str = "trial_time",
    device_name: str = "auto",
) -> dict:
    device = get_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    subject = int(checkpoint["result"]["subject"])
    config_dict = checkpoint.get("config", {})
    model = SOGNN(top_k=int(config_dict.get("top_k", 10)), dropout=float(config_dict.get("dropout", 0.1))).to(device)
    model.load_state_dict(checkpoint["model_state"])

    data_config = DataConfig(data_root=data_root, normalization="trial_time" if normalization == "trial_time" else "none")
    arrays = load_seed_iv(data_config)
    train_mask = arrays.subjects != subject
    test_mask = arrays.subjects == subject
    train_x, test_x = arrays.x[train_mask].copy(), arrays.x[test_mask].copy()
    if normalization == "train_zscore":
        _, test_x = apply_train_zscore(train_x, test_x)

    masked_x = np.zeros_like(test_x)
    masked_x[:, keep_channels, :, :] = test_x[:, keep_channels, :, :]
    loader = DataLoader(SeedIVDataset(masked_x, arrays.y[test_mask]), batch_size=batch_size, shuffle=False)
    metrics = evaluate(model, loader, device)
    channel_names = load_channel_names(channel_order)
    return {
        "checkpoint": str(checkpoint_path),
        "subject": subject,
        "n_channels": len(keep_channels),
        "keep_channels_1_based": [index + 1 for index in keep_channels],
        "keep_channel_names": [channel_names[index] for index in keep_channels],
        "metrics": metrics,
    }


def evaluate_channel_spec(
    checkpoint_path: Path,
    channel_spec: str,
    data_root: Path = Path("dataset/eeg_feature_smooth"),
    channel_order: Path = Path("dataset/Channel Order.xlsx"),
    batch_size: int = 16,
    normalization: str = "trial_time",
    device_name: str = "auto",
) -> dict:
    names = load_channel_names(channel_order)
    keep = parse_channels(channel_spec, names)
    return evaluate_channel_subset(
        checkpoint_path=checkpoint_path,
        keep_channels=keep,
        data_root=data_root,
        channel_order=channel_order,
        batch_size=batch_size,
        normalization=normalization,
        device_name=device_name,
    )


def save_ablation(result: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

