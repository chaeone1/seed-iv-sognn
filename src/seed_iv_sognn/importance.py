from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import DataConfig
from .data import SeedIVDataset, apply_train_zscore, load_seed_iv
from .model import SOGNN
from .train import TrainConfig, evaluate, get_device, set_seed


def permutation_importance(
    checkpoint_path: Path,
    data_root: Path = Path("dataset/eeg_feature_smooth"),
    repeats: int = 5,
    batch_size: int = 16,
    normalization: str = "trial_time",
    seed: int = 42,
    device_name: str = "auto",
) -> dict:
    set_seed(seed)
    device = get_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    result = checkpoint["result"]
    subject = int(result["subject"])
    config_dict = checkpoint.get("config", {})
    top_k = int(config_dict.get("top_k", 10))
    dropout = float(config_dict.get("dropout", 0.1))

    data_config = DataConfig(data_root=data_root, normalization="trial_time" if normalization == "trial_time" else "none")
    arrays = load_seed_iv(data_config)
    train_mask = arrays.subjects != subject
    test_mask = arrays.subjects == subject
    train_x, test_x = arrays.x[train_mask].copy(), arrays.x[test_mask].copy()
    if normalization == "train_zscore":
        _, test_x = apply_train_zscore(train_x, test_x)
    test_y = arrays.y[test_mask]

    model = SOGNN(top_k=top_k, dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state"])
    base_loader = DataLoader(SeedIVDataset(test_x, test_y), batch_size=batch_size, shuffle=False)
    base_metrics = evaluate(model, base_loader, device)
    rng = np.random.default_rng(seed)
    drops = np.zeros((repeats, test_x.shape[1]), dtype=np.float32)

    for rep in range(repeats):
        for channel in range(test_x.shape[1]):
            permuted = test_x.copy()
            order = rng.permutation(permuted.shape[0])
            permuted[:, channel, :, :] = permuted[order, channel, :, :]
            loader = DataLoader(SeedIVDataset(permuted, test_y), batch_size=batch_size, shuffle=False)
            metrics = evaluate(model, loader, device)
            drops[rep, channel] = base_metrics["accuracy"] - metrics["accuracy"]

    importance = drops.mean(axis=0)
    return {
        "checkpoint": str(checkpoint_path),
        "subject": subject,
        "base_metrics": base_metrics,
        "repeats": repeats,
        "importance": importance.tolist(),
        "rank_desc": (np.argsort(-importance) + 1).tolist(),
    }


def save_importance(result: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

