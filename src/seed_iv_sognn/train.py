from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.utils.data import DataLoader

from .config import DataConfig
from .data import SeedIVDataset, apply_train_zscore, load_seed_iv
from .model import SOGNN


@dataclass
class TrainConfig:
    data_root: Path = Path("dataset/eeg_feature_smooth")
    output_dir: Path = Path("outputs")
    normalization: str = "trial_time"
    fold_subject: int | None = None
    epochs: int = 200
    batch_size: int = 16
    lr: float = 1e-5
    weight_decay: float = 1e-4
    dropout: float = 0.1
    top_k: int = 10
    seed: int = 42
    early_stop_auc: float = 0.99
    device: str = "auto"
    save_model: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    logits_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            logits_all.append(logits.detach().cpu().numpy())
            y_all.append(y.numpy())
    logits_np = np.concatenate(logits_all, axis=0)
    y_np = np.concatenate(y_all, axis=0)
    prob = torch.softmax(torch.from_numpy(logits_np), dim=-1).numpy()
    pred = prob.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_np, pred)),
        "macro_f1": float(f1_score(y_np, pred, average="macro")),
    }
    try:
        metrics["auc_ovr_macro"] = float(roc_auc_score(label_binarize(y_np, classes=[0, 1, 2, 3]), prob, average="macro", multi_class="ovr"))
    except ValueError:
        metrics["auc_ovr_macro"] = float("nan")
    return metrics


def train_one_fold(arrays, config: TrainConfig, subject: int, device: torch.device) -> dict:
    train_mask = arrays.subjects != subject
    test_mask = arrays.subjects == subject
    train_x, test_x = arrays.x[train_mask].copy(), arrays.x[test_mask].copy()
    train_y, test_y = arrays.y[train_mask], arrays.y[test_mask]
    if config.normalization == "train_zscore":
        train_x, test_x = apply_train_zscore(train_x, test_x)

    train_loader = DataLoader(SeedIVDataset(train_x, train_y), batch_size=config.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(SeedIVDataset(test_x, test_y), batch_size=config.batch_size, shuffle=False)
    model = SOGNN(top_k=config.top_k, dropout=config.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_metrics: dict[str, float] = {"accuracy": 0.0, "macro_f1": 0.0, "auc_ovr_macro": float("nan")}
    stopped_epoch = config.epochs
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses: list[float] = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        train_metrics = evaluate(model, train_loader, device)
        test_metrics = evaluate(model, test_loader, device)
        if test_metrics["accuracy"] >= best_metrics["accuracy"]:
            best_metrics = test_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if train_metrics["auc_ovr_macro"] >= config.early_stop_auc:
            stopped_epoch = epoch
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    result = {
        "subject": int(subject),
        "stopped_epoch": int(stopped_epoch),
        "n_train": int(train_y.shape[0]),
        "n_test": int(test_y.shape[0]),
        **best_metrics,
    }
    if config.save_model:
        fold_dir = config.output_dir / f"seed_{config.seed}" / f"subject_{subject:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": asdict(config),
                "result": result,
                "test_indices": np.flatnonzero(test_mask).tolist(),
            },
            fold_dir / "model.pt",
        )
    return result


def run_loso(config: TrainConfig) -> dict:
    set_seed(config.seed)
    device = get_device(config.device)
    data_config = DataConfig(data_root=config.data_root, normalization="trial_time" if config.normalization == "trial_time" else "none")
    arrays = load_seed_iv(data_config)
    subjects = sorted(np.unique(arrays.subjects).tolist())
    if config.fold_subject is not None:
        subjects = [config.fold_subject]
    config.output_dir.mkdir(parents=True, exist_ok=True)

    results = [train_one_fold(arrays, config, subject, device) for subject in subjects]
    summary = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
        "device": str(device),
        "folds": results,
        "mean_accuracy": float(np.mean([r["accuracy"] for r in results])),
        "std_accuracy": float(np.std([r["accuracy"] for r in results])),
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in results])),
    }
    out_path = config.output_dir / f"loso_seed_{config.seed}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

