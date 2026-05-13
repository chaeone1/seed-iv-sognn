from __future__ import annotations

import argparse
from pathlib import Path

from seed_iv_sognn.train import TrainConfig, run_loso


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SOGNN on SEED-IV with LOSO evaluation.")
    parser.add_argument("--data-root", type=Path, default=Path("dataset/eeg_feature_smooth"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--normalization", choices=["trial_time", "train_zscore"], default="trial_time")
    parser.add_argument("--fold-subject", type=int, default=None, help="Run only one held-out subject for a quick check.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop-auc", type=float, default=0.99)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-save-model", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_loso(
        TrainConfig(
            data_root=args.data_root,
            output_dir=args.output_dir,
            normalization=args.normalization,
            fold_subject=args.fold_subject,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            top_k=args.top_k,
            seed=args.seed,
            early_stop_auc=args.early_stop_auc,
            device=args.device,
            save_model=not args.no_save_model,
        )
    )
    print(f"device={summary['device']}")
    print(f"mean_accuracy={summary['mean_accuracy']:.4f} std={summary['std_accuracy']:.4f}")
    print(f"mean_macro_f1={summary['mean_macro_f1']:.4f}")


if __name__ == "__main__":
    main()

