from __future__ import annotations

import argparse
from pathlib import Path

from seed_iv_sognn.importance import permutation_importance, save_importance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute channel permutation importance for a trained SOGNN fold.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("dataset/eeg_feature_smooth"))
    parser.add_argument("--output", type=Path, default=Path("outputs/permutation_importance.json"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--normalization", choices=["trial_time", "train_zscore"], default="trial_time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = permutation_importance(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        repeats=args.repeats,
        batch_size=args.batch_size,
        normalization=args.normalization,
        seed=args.seed,
        device_name=args.device,
    )
    save_importance(result, args.output)
    print(f"base_accuracy={result['base_metrics']['accuracy']:.4f}")
    print("top_channels_1_based=" + ",".join(map(str, result["rank_desc"][:10])))
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()

