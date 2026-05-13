from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from seed_iv_sognn.channels import load_channel_names
from seed_iv_sognn.importance import permutation_importance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute permutation importance for all LOSO fold checkpoints.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/seed_42"))
    parser.add_argument("--data-root", type=Path, default=Path("dataset/eeg_feature_smooth"))
    parser.add_argument("--channel-order", type=Path, default=Path("dataset/Channel Order.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("outputs/pi_summary_seed_42.json"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--normalization", choices=["trial_time", "train_zscore"], default="trial_time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    channel_names = load_channel_names(args.channel_order)
    rows = []
    importances = []
    base_accs = []

    for subject in range(1, 16):
        ckpt = args.checkpoint_dir / f"subject_{subject:02d}" / "model.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        result = permutation_importance(
            checkpoint_path=ckpt,
            data_root=args.data_root,
            repeats=args.repeats,
            batch_size=args.batch_size,
            normalization=args.normalization,
            seed=args.seed + subject,
            device_name=args.device,
        )
        imp = np.asarray(result["importance"], dtype=float)
        importances.append(imp)
        base_acc = float(result["base_metrics"]["accuracy"])
        base_accs.append(base_acc)
        top10 = [channel_names[i - 1] for i in result["rank_desc"][:10]]
        print(f"S{subject:02d} base_acc={base_acc:.4f} top10={top10}")
        rows.append({
            "subject": subject,
            "base_metrics": result["base_metrics"],
            "importance": result["importance"],
            "rank_desc_1_based": result["rank_desc"],
            "top10_names": top10,
        })

    imp_matrix = np.stack(importances, axis=0)
    mean_imp = imp_matrix.mean(axis=0)
    std_imp = imp_matrix.std(axis=0)
    rank = np.argsort(-mean_imp)
    ranking = [
        {
            "rank": int(pos + 1),
            "channel_index_1_based": int(ch + 1),
            "channel_name": channel_names[ch],
            "mean_importance": float(mean_imp[ch]),
            "std_importance": float(std_imp[ch]),
        }
        for pos, ch in enumerate(rank)
    ]
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "repeats": args.repeats,
        "base_accuracy_mean": float(np.mean(base_accs)),
        "base_accuracy_std": float(np.std(base_accs)),
        "rows": rows,
        "mean_importance": mean_imp.tolist(),
        "std_importance": std_imp.tolist(),
        "ranking": ranking,
        "top10": ranking[:10],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nGrand PI summary")
    print(f"base_accuracy_mean={summary['base_accuracy_mean']:.4f} std={summary['base_accuracy_std']:.4f}")
    for item in ranking[:10]:
        print(
            f"{item['rank']:02d}. {item['channel_name']:>4s} "
            f"idx={item['channel_index_1_based']:02d} "
            f"mean_drop={item['mean_importance']:.4f} "
            f"std={item['std_importance']:.4f}"
        )
    print(f"\nsaved={args.output}")


if __name__ == "__main__":
    main()
