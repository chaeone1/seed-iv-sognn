from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from seed_iv_sognn.ablation import evaluate_channel_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate all LOSO fold checkpoints on montage presets.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/seed_42"))
    parser.add_argument("--data-root", type=Path, default=Path("dataset/eeg_feature_smooth"))
    parser.add_argument("--output", type=Path, default=Path("outputs/montage_summary_seed_42.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--normalization", choices=["trial_time", "train_zscore"], default="trial_time")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | list[float]]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "per_subject": values,
    }


def main() -> None:
    args = parse_args()
    presets = {
        "full_62": ",".join(str(i) for i in range(1, 63)),
        "standard_10_20_19": "10-20",
        "emotiv14": "emotiv14",
        "muse4": "muse4",
    }
    per_preset: dict[str, list[float]] = {name: [] for name in presets}
    rows = []

    for subject in range(1, 16):
        ckpt = args.checkpoint_dir / f"subject_{subject:02d}" / "model.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        for preset_name, channel_spec in presets.items():
            result = evaluate_channel_spec(
                checkpoint_path=ckpt,
                channel_spec=channel_spec,
                data_root=args.data_root,
                batch_size=args.batch_size,
                normalization=args.normalization,
                device_name=args.device,
            )
            acc = float(result["metrics"]["accuracy"])
            macro_f1 = float(result["metrics"]["macro_f1"])
            per_preset[preset_name].append(acc)
            rows.append({
                "subject": subject,
                "preset": preset_name,
                "n_channels": result["n_channels"],
                "accuracy": acc,
                "macro_f1": macro_f1,
            })
            print(f"S{subject:02d} {preset_name:17s} acc={acc:.4f} macro_f1={macro_f1:.4f}")

    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "rows": rows,
        "summary": {name: summarize(values) for name, values in per_preset.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nMontage summary")
    for name, stats in summary["summary"].items():
        print(f"{name:17s} mean={stats['mean']:.4f} std={stats['std']:.4f}")
    print(f"\nsaved={args.output}")


if __name__ == "__main__":
    main()
