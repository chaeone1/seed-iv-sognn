from __future__ import annotations

import argparse
from pathlib import Path

from seed_iv_sognn.ablation import evaluate_channel_spec, save_ablation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained SOGNN fold with only selected channels kept.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--channels", required=True, help="Preset name, 1-based indices, or channel names. Presets: 10-20, emotiv14, muse4.")
    parser.add_argument("--data-root", type=Path, default=Path("dataset/eeg_feature_smooth"))
    parser.add_argument("--channel-order", type=Path, default=Path("dataset/Channel Order.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("outputs/channel_eval.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--normalization", choices=["trial_time", "train_zscore"], default="trial_time")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_channel_spec(
        checkpoint_path=args.checkpoint,
        channel_spec=args.channels,
        data_root=args.data_root,
        channel_order=args.channel_order,
        batch_size=args.batch_size,
        normalization=args.normalization,
        device_name=args.device,
    )
    save_ablation(result, args.output)
    print(f"subject={result['subject']} n_channels={result['n_channels']}")
    print(f"accuracy={result['metrics']['accuracy']:.4f} macro_f1={result['metrics']['macro_f1']:.4f}")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
