# SEED-IV SOGNN

This workspace contains a clean implementation of a SEED-IV EEG emotion recognition pipeline:

- loads SEED-IV `eeg_feature_smooth` MATLAB files
- uses `de_LDS1` ... `de_LDS24` trial features
- converts each trial to `(62 electrodes, 5 bands, 64 time frames)`
- trains a SOGNN-style model with LOSO cross-validation
- supports channel permutation importance for electrode ablation

## Quick Checks

```bash
PYTHONPATH=src python3 scripts/train_loso.py --fold-subject 1 --epochs 2 --no-save-model
```

## Full LOSO Training

```bash
PYTHONPATH=src python3 scripts/train_loso.py --epochs 200 --seed 42
```

Results are written to `outputs/loso_seed_42.json`; fold checkpoints are written under `outputs/seed_42/`.

## Permutation Importance

```bash
PYTHONPATH=src python3 scripts/permutation_importance.py outputs/seed_42/subject_01/model.pt --output outputs/pi_subject_01.json
```

Channel ranks in the output are 1-based indices following the original SEED-IV channel order.

To compute PI across all 15 LOSO fold checkpoints and get a grand-average ranking:

```bash
PYTHONPATH=src python3 scripts/permutation_importance_all.py --checkpoint-dir outputs/seed_42 --output outputs/pi_summary_seed_42.json --repeats 5
```

## Channel Subset Evaluation

```bash
PYTHONPATH=src python3 scripts/evaluate_channels.py outputs/seed_42/subject_01/model.pt --channels 10-20 --output outputs/subject_01_10_20.json
PYTHONPATH=src python3 scripts/evaluate_channels.py outputs/seed_42/subject_01/model.pt --channels FPZ,T7,FT7,CP1,CP2 --output outputs/subject_01_selected.json
```

The evaluator masks channels not in the selected subset with zeros. With the default `trial_time` normalization, zero corresponds to the per-trial mean feature value before padding.

To evaluate the common montage presets across all 15 LOSO fold checkpoints:

```bash
PYTHONPATH=src python3 scripts/evaluate_all_montages.py --checkpoint-dir outputs/seed_42 --output outputs/montage_summary_seed_42.json
```
