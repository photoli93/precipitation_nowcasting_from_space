import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.threshold_metrics import THRESHOLDS_MM, accumulate_counts, scores_from_counts
from src.train import build_model

def run_threshold_metrics_kfold():
    """Per-fold POD/FAR/CSI, evaluating each fold's own checkpoint (from
    train_kfold.py) against that fold's own held-out locations - unlike
    threshold_metrics.py, which always evaluates against the fixed 7-location
    val split. GroupKFold is deterministic (no shuffling, no seed) given the
    same df order and n_splits, so re-running it here reproduces the exact
    same fold assignments train_kfold.py used, without needing to save them."""
    cfg = load_config()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    locations = df["name_location"].values

    n_folds = cfg["kfold"]["n_folds"]
    gkf = GroupKFold(n_splits=n_folds)
    splits = list(gkf.split(df, groups=locations))

    fold_scores = []  # list of {threshold: {pod, far, csi, ...}} dicts, one per fold
    for fold_idx, (_, val_idx) in enumerate(splits):
        val_df = df.iloc[val_idx].reset_index(drop=True)
        val_locations = sorted(set(locations[val_idx]))
        run_name = f"{cfg['model']['name']}_fold{fold_idx + 1}"

        model = build_model(cfg).to(device)
        checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{run_name}_best.pt"
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()

        val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)
        val_loader = DataLoader(
            val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
        )
        counts = accumulate_counts(model, val_loader, device)
        scores = scores_from_counts(counts)
        fold_scores.append(scores)

        print(f"fold {fold_idx + 1}/{n_folds} - val_locations={val_locations}")
        for t in THRESHOLDS_MM:
            s = scores[t]
            print(f"    >={t}mm/hr: pod={s['pod']:.3f}  far={s['far']:.3f}  csi={s['csi']:.3f}  n_events={s['num_positive_events']}")

    # mean +/- std across folds per threshold per metric - NaN-aware (a fold with
    # zero threshold-crossing events, like a dry-location-heavy fold, contributes
    # no information to that threshold's average rather than corrupting it)
    summary = {}
    print(f"\n{'=' * 50}\nk-fold threshold-metrics summary  model={cfg['model']['name']}  n_folds={n_folds}")
    for t in THRESHOLDS_MM:
        summary[str(t)] = {}
        for key in ["pod", "far", "csi"]:
            values = [fold_scores[i][t][key] for i in range(n_folds)]
            mean = float(np.nanmean(values))
            std = float(np.nanstd(values))
            summary[str(t)][key] = {"mean": mean, "std": std, "per_fold": values}
            print(f"  >={t}mm/hr  {key.upper()}: mean={mean:.3f}  std={std:.3f}  per_fold={[f'{v:.3f}' for v in values]}")

    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{cfg['model']['name']}_kfold_threshold_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"thresholds_mm": THRESHOLDS_MM, "n_folds": n_folds, "summary": summary}, f, indent=2)
    print(f"\nsummary saved to {summary_path}")

if __name__ == "__main__":
    run_threshold_metrics_kfold()