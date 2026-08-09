import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from src.config import load_config
from src.data.io import exclude_known_bad_rows, load_annotations
from src.train import run_training

def train_kfold():
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    df = exclude_known_bad_rows(df)
    locations = df["name_location"].values

    n_folds = cfg["kfold"]["n_folds"]
    gkf = GroupKFold(n_splits=n_folds)
    splits = list(gkf.split(df, groups=locations))

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        val_locations = sorted(set(locations[val_idx]))
        print(f"\nfold {fold_idx + 1}/{n_folds} - val locations: {val_locations}")

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        run_name = f"{cfg['model']['name']}_fold{fold_idx + 1}"

        result = run_training(cfg, train_df, val_df, run_name, device)
        fold_results.append(
            {"fold": fold_idx + 1, "val_locations": val_locations, "best_val_rmse": result["best_val_rmse"]}
        )

    val_rmses = [r["best_val_rmse"] for r in fold_results]
    mean_rmse = float(np.mean(val_rmses))
    std_rmse = float(np.std(val_rmses))

    print(f"\n{'=' * 50}")
    print(f"k-fold summary  model={cfg['model']['name']}  n_folds={n_folds}")
    for r in fold_results:
        print(f"  fold {r['fold']}: best_val_rmse={r['best_val_rmse']:.4f}  locations={r['val_locations']}")
    print(f"  mean +/- std: {mean_rmse:.4f} +/- {std_rmse:.4f}")

    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{cfg['model']['name']}_kfold_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {"model": cfg["model"]["name"], "n_folds": n_folds, "mean_val_rmse": mean_rmse,
             "std_val_rmse": std_rmse, "folds": fold_results},
            f, indent=2, default=str,
        )
    print(f"summary saved to {summary_path}")

if __name__ == "__main__":
    train_kfold()