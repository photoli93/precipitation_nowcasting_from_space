"""Local-only baselines: one GroupNorm model per satellite, trained only on that
satellite's training rows and validated on that satellite's validation locations.
This is what each data owner reaches on its own without federating - the
reference the federated runs must beat to be worth it for every client.

    python -m src.federated.train_local_only                 # the 3 satellites, one after the other
    python -m src.federated.train_local_only --satellite goes
"""
import argparse

import torch

from src.config import load_config
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.federated.partition import CLIENT_SATELLITES, partition_by_satellite
from src.train import run_training


def train_local_only(satellites: list[str]) -> dict[str, float]:
    cfg = load_config()
    cfg["model"]["norm"] = "group"  # same architecture as the federated and GroupNorm centralized runs
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])
    train_parts, val_parts = partition_by_satellite(train_df), partition_by_satellite(val_df)

    best = {}
    for satellite in satellites:
        torch.manual_seed(cfg["seed"])
        print(f"=== local-only {satellite}: {len(train_parts[satellite])} train rows, "
              f"{len(val_parts[satellite])} val rows ===")
        result = run_training(cfg, train_parts[satellite], val_parts[satellite], f"local_only_{satellite}", device)
        best[satellite] = result["best_val_rmse"]

    for satellite, rmse in best.items():
        print(f"local_only_{satellite}: best val_rmse (smoothed, own validation locations) = {rmse:.4f}")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--satellite", choices=CLIENT_SATELLITES, help="train only this client (default: all 3)")
    args = parser.parse_args()
    train_local_only([args.satellite] if args.satellite else CLIENT_SATELLITES)