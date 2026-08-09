import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data.io import exclude_known_bad_rows, load_annotations, read_raster
from src.data.preprocessing import resize_to_target
from src.data.split import split_by_location

class WelfordAccumulator:
    """Streaming per-channel mean/variance (Chan et al. parallel formulation of Welford's
    algorithm), so we never need to hold the whole training set in memory to compute stats."""

    def __init__(self, num_channels: int):
        self.n = np.zeros(num_channels)
        self.mean = np.zeros(num_channels)
        self.m2 = np.zeros(num_channels)

    def update(self, arr: np.ndarray) -> None:
        # arr: (C, H, W); treat each channel's H*W pixels as one batch to merge in
        pixels = arr.reshape(arr.shape[0], -1).astype(np.float64)
        batch_n = pixels.shape[1]
        batch_mean = pixels.mean(axis=1)
        batch_m2 = ((pixels - batch_mean[:, None]) ** 2).sum(axis=1)

        delta = batch_mean - self.mean
        total_n = self.n + batch_n
        self.mean = self.mean + delta * (batch_n / total_n)
        self.m2 = self.m2 + batch_m2 + delta**2 * (self.n * batch_n / total_n)
        self.n = total_n

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        variance = self.m2 / self.n
        return self.mean, np.sqrt(variance)

def compute_norm_stats(cfg: dict) -> dict:
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    df = exclude_known_bad_rows(df)
    train_df, _ = split_by_location(df, cfg["split"]["val_locations"])
    train_dir = Path(cfg["paths"]["train_dir"])
    target_size = cfg["target"]["image_size"]

    stats = {}
    for satellite, sat_cfg in cfg["satellites"].items():
        sat_rows = train_df[train_df["satellite_target"] == satellite]
        if len(sat_rows) == 0:
            continue

        # frame filenames repeat across rows (sliding 30-minute window), so
        # dedupe to avoid reading + accumulating the same raster multiple times
        unique_files = set()
        for files in sat_rows["last_30_minutes_observation_filename"]:
            unique_files.update(files)

        num_bands = len(sat_cfg["bands"])
        accumulator = WelfordAccumulator(num_bands)
        sat_dir = train_dir / sat_cfg["folder"]
        for fname in unique_files:
            arr, _ = read_raster(sat_dir / fname)
            arr = resize_to_target(arr, target_size)
            accumulator.update(arr)

        mean, std = accumulator.finalize()
        stats[satellite] = {"mean": mean.tolist(), "std": std.tolist()}
        print(f"{satellite}: {len(unique_files)} unique frames, {int(accumulator.n[0])} pixels/channel")

    return stats

if __name__ == "__main__":
    cfg = load_config()
    stats = compute_norm_stats(cfg)

    out_path = Path(cfg["paths"]["processed_dir"]) / "norm_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"norm stats saved to {out_path}")