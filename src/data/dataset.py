import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.band_alignment import BAND_ALIGNMENT
from src.data.io import read_raster
from src.data.preprocessing import resize_to_target, standardize_input

class PrecipitationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, config: dict, has_target: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.num_input_frames = config["data"]["num_input_frames"]
        self.target_size = config["target"]["image_size"]
        self.target_folder = config["target"]["folder"]
        # the real evaluation set ships no gpm_imerg files (that's what's being
        # scored) - has_target=False skips reading them for pure-inference use
        self.has_target = has_target
        self.satellite_folders = {name: sat["folder"] for name, sat in config["satellites"].items()}
        self.num_bands = {name: len(sat["bands"]) for name, sat in config["satellites"].items()}

        norm_stats_path = Path(config["paths"]["processed_dir"]) / "norm_stats.json"
        with open(norm_stats_path) as f:
            raw_norm_stats = json.load(f)
        # norm stats were computed in each satellite's native band order; reorder
        # them with the same permutation applied to the data (see band_alignment.py)
        # so a given standardized channel always corresponds to the right stats.
        self.norm_stats = {
            satellite: {
                "mean": [stats["mean"][i] for i in BAND_ALIGNMENT[satellite]],
                "std": [stats["std"][i] for i in BAND_ALIGNMENT[satellite]],
            }
            for satellite, stats in raw_norm_stats.items()
        }

    def __len__(self) -> int:
        return len(self.df)

    # loading one sample
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        satellite = row["satellite_target"]
        sat_dir = self.data_dir / self.satellite_folders[satellite]
        frame_shape = (self.num_bands[satellite], self.target_size, self.target_size)

        stats = self.norm_stats[satellite]
        alignment = BAND_ALIGNMENT[satellite]
        frames = []
        for fname in row["last_30_minutes_observation_filename"]:
            arr, _ = read_raster(sat_dir / fname)
            # a handful of raw files ship fewer than the expected 16 bands (the
            # training rows that reference these are excluded via
            # exclude_known_bad_rows, but eval rows can't be skipped - every row
            # needs a prediction - so pad missing trailing bands with zeros instead
            if arr.shape[0] < self.num_bands[satellite]:
                missing = self.num_bands[satellite] - arr.shape[0]
                pad = np.zeros((missing, arr.shape[1], arr.shape[2]), dtype=arr.dtype)
                arr = np.concatenate([arr, pad], axis=0)
            # reorder this satellite's native bands into the shared canonical
            # wavelength order (see src/data/band_alignment.py), so channel k means
            # the same physical band regardless of which satellite produced the sample
            arr = arr[alignment]
            # resize to target size (41x41)
            arr = resize_to_target(arr, self.target_size)
            # per-band z-score (see src/compute_norm_stats.py); a missing frame's
            # padding below is left at 0, i.e. "the per-band average" in this space
            arr = standardize_input(arr, stats["mean"], stats["std"])
            frames.append(arr)
        # Pad missing frames at the end
        while len(frames) < self.num_input_frames:
            frames.append(np.zeros(frame_shape, dtype=np.float32))

        x = np.concatenate(frames, axis=0)  # (num_input_frames * bands, H, W)

        if self.has_target:
            target_arr, _ = read_raster(self.data_dir / self.target_folder / row["gpm_imerg_filename"])
            # precipitation is heavily right-skewed (few extreme-rain pixels dominate squared
            # error); log1p compresses the tail so training is less dominated by rare spikes.
            # Predictions must be inverse-transformed (expm1) before reporting real-unit RMSE.
            y = np.log1p(target_arr.astype(np.float32))
        else:
            y = np.zeros((1, self.target_size, self.target_size), dtype=np.float32)

        return torch.from_numpy(x), torch.from_numpy(y)


if __name__ == "__main__":
    from src.config import load_config
    from src.data.io import load_annotations

    cfg = load_config()
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    ds = PrecipitationDataset(df, cfg["paths"]["train_dir"], cfg)
    x, y = ds[0]
    print("dataset length:", len(ds))
    print("x shape/dtype:", x.shape, x.dtype)
    print("y shape/dtype:", y.shape, y.dtype)