from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.io import read_raster
from src.data.preprocessing import normalize_input, resize_to_target

class PrecipitationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, config: dict):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.num_input_frames = config["data"]["num_input_frames"]
        self.normalize_scale = config["data"]["normalize_scale"]
        self.target_size = config["target"]["image_size"]
        self.target_folder = config["target"]["folder"]
        self.satellite_folders = {name: sat["folder"] for name, sat in config["satellites"].items()}
        self.num_bands = {name: len(sat["bands"]) for name, sat in config["satellites"].items()}

    def __len__(self) -> int:
        return len(self.df)

    # loading one sample
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        satellite = row["satellite_target"]
        sat_dir = self.data_dir / self.satellite_folders[satellite]
        frame_shape = (self.num_bands[satellite], self.target_size, self.target_size)

        frames = []
        for fname in row["last_30_minutes_observation_filename"]:
            arr, _ = read_raster(sat_dir / fname)
            # resize to target size (41x41)
            arr = resize_to_target(arr, self.target_size)
            # normalize size
            arr = normalize_input(arr, self.normalize_scale)
            frames.append(arr)
        # Pad missing frames at the end (set black image)
        while len(frames) < self.num_input_frames:
            frames.append(np.zeros(frame_shape, dtype=np.float32))

        x = np.concatenate(frames, axis=0)  # (num_input_frames * bands, H, W)

        target_arr, _ = read_raster(self.data_dir / self.target_folder / row["gpm_imerg_filename"])
        y = target_arr.astype(np.float32)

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