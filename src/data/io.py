import ast
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

def read_raster(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read()  # (bands, H, W)
        profile = src.profile
    return arr, profile

def load_annotations(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["last_30_minutes_observation_filename"] = df["last_30_minutes_observation_filename"].apply(ast.literal_eval)
    return df

if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    path = f"{cfg['paths']['train_dir']}/goes/train_ecuador_GOES_20250404_0520.tif"
    arr, profile = read_raster(path)
    print("shape:", arr.shape, "dtype:", arr.dtype)
    print("profile keys:", list(profile.keys()))