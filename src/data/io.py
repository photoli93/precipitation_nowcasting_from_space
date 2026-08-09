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


# 10 GOES files found (2026-08-07) with fewer than 16 bands (14, 15, or 4 instead of 16).
# No band-identity metadata (descriptions are all None) to safely tell which bands survived,
# so rather than guessing/padding, exclude the 9 CSV rows that reference them. See the
# "GOES files with missing bands" section in notebooks/00_notes.md for the investigation.
KNOWN_BAD_GOES_FILES = {
    "train_atlantic_coast_GOES_20240831_0950.tif",
    "train_atlantic_coast_GOES_20240930_1050.tif",
    "train_bahia_blanca_GOES_20250303_1920.tif",
    "train_bahia_blanca_GOES_20250318_1540.tif",
    "train_ecuador_GOES_20250303_1920.tif",
    "train_ecuador_GOES_20250318_1540.tif",
    "train_florida_GOES_20240930_1050.tif",
    "train_jamaica_GOES_20251020_1610.tif",
    "train_jamaica_GOES_20251021_1440.tif",
    "train_jamaica_GOES_20251021_1450.tif",
}


def exclude_known_bad_rows(df: pd.DataFrame) -> pd.DataFrame:
    has_bad_file = df["last_30_minutes_observation_filename"].apply(
        lambda files: any(f in KNOWN_BAD_GOES_FILES for f in files)
    )
    return df[~has_bad_file].reset_index(drop=True)

if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    path = f"{cfg['paths']['train_dir']}/goes/train_ecuador_GOES_20250404_0520.tif"
    arr, profile = read_raster(path)
    print("shape:", arr.shape, "dtype:", arr.dtype)
    print("profile keys:", list(profile.keys()))