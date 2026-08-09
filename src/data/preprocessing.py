import numpy as np
import torch
import torch.nn.functional as F

def standardize_input(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    # per-channel z-score using stats precomputed over the training set (see
    # src/compute_norm_stats.py) - each band gets its own mean/std since visible
    # reflectance and IR brightness-temperature bands have very different distributions
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    return (arr.astype(np.float32) - mean) / std

def resize_to_target(arr: np.ndarray, target_size: int) -> np.ndarray:
    # Samples from each satellite have different native grid, allow to stack together
    tensor = torch.from_numpy(arr).float().unsqueeze(0)  # (1, C, H, W)
    resized = F.interpolate(tensor, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return resized.squeeze(0).numpy()


if __name__ == "__main__":
    import json

    from src.config import load_config
    from src.data.io import read_raster

    cfg = load_config()
    path = f"{cfg['paths']['train_dir']}/goes/train_ecuador_GOES_20250404_0520.tif"
    arr, _ = read_raster(path)
    resized = resize_to_target(arr, cfg["target"]["image_size"])

    with open(f"{cfg['paths']['processed_dir']}/norm_stats.json") as f:
        stats = json.load(f)["goes"]
    standardized = standardize_input(resized, stats["mean"], stats["std"])
    print("original:", arr.shape, arr.dtype)
    print("resized:", resized.shape, resized.dtype)
    print("standardized mean/std:", standardized.mean(), standardized.std())