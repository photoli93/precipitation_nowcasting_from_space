import numpy as np
import torch
import torch.nn.functional as F

def normalize_input(arr: np.ndarray, scale: float = 255.0) -> np.ndarray:
    return arr.astype(np.float32) / scale

def resize_to_target(arr: np.ndarray, target_size: int) -> np.ndarray:
    # Samples from each satellite have different native grid, allow to stack together
    tensor = torch.from_numpy(arr).float().unsqueeze(0)  # (1, C, H, W)
    resized = F.interpolate(tensor, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return resized.squeeze(0).numpy()


if __name__ == "__main__":
    from src.config import load_config
    from src.data.io import read_raster

    cfg = load_config()
    path = f"{cfg['paths']['train_dir']}/goes/train_ecuador_GOES_20250404_0520.tif"
    arr, _ = read_raster(path)
    resized = resize_to_target(arr, cfg["target"]["image_size"])
    normalized = normalize_input(resized, cfg["data"]["normalize_scale"])
    print("original:", arr.shape, arr.dtype)
    print("resized:", resized.shape, resized.dtype)
    print("normalized min/max:", normalized.min(), normalized.max())