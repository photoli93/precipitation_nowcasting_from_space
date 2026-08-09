import shutil
import zipfile
from pathlib import Path

import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import load_annotations
from src.train import build_model

def write_prediction_tif(path: Path, arr) -> None:
    # matches the official sample submission format: single-band float32,
    # no CRS, no nodata (verified against sample_submission's shipped .tif files)
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="float32"
    ) as dst:
        dst.write(arr, 1)

def generate_submission():
    cfg = load_config()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    eval_dir = Path(cfg["paths"]["eval_dir"])
    eval_csv_path = eval_dir / cfg["paths"]["eval_csv"]
    eval_df = load_annotations(eval_csv_path)

    eval_ds = PrecipitationDataset(eval_df, eval_dir, cfg, has_target=False)
    eval_loader = DataLoader(
        eval_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
    )

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{cfg['model']['name']}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    submission_dir = Path(cfg["paths"]["predictions_dir"]) / "submission"
    test_files_dir = submission_dir / "test_files"
    test_files_dir.mkdir(parents=True, exist_ok=True)

    row_offset = 0
    with torch.no_grad():
        for x, _ in tqdm(eval_loader, desc="generate submission"):
            x = x.to(device)
            pred = model(x)
            # invert the log1p training target back to physical mm/hr; predictions
            # can't be negative rain, so clamp before expm1 (same as val_rmse reporting)
            pred_mm = torch.expm1(pred.clamp(min=0)).cpu().numpy()

            batch_size = pred_mm.shape[0]
            batch_filenames = eval_df["gpm_imerg_filename"].iloc[row_offset : row_offset + batch_size]
            for arr, fname in zip(pred_mm, batch_filenames):
                write_prediction_tif(test_files_dir / fname, arr[0])
            row_offset += batch_size

    shutil.copy(eval_csv_path, submission_dir / "evaluation_target.csv")

    zip_path = Path(cfg["paths"]["predictions_dir"]) / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(submission_dir / "evaluation_target.csv", "evaluation_target.csv")
        for tif_path in test_files_dir.iterdir():
            zf.write(tif_path, f"test_files/{tif_path.name}")

    print(f"submission written: {zip_path} ({row_offset} predictions)")

if __name__ == "__main__":
    generate_submission()