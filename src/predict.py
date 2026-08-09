from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.models.unet import UNet


def predict():
    cfg = load_config()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    df = exclude_known_bad_rows(df)
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])

    val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
    )

    model = UNet(
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        base_filters=cfg["model"]["base_filters"],
        depth=cfg["model"]["depth"],
    ).to(device)

    checkpoint_path = Path(cfg["paths"]["models_dir"]) / "unet_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    all_preds = []
    all_targets = []
    squared_error_sum = 0.0
    element_count = 0

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="predict [val]"):
            x, y = x.to(device), y.to(device)
            pred = model(x)
            squared_error_sum += ((pred - y) ** 2).sum().item()
            element_count += y.numel()
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    val_rmse = (squared_error_sum / element_count) ** 0.5
    print(f"val_rmse (reproducibility check): {val_rmse:.4f}")

    predictions_dir = Path(cfg["paths"]["predictions_dir"])
    predictions_dir.mkdir(parents=True, exist_ok=True)
    preds_array = np.concatenate(all_preds, axis=0)
    targets_array = np.concatenate(all_targets, axis=0)
    np.save(predictions_dir / "val_predictions.npy", preds_array)
    np.save(predictions_dir / "val_targets.npy", targets_array)
    print(f"saved {preds_array.shape[0]} predictions to {predictions_dir}")


if __name__ == "__main__":
    predict()