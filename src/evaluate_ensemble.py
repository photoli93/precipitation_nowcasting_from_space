from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.models.convlstm import ConvLSTMUNet
from src.models.unet import UNet

def evaluate_ensemble():
    cfg = load_config()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])
    val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
    )

    unet = UNet(
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        base_filters=cfg["model"]["base_filters"],
        depth=cfg["model"]["depth"],
    ).to(device)
    unet.load_state_dict(torch.load(Path(cfg["paths"]["models_dir"]) / "unet_best.pt", map_location=device))
    unet.eval()

    convlstm_unet = ConvLSTMUNet(
        num_frames=cfg["data"]["num_input_frames"],
        bands_per_frame=cfg["model"]["in_channels"] // cfg["data"]["num_input_frames"],
        hidden_channels=cfg["model"]["hidden_channels"],
        out_channels=cfg["model"]["out_channels"],
        base_filters=cfg["model"]["base_filters"],
        depth=cfg["model"]["depth"],
    ).to(device)
    convlstm_unet.load_state_dict(
        torch.load(Path(cfg["paths"]["models_dir"]) / "convlstm_unet_best.pt", map_location=device)
    )
    convlstm_unet.eval()

    # accumulate squared error separately for each model and for their averaged
    # ensemble, all on the exact same batches, for a direct apples-to-apples read
    sq_err = {"unet": 0.0, "convlstm_unet": 0.0, "ensemble": 0.0}
    element_count = 0

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="evaluate ensemble"):
            x, y = x.to(device), y.to(device)
            target_mm = torch.expm1(y)

            pred_unet_mm = torch.expm1(unet(x).clamp(min=0))
            pred_convlstm_mm = torch.expm1(convlstm_unet(x).clamp(min=0))
            # average in physical mm space, not log1p space - that's the space RMSE is scored in
            pred_ensemble_mm = (pred_unet_mm + pred_convlstm_mm) / 2

            sq_err["unet"] += ((pred_unet_mm - target_mm) ** 2).sum().item()
            sq_err["convlstm_unet"] += ((pred_convlstm_mm - target_mm) ** 2).sum().item()
            sq_err["ensemble"] += ((pred_ensemble_mm - target_mm) ** 2).sum().item()
            element_count += y.numel()

    print()
    for name, se in sq_err.items():
        rmse = (se / element_count) ** 0.5
        print(f"{name}: val_rmse = {rmse:.4f}")

if __name__ == "__main__":
    evaluate_ensemble()