import torch

from src.config import load_config
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.train import run_training

def train_groupnorm():
    """Centralized run with GroupNorm instead of BatchNorm, the prerequisite for
    federated training (see docs/learning/02_fedavg_noniid_groupnorm.md).
    Everything else matches the convlstm_unet_raw_mm_weight run (same config, seed,
    split and loss), so the two runs can be compared directly. Uses a distinct
    run_name so it can never overwrite an existing BatchNorm checkpoint."""
    cfg = load_config()
    cfg["model"]["norm"] = "group"
    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])

    run_training(cfg, train_df, val_df, "convlstm_unet_groupnorm", device)

if __name__ == "__main__":
    train_groupnorm()