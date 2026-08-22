import torch

from src.config import load_config
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.train import run_training

def train_loss_fix_ablation():
    """One-off run testing the raw-mm-space weighted_mse_loss fix (see
    notebooks/00_project_history_strategy.md, Round 14 open item 2 / Round 16).
    Uses a distinct run_name so this can never overwrite models/convlstm_unet_best.pt -
    the checkpoint used for the leaderboard submission and every audit result so far
    (see Round 11's near-miss for why this matters)."""
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])

    run_training(cfg, train_df, val_df, "convlstm_unet_raw_mm_weight", device)

if __name__ == "__main__":
    train_loss_fix_ablation()