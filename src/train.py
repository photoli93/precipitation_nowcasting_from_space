from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.losses import mse_loss, weighted_mse_loss
from src.models.convlstm import ConvLSTMUNet
from src.models.unet import UNet

def build_loss_fn(cfg: dict):
    if cfg["train"]["loss"] == "weighted_mse":
        return weighted_mse_loss
    elif cfg["train"]["loss"] == "mse":
        return mse_loss
    raise ValueError(f"unknown loss: {cfg['train']['loss']}")

def build_model(cfg: dict) -> torch.nn.Module:
    if cfg["model"]["name"] == "unet":
        return UNet(
            in_channels=cfg["model"]["in_channels"],
            out_channels=cfg["model"]["out_channels"],
            base_filters=cfg["model"]["base_filters"],
            depth=cfg["model"]["depth"],
            dropout_rate=cfg["model"]["dropout_rate"],
            norm=cfg["model"].get("norm", "batch"),
            norm_groups=cfg["model"].get("norm_groups", 8),
        )
    elif cfg["model"]["name"] == "convlstm_unet":
        return ConvLSTMUNet(
            num_frames=cfg["data"]["num_input_frames"],
            bands_per_frame=cfg["model"]["in_channels"] // cfg["data"]["num_input_frames"],
            hidden_channels=cfg["model"]["hidden_channels"],
            out_channels=cfg["model"]["out_channels"],
            base_filters=cfg["model"]["base_filters"],
            depth=cfg["model"]["depth"],
            dropout_rate=cfg["model"]["dropout_rate"],
            norm=cfg["model"].get("norm", "batch"),
            norm_groups=cfg["model"].get("norm_groups", 8),
        )
    raise ValueError(f"unknown model name: {cfg['model']['name']}")

def norm_from_state_dict(state_dict: dict) -> str:
    """Which normalization a checkpoint was trained with: only BatchNorm stores
    running statistics. Lets evaluation scripts load BatchNorm (centralized) and
    GroupNorm (federated) checkpoints without a config change."""
    return "batch" if any(key.endswith("running_mean") for key in state_dict) else "group"

def run_training(cfg: dict, train_df, val_df, run_name: str, device: torch.device) -> dict:
    """Trains one model on a given train/val split, identified by run_name (used for
    checkpoint/figure filenames and log prefixes). Shared by both the single-split
    train() below and src/train_kfold.py, which calls this once per fold."""
    train_ds = PrecipitationDataset(train_df, cfg["paths"]["train_dir"], cfg)
    val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"]
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
    )

    model = build_model(cfg).to(device)
    loss_fn = build_loss_fn(cfg)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    # Adam adapts per-parameter step sizes but never shrinks the base lr on its own;
    # this scheduler halves it once val_rmse stalls, independent of Adam's internal adaptation.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg["train"]["lr_scheduler_factor"], patience=cfg["train"]["lr_scheduler_patience"]
    )

    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / f"{run_name}_best.pt"

    best_val_rmse = float("inf")
    epochs_without_improvement = 0
    train_rmse_history = []
    val_rmse_history = []

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        train_squared_error_sum = 0.0
        train_element_count = 0
        train_bar = tqdm(train_loader, desc=f"{run_name} epoch {epoch + 1}/{cfg['train']['epochs']} [train]")
        for x, y in train_bar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()                   # reset gradients to 0
            pred = model(x)                         # forward action (builds computation graph, tracking)
            loss = loss_fn(pred, y)                 # actual training objective (cfg["train"]["loss"])
            loss.backward()                         # back propagation (gradients calculation)
            # the (1+target) loss weight is unbounded, so a batch with an extreme-rain
            # pixel can produce a very large gradient; clip to keep updates stable
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip_norm"])
            optimizer.step()                        # update weights and biases
            # train_rmse is reported in physical precip units (mm), not the log1p space
            # the model/loss operate in, so it stays comparable to val_rmse, the real eval
            # metric, and past runs. Predictions can't go below 0mm, so clamp before expm1.
            with torch.no_grad():
                batch_squared_error = (
                    (torch.expm1(pred.clamp(min=0)) - torch.expm1(y)) ** 2
                ).sum().item()
            train_squared_error_sum += batch_squared_error
            train_element_count += y.numel()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        val_squared_error_sum = 0.0
        val_element_count = 0
        val_bar = tqdm(val_loader, desc=f"{run_name} epoch {epoch + 1}/{cfg['train']['epochs']} [val]")
        with torch.no_grad():
            for x, y in val_bar:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                batch_squared_error = (
                    (torch.expm1(pred.clamp(min=0)) - torch.expm1(y)) ** 2
                ).sum().item()
                val_squared_error_sum += batch_squared_error
                val_element_count += y.numel()
                val_bar.set_postfix(rmse=f"{(batch_squared_error / y.numel()) ** 0.5:.4f}")

        train_rmse = (train_squared_error_sum / train_element_count) ** 0.5
        val_rmse = (val_squared_error_sum / val_element_count) ** 0.5
        train_rmse_history.append(train_rmse)
        val_rmse_history.append(val_rmse)
        current_lr = optimizer.param_groups[0]["lr"]
        # the 7-location val split makes any single epoch's val_rmse noisy (swings of
        # ~0.1-0.15 are common even at low lr), so checkpoint/scheduler/early-stopping
        # decisions use a rolling average instead of the raw per-epoch value.
        smoothing_window = cfg["train"]["val_smoothing_window"]
        val_rmse_smoothed = sum(val_rmse_history[-smoothing_window:]) / len(val_rmse_history[-smoothing_window:])
        print(
            f"{run_name} epoch {epoch + 1}/{cfg['train']['epochs']}  train_rmse={train_rmse:.4f}  "
            f"val_rmse={val_rmse:.4f}  val_rmse_smoothed={val_rmse_smoothed:.4f}  lr={current_lr:.2e}"
        )
        scheduler.step(val_rmse_smoothed)

        if val_rmse_smoothed < best_val_rmse:
            best_val_rmse = val_rmse_smoothed
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg["train"]["early_stopping_patience"]:
                print(f"early stopping at epoch {epoch + 1}")
                break

    print(f"{run_name} best val_rmse (smoothed): {best_val_rmse:.4f}, saved to {best_model_path}")

    figures_dir = Path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    epochs_ran = range(1, len(train_rmse_history) + 1)
    plt.figure(figsize=(7, 5))
    plt.plot(epochs_ran, train_rmse_history, label="train_rmse")
    plt.plot(epochs_ran, val_rmse_history, label="val_rmse")
    plt.xlabel("epoch")
    plt.ylabel("RMSE")
    plt.title(f"Training curve ({run_name})")
    plt.legend()
    figure_path = figures_dir / f"{run_name}_training_curve.png"
    plt.savefig(figure_path)
    plt.close()
    print(f"training curve saved to {figure_path}")

    return {
        "run_name": run_name,
        "best_val_rmse": best_val_rmse,
        "best_model_path": best_model_path,
        "train_rmse_history": train_rmse_history,
        "val_rmse_history": val_rmse_history,
    }

def train():
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    df = exclude_known_bad_rows(df)
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])

    run_training(cfg, train_df, val_df, cfg["model"]["name"], device)

if __name__ == "__main__":
    train()