from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.train import build_model

def enable_mc_dropout(model: nn.Module) -> None:
    """eval() turns dropout off by default and, with BatchNorm, makes it use its
    running stats instead of batch stats. MC-Dropout needs the opposite for dropout
    specifically, so after eval() we re-enable *only* the Dropout2d submodules back to
    train-like behavior, leaving everything else in eval mode untouched. GroupNorm has
    no running stats and behaves the same in both modes, so this works for both norms."""
    
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout2d):
            module.train()

def mc_dropout_predict(model: nn.Module, x: torch.Tensor, num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs num_samples stochastic forward passes on the same input (dropout
    randomizes which units are active each time) and returns the per-pixel mean
    (the prediction) and std (the uncertainty), both in physical mm units."""
    enable_mc_dropout(model)
    predictions_mm = []
    with torch.no_grad():
        for _ in range(num_samples):
            pred = model(x)
            predictions_mm.append(torch.expm1(pred.clamp(min=0)))
    stacked = torch.stack(predictions_mm, dim=0)  # (num_samples, B, 1, H, W)
    return stacked.mean(dim=0), stacked.std(dim=0)

def run_examples():
    cfg = load_config()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])
    val_df = val_df.reset_index(drop=True)
    val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{cfg['model']['name']}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    num_samples = cfg["mc_dropout"]["num_samples"]
    # one sample per distinct val location, not just the first N rows - the first N
    # rows are all consecutive timesteps of the same storm at the same place, which
    # isn't a real test of whether uncertainty tracks content or is a fixed artifact
    example_indices = val_df.groupby("name_location").head(1).index.tolist()
    num_examples = len(example_indices)

    figures_dir = Path(cfg["paths"]["figures_dir"]) / "mc_dropout"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # sanity check accumulated across examples: MC-dropout's mean should roughly
    # match a single plain eval-mode pass (dropout averages out, doesn't shift the
    # prediction systematically) - large disagreement would flag a bug, not a feature
    mean_vs_deterministic_diffs = []

    for idx in example_indices:
        location = val_df.loc[idx, "name_location"]
        x, y = val_ds[idx]
        x_batch = x.unsqueeze(0).to(device)
        target_mm = torch.expm1(y).squeeze(0).squeeze(0).numpy()

        pred_mean_mm, pred_std_mm = mc_dropout_predict(model, x_batch, num_samples)
        pred_mean_mm = pred_mean_mm.squeeze(0).squeeze(0).cpu().numpy()
        pred_std_mm = pred_std_mm.squeeze(0).squeeze(0).cpu().numpy()

        model.eval()  # plain deterministic pass, dropout off, for the sanity check
        with torch.no_grad():
            deterministic_mm = torch.expm1(model(x_batch).clamp(min=0)).squeeze(0).squeeze(0).cpu().numpy()
        diff = abs(pred_mean_mm - deterministic_mm).mean()
        mean_vs_deterministic_diffs.append(diff)

        # does uncertainty spatially track content (rain structure) or is it a fixed
        # artifact (e.g. always brightest in one corner regardless of the scene)?
        # correlate the uncertainty map against the predicted-rain map, pixel by pixel
        spatial_corr = float(np.corrcoef(pred_std_mm.flatten(), pred_mean_mm.flatten())[0, 1])

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, arr, title in zip(
            axes, [target_mm, pred_mean_mm, pred_std_mm], ["ground truth (mm/hr)", "MC-dropout mean (mm/hr)", "MC-dropout std (uncertainty)"]
        ):
            im = ax.imshow(arr, cmap="viridis")
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"{location} - {num_samples} MC-dropout passes")
        fig.savefig(figures_dir / f"example_{location}.png")
        plt.close(fig)

        print(
            f"{location}: mean pred range [{pred_mean_mm.min():.3f}, {pred_mean_mm.max():.3f}] mm/hr, "
            f"mean uncertainty (std) = {pred_std_mm.mean():.4f}, max uncertainty = {pred_std_mm.max():.4f}, "
            f"|MC-mean - deterministic| = {diff:.4f}, corr(uncertainty, predicted rain) = {spatial_corr:.3f}"
        )

    print(f"\naverage |MC-mean - deterministic single pass| across examples: {sum(mean_vs_deterministic_diffs) / len(mean_vs_deterministic_diffs):.4f}")
    print(f"figures saved to {figures_dir}")

if __name__ == "__main__":
    run_examples()