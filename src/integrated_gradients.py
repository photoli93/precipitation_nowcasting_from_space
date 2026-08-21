from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from captum.attr import IntegratedGradients

from src.config import load_config
from src.data.band_alignment import CANONICAL_BANDS
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.permutation_importance import NUM_ALIGNED_BANDS
from src.train import build_model

def total_rain_forward(model: torch.nn.Module):
    """Wraps the model so its output is one scalar per sample: total predicted mm
    across the whole 41x41 scene (physical units, matching how every other metric
    in this project reports RMSE/bias - not the raw log1p model output). Captum's
    IntegratedGradients needs a scalar per example to attribute; our model produces
    a dense (1, 41, 41) map, so this is the "what drove the model's overall rain
    call for this scene" scalar - the spatial/local analogue of what permutation
    importance's baseline_rmse measured globally."""
    def forward(x: torch.Tensor) -> torch.Tensor:
        pred = model(x)
        return torch.expm1(pred.clamp(min=0)).sum(dim=(1, 2, 3))
    return forward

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
    model.eval()

    # Integrated Gradients, zero baseline. Chose IG over GradientSHAP deliberately:
    # our inputs are per-band z-score standardized, so the all-zero input isn't an
    # arbitrary/uninformative baseline (as it would be on raw pixel values) - it's
    # exactly the per-band *training mean*, i.e. "a typical/average atmospheric
    # state". That's a physically meaningful, non-arbitrary reference point, which
    # is what GradientSHAP's random/noisy baselines are trying to approximate
    # anyway when no single clean baseline is obvious. Since we have one, the
    # simpler, deterministic method is the better fit, not a compromise.
    ig = IntegratedGradients(total_rain_forward(model))

    num_frames = cfg["data"]["num_input_frames"]
    example_indices = val_df.groupby("name_location").head(1).index.tolist()

    figures_dir = Path(cfg["paths"]["figures_dir"]) / "integrated_gradients"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for idx in example_indices:
        location = val_df.loc[idx, "name_location"]
        x, y = val_ds[idx]
        x_batch = x.unsqueeze(0).to(device)
        baseline = torch.zeros_like(x_batch)

        attributions, convergence_delta = ig.attribute(
            x_batch, baselines=baseline, n_steps=50, return_convergence_delta=True
        )
        # convergence_delta: IG's own built-in sanity check - should be small relative
        # to the attributed quantity if the integral was approximated well (n_steps
        # large enough); a large delta would mean "don't trust this map yet"
        target_mm = torch.expm1(y).squeeze(0).squeeze(0).numpy()
        with torch.no_grad():
            pred_mm = torch.expm1(model(x_batch).clamp(min=0)).squeeze(0).squeeze(0).cpu().numpy()

        # (1, 48, H, W) -> (num_frames, bands_per_frame, H, W); frame-major/band-minor,
        # matching how src/data/dataset.py concatenates frames when building x
        attr = attributions.squeeze(0).cpu().numpy().reshape(num_frames, -1, x.shape[-2], x.shape[-1])

        # spatial map: where in the scene did the model look, summed over every
        # frame and band (sign kept so blue/red = pushed prediction down/up)
        spatial_attr = attr.sum(axis=(0, 1))

        # per-band map: collapse space and frames, keep sign, for the 13 bands with
        # a clean cross-satellite meaning (see band_alignment.py / permutation_importance.py)
        band_attr = attr[:, :NUM_ALIGNED_BANDS, :, :].sum(axis=(0, 2, 3))

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        im0 = axes[0].imshow(target_mm, cmap="viridis")
        axes[0].set_title("ground truth (mm/hr)")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)
        im1 = axes[1].imshow(pred_mm, cmap="viridis")
        axes[1].set_title("prediction (mm/hr)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)
        vmax = np.abs(spatial_attr).max()
        im2 = axes[2].imshow(spatial_attr, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[2].set_title("IG spatial attribution\n(red = pushed rain up, blue = pushed down)")
        fig.colorbar(im2, ax=axes[2], fraction=0.046)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{location} - Integrated Gradients (convergence_delta={convergence_delta.item():.3f})")
        fig.tight_layout()
        fig.savefig(figures_dir / f"spatial_{location}.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        order = np.argsort(band_attr)
        ax.barh([CANONICAL_BANDS[i] for i in order], band_attr[order])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("IG attribution (signed contribution to total predicted mm)")
        ax.set_title(f"{location} - per-band attribution (this sample only)")
        fig.tight_layout()
        fig.savefig(figures_dir / f"bands_{location}.png")
        plt.close(fig)

        top_band = CANONICAL_BANDS[int(np.argmax(np.abs(band_attr)))]
        print(
            f"{location}: total_pred={pred_mm.sum():.3f}mm  convergence_delta={convergence_delta.item():.4f}  "
            f"top band (this sample)={top_band}"
        )

    print(f"\nfigures saved to {figures_dir}")

if __name__ == "__main__":
    run_examples()