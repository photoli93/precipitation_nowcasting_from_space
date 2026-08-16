import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.band_alignment import CANONICAL_BANDS
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.train import build_model

# only the 13 bands with a clean 3-way cross-satellite match (see band_alignment.py) -
# the last 3 are satellite-specific with no consistent physical meaning to attribute
NUM_ALIGNED_BANDS = 13

def squared_error_sum(model, x, y, device) -> float:
    x, y = x.to(device), y.to(device)
    pred = model(x)
    return ((torch.expm1(pred.clamp(min=0)) - torch.expm1(y)) ** 2).sum().item()

def permuted_squared_error_sum(model, x, y, band_idx: int, num_frames: int, device) -> float:
    # x: (B, num_frames * 16, H, W), canonical band `band_idx` sits at this position in
    # every frame's 16-channel block. Shuffle those channels across the batch dimension -
    # keeps each value physically plausible (it's still a real value from a real sample),
    # just breaks its association with this particular sample's other bands and target.
    x = x.clone()
    perm = torch.randperm(x.shape[0])
    for frame in range(num_frames):
        channel = frame * 16 + band_idx
        x[:, channel] = x[perm, channel]
    return squared_error_sum(model, x, y, device)

def compute_permutation_importance():
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])
    val_ds = PrecipitationDataset(val_df, cfg["paths"]["train_dir"], cfg)
    # shuffle=True deliberately: consecutive rows in dataset order are the same
    # location at nearby timestamps (discovered earlier), so an unshuffled batch has
    # almost no diversity to permute against. Shuffling draws each batch from across
    # all 7 val locations, giving a genuinely varied set of values to swap in.
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"]
    )

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{cfg['model']['name']}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    num_frames = cfg["data"]["num_input_frames"]
    element_count = 0
    baseline_se_sum = 0.0
    band_se_sums = {b: 0.0 for b in range(NUM_ALIGNED_BANDS)}

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="permutation importance"):
            baseline_se_sum += squared_error_sum(model, x, y, device)
            element_count += y.numel()
            for band_idx in range(NUM_ALIGNED_BANDS):
                band_se_sums[band_idx] += permuted_squared_error_sum(model, x, y, band_idx, num_frames, device)

    baseline_rmse = (baseline_se_sum / element_count) ** 0.5
    results = []
    for band_idx in range(NUM_ALIGNED_BANDS):
        corrupted_rmse = (band_se_sums[band_idx] / element_count) ** 0.5
        results.append(
            {"band": CANONICAL_BANDS[band_idx], "corrupted_rmse": corrupted_rmse, "importance": corrupted_rmse - baseline_rmse}
        )
    results.sort(key=lambda r: r["importance"], reverse=True)

    print(f"baseline val_rmse: {baseline_rmse:.4f}\n")
    for r in results:
        print(f"{r['band']:25s} corrupted_rmse={r['corrupted_rmse']:.4f}  importance={r['importance']:+.4f}")

    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "band_importance.json", "w") as f:
        json.dump({"baseline_rmse": baseline_rmse, "results": results}, f, indent=2)

    figures_dir = Path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    bands = [r["band"] for r in results]
    importances = [r["importance"] for r in results]
    ax.barh(bands, importances)
    ax.set_xlabel("RMSE increase when band is corrupted (importance)")
    ax.set_title(f"Permutation importance - {cfg['model']['name']} (baseline val_rmse={baseline_rmse:.4f})")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figures_dir / "band_importance.png")
    plt.close(fig)
    print(f"\nsaved metrics/band_importance.json and figures/band_importance.png")

if __name__ == "__main__":
    compute_permutation_importance()