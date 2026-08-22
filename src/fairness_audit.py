import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.band_alignment import CANONICAL_BANDS
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.permutation_importance import permuted_squared_error_sum, squared_error_sum
from src.train import build_model

CO2_BAND_IDX = CANONICAL_BANDS.index("co2_13.3um")

def accumulate_stats(model, loader, device) -> dict:
    """One pass of plain (non-permuted) inference, accumulating enough raw sums to
    compute RMSE/bias/NRMSE for this group, and to later re-aggregate several groups
    (e.g. locations -> satellite) without rerunning inference."""
    squared_error_sum_ = 0.0
    signed_error_sum = 0.0
    target_sum = 0.0
    element_count = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred_mm = torch.expm1(model(x).clamp(min=0))
            target_mm = torch.expm1(y)
            diff = pred_mm - target_mm
            squared_error_sum_ += (diff ** 2).sum().item()
            signed_error_sum += diff.sum().item()
            target_sum += target_mm.sum().item()
            element_count += y.numel()
    return finalize_stats(squared_error_sum_, signed_error_sum, target_sum, element_count)

def finalize_stats(squared_error_sum_: float, signed_error_sum: float, target_sum: float, element_count: int) -> dict:
    rmse = (squared_error_sum_ / element_count) ** 0.5
    mean_target = target_sum / element_count
    return {
        "rmse": rmse,
        # mean(pred - target): negative = systematically under-predicting rainfall here,
        # the dangerous failure mode for a flood-warning system (a missed warning costs
        # more than a false alarm)
        "mean_bias": signed_error_sum / element_count,
        "mean_target_mm": mean_target,
        # RMSE alone conflates "the model is worse here" with "there's just more rain to
        # get wrong here" (rainy regions have higher RMSE for free). Dividing by how much
        # rain actually falls isolates the disproportionate-error signal fairness cares about.
        "nrmse": rmse / mean_target if mean_target > 1e-6 else float("nan"),
        "element_count": element_count,
        "squared_error_sum": squared_error_sum_,
        "signed_error_sum": signed_error_sum,
        "target_sum": target_sum,
    }

def aggregate(stats_list: list[dict]) -> dict:
    """Combines several groups' raw accumulators into one coarser group (locations -> satellite)."""
    return finalize_stats(
        sum(s["squared_error_sum"] for s in stats_list),
        sum(s["signed_error_sum"] for s in stats_list),
        sum(s["target_sum"] for s in stats_list),
        sum(s["element_count"] for s in stats_list),
    )

def co2_importance_by_satellite(model, val_df, cfg, device) -> dict:
    """Reruns CO2-band permutation importance (see permutation_importance.py) separately
    per satellite, shuffling only among that satellite's own samples. If CO2 importance
    is uniform across all three, that supports a genuine cross-region climate signal; if
    it's concentrated in one satellite, that points to an instrument-specific artifact."""
    num_frames = cfg["data"]["num_input_frames"]
    results = {}
    for satellite in sorted(val_df["satellite_target"].unique()):
        sat_df = val_df[val_df["satellite_target"] == satellite].reset_index(drop=True)
        sat_ds = PrecipitationDataset(sat_df, cfg["paths"]["train_dir"], cfg)
        # shuffle=True: need diversity within this satellite's own locations to swap
        # the CO2 band against, same reasoning as permutation_importance.py
        sat_loader = DataLoader(
            sat_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"]
        )
        baseline_se = 0.0
        corrupted_se = 0.0
        element_count = 0
        with torch.no_grad():
            for x, y in sat_loader:
                baseline_se += squared_error_sum(model, x, y, device)
                corrupted_se += permuted_squared_error_sum(model, x, y, CO2_BAND_IDX, num_frames, device)
                element_count += y.numel()
        baseline_rmse = (baseline_se / element_count) ** 0.5
        corrupted_rmse = (corrupted_se / element_count) ** 0.5
        results[satellite] = {
            "baseline_rmse": baseline_rmse,
            "corrupted_rmse": corrupted_rmse,
            "importance": corrupted_rmse - baseline_rmse,
            "num_locations": int(sat_df["name_location"].nunique()),
        }
    return results

def run_fairness_audit(run_name: str | None = None):
    """run_name: checkpoint/output-file identifier, defaults to cfg['model']['name']
    (the standard checkpoint). Pass e.g. "convlstm_unet_raw_mm_weight" to evaluate a
    one-off ablation checkpoint instead, without touching the standard results."""
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    run_name = run_name or cfg["model"]["name"]

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{run_name}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # --- per-location breakdown (primary result: the actual equity question) ---
    location_stats = {}
    for location in sorted(val_df["name_location"].unique()):
        loc_df = val_df[val_df["name_location"] == location].reset_index(drop=True)
        loc_ds = PrecipitationDataset(loc_df, cfg["paths"]["train_dir"], cfg)
        loc_loader = DataLoader(
            loc_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
        )
        stats = accumulate_stats(model, loc_loader, device)
        stats["satellite"] = loc_df["satellite_target"].iloc[0]
        stats["num_samples"] = len(loc_df)
        location_stats[location] = stats
        print(
            f"{location:25s} ({stats['satellite']:9s})  rmse={stats['rmse']:.4f}  nrmse={stats['nrmse']:.3f}  "
            f"mean_bias={stats['mean_bias']:+.4f}  mean_target={stats['mean_target_mm']:.4f}  n={stats['num_samples']}"
        )

    # --- per-satellite breakdown, aggregated from the per-location sums above (no extra inference) ---
    print()
    satellite_stats = {}
    for satellite in sorted(val_df["satellite_target"].unique()):
        locs = [loc for loc, s in location_stats.items() if s["satellite"] == satellite]
        agg = aggregate([location_stats[loc] for loc in locs])
        agg["locations"] = locs
        satellite_stats[satellite] = agg
        print(
            f"{satellite:9s}  rmse={agg['rmse']:.4f}  nrmse={agg['nrmse']:.3f}  "
            f"mean_bias={agg['mean_bias']:+.4f}  locations={locs}"
        )

    # --- CO2-band permutation importance, split by satellite (closes out the parked open item) ---
    print("\nCO2-band importance by satellite (does the CO2 signal hold up within each satellite's own regions?):")
    co2_stats = co2_importance_by_satellite(model, val_df, cfg, device)
    for satellite, r in co2_stats.items():
        print(
            f"  {satellite:9s} baseline_rmse={r['baseline_rmse']:.4f}  corrupted_rmse={r['corrupted_rmse']:.4f}  "
            f"importance={r['importance']:+.4f}  ({r['num_locations']} locations)"
        )

    # --- save results (drop the raw accumulator sums - only useful internally for aggregation) ---
    def clean(stats: dict) -> dict:
        return {k: v for k, v in stats.items() if k not in ("squared_error_sum", "signed_error_sum", "target_sum")}

    # keep the plain filename for the standard checkpoint (matches Round 14's
    # already-committed results), suffix only for one-off ablation checkpoints
    suffix = "" if run_name == cfg["model"]["name"] else f"_{run_name}"
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / f"fairness_audit{suffix}.json", "w") as f:
        json.dump(
            {
                "by_location": {loc: clean(s) for loc, s in location_stats.items()},
                "by_satellite": {sat: clean(s) for sat, s in satellite_stats.items()},
                "co2_importance_by_satellite": co2_stats,
            },
            f,
            indent=2,
        )

    # --- plot: RMSE, NRMSE, bias per location ---
    figures_dir = Path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    locations = list(location_stats.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, key, title in zip(
        axes,
        ["rmse", "nrmse", "mean_bias"],
        ["RMSE (mm/hr)", "NRMSE (RMSE / mean rainfall)", "Mean bias (pred - target, mm/hr)"],
    ):
        values = [location_stats[loc][key] for loc in locations]
        ax.barh(locations, values)
        ax.set_title(title)
        if key == "mean_bias":
            ax.axvline(0, color="black", linewidth=0.8)
    axes[0].invert_yaxis()
    axes[1].invert_yaxis()
    axes[2].invert_yaxis()
    fig.suptitle(f"Fairness audit by location - {run_name}")
    fig.tight_layout()
    fig.savefig(figures_dir / f"fairness_by_location{suffix}.png")
    plt.close(fig)

    print(f"\nsaved results/metrics/fairness_audit{suffix}.json and results/figures/fairness_by_location{suffix}.png")

if __name__ == "__main__":
    import sys
    run_fairness_audit(sys.argv[1] if len(sys.argv) > 1 else None)