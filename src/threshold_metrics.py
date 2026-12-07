import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.train import build_model, norm_from_state_dict

# WMO-style rain-intensity bands: light and heavy rain. Two thresholds instead of
# one so the result isn't hostage to a single arbitrary cutoff choice.
THRESHOLDS_MM = [2.5, 7.5]

def accumulate_counts(model, loader, device) -> dict:
    """One inference pass, tallying the hit/miss/false-alarm/correct-negative
    contingency table at every threshold simultaneously (same forward passes, no
    extra cost per threshold)."""
    counts = {t: {"hits": 0, "misses": 0, "false_alarms": 0, "correct_negatives": 0} for t in THRESHOLDS_MM}
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred_mm = torch.expm1(model(x).clamp(min=0))
            target_mm = torch.expm1(y)
            for t in THRESHOLDS_MM:
                pred_pos = pred_mm >= t
                target_pos = target_mm >= t
                counts[t]["hits"] += (pred_pos & target_pos).sum().item()
                counts[t]["misses"] += (~pred_pos & target_pos).sum().item()
                counts[t]["false_alarms"] += (pred_pos & ~target_pos).sum().item()
                counts[t]["correct_negatives"] += (~pred_pos & ~target_pos).sum().item()
    return counts

def aggregate_counts(counts_list: list[dict]) -> dict:
    """Combines several groups' raw contingency tables into one coarser group
    (locations -> satellite), same pattern as fairness_audit.py's aggregate()."""
    combined = {t: {"hits": 0, "misses": 0, "false_alarms": 0, "correct_negatives": 0} for t in THRESHOLDS_MM}
    for counts in counts_list:
        for t in THRESHOLDS_MM:
            for key in combined[t]:
                combined[t][key] += counts[t][key]
    return combined

def scores_from_counts(counts: dict) -> dict:
    """POD/FAR/CSI per threshold, guarding against zero-event denominators
    (e.g. a dry location may have no pixels crossing the heavy-rain threshold at
    all - report NaN rather than a misleading 0/0 division)."""
    scores = {}
    for t in THRESHOLDS_MM:
        c = counts[t]
        hits, misses, false_alarms = c["hits"], c["misses"], c["false_alarms"]
        pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
        far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else float("nan")
        csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else float("nan")
        scores[t] = {
            "pod": pod, "far": far, "csi": csi,
            "num_positive_events": hits + misses,  # how many real threshold-crossing pixels existed - a reliability flag
            **c,
        }
    return scores

def run_threshold_metrics(run_name: str | None = None):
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

    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{run_name}_best.pt"
    state_dict = torch.load(checkpoint_path, map_location=device)
    cfg["model"]["norm"] = norm_from_state_dict(state_dict)  # BatchNorm or GroupNorm checkpoint
    model = build_model(cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    # --- per-location ---
    location_counts = {}
    location_scores = {}
    for location in sorted(val_df["name_location"].unique()):
        loc_df = val_df[val_df["name_location"] == location].reset_index(drop=True)
        loc_ds = PrecipitationDataset(loc_df, cfg["paths"]["train_dir"], cfg)
        loc_loader = DataLoader(
            loc_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"]
        )
        counts = accumulate_counts(model, loc_loader, device)
        scores = scores_from_counts(counts)
        location_counts[location] = counts
        location_scores[location] = scores
        satellite = loc_df["satellite_target"].iloc[0]
        print(f"{location:25s} ({satellite:9s})")
        for t in THRESHOLDS_MM:
            s = scores[t]
            print(
                f"    >={t}mm/hr: pod={s['pod']:.3f}  far={s['far']:.3f}  csi={s['csi']:.3f}  "
                f"n_events={s['num_positive_events']}"
            )

    # --- per-satellite, aggregated from per-location counts (no extra inference) ---
    print()
    satellite_scores = {}
    for satellite in sorted(val_df["satellite_target"].unique()):
        locs = [loc for loc in location_counts if val_df.loc[val_df["name_location"] == loc, "satellite_target"].iloc[0] == satellite]
        agg_counts = aggregate_counts([location_counts[loc] for loc in locs])
        scores = scores_from_counts(agg_counts)
        scores["locations"] = locs
        satellite_scores[satellite] = scores
        print(f"{satellite:9s} locations={locs}")
        for t in THRESHOLDS_MM:
            s = scores[t]
            print(f"    >={t}mm/hr: pod={s['pod']:.3f}  far={s['far']:.3f}  csi={s['csi']:.3f}  n_events={s['num_positive_events']}")

    # --- save ---
    # keep the plain filename for the standard checkpoint (matches Round 16's
    # already-committed results), suffix only for one-off ablation checkpoints
    suffix = "" if run_name == cfg["model"]["name"] else f"_{run_name}"
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / f"threshold_metrics{suffix}.json", "w") as f:
        json.dump(
            {
                "thresholds_mm": THRESHOLDS_MM,
                "by_location": {loc: {str(t): s for t, s in scores.items()} for loc, scores in location_scores.items()},
                "by_satellite": {
                    sat: {str(t): s for t, s in scores.items() if t != "locations"} | {"locations": scores["locations"]}
                    for sat, scores in satellite_scores.items()
                },
            },
            f,
            indent=2,
        )

    # --- plot: rows = thresholds, columns = POD / FAR / CSI ---
    figures_dir = Path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    locations = list(location_scores.keys())
    fig, axes = plt.subplots(len(THRESHOLDS_MM), 3, figsize=(16, 5 * len(THRESHOLDS_MM)))
    for row, t in enumerate(THRESHOLDS_MM):
        for col, key in enumerate(["pod", "far", "csi"]):
            ax = axes[row, col]
            values = [location_scores[loc][t][key] for loc in locations]
            ax.barh(locations, values)
            ax.set_title(f"{key.upper()} @ >={t}mm/hr")
            ax.set_xlim(0, 1)
            ax.invert_yaxis()
    fig.suptitle(f"Threshold verification metrics by location - {run_name}")
    fig.tight_layout()
    fig.savefig(figures_dir / f"threshold_metrics_by_location{suffix}.png")
    plt.close(fig)

    print(f"\nsaved results/metrics/threshold_metrics{suffix}.json and results/figures/threshold_metrics_by_location{suffix}.png")

if __name__ == "__main__":
    import sys
    run_threshold_metrics(sys.argv[1] if len(sys.argv) > 1 else None)