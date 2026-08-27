"""Precomputes and saves the drift-detection reference sample once, to
data/processed/drift_reference.json, so a live deployment (simulate_streaming_inference.py)
never has to rescan training data on every check - same role as norm_stats.json for
standardization. Stratified rainy/clear sampling design verified in
test_drift_detection_real_data.py (see drift_detection.compute_drift_metrics's docstring
for why per-frame-summary, stratified sampling is used instead of raw pixels / plain
random sampling). classify_rows() and frame_band_means() are the shared source of truth -
test_drift_detection_real_data.py imports them rather than keeping its own copies."""

import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data.band_alignment import BAND_ALIGNMENT, CANONICAL_BANDS
from src.data.io import exclude_known_bad_rows, load_annotations, read_raster
from src.data.split import split_by_location

GOES_TRAINING_LOCATIONS = ["atlantic_coast", "ecuador", "jamaica"]  # GOES, not in val_locations
RAIN_THRESHOLD_MM = 0.05  # mean target above this = "rainy" frame, for stratified sampling
N_RAINY_REFERENCE = 15
N_CLEAR_REFERENCE = 15

def classify_rows(df, train_dir, target_folder):
    rainy_rows, clear_rows = [], []
    for _, row in df.iterrows():
        target_arr, _ = read_raster(f"{train_dir}/{target_folder}/{row['gpm_imerg_filename']}")
        if target_arr.mean() > RAIN_THRESHOLD_MM:
            rainy_rows.append(row)
        else:
            clear_rows.append(row)
    return rainy_rows, clear_rows

def frame_band_means(row, train_dir, satellite_folder, alignment) -> np.ndarray:
    """One summary value PER BAND for one frame - the sampling unit drift detection
    needs (see drift_detection.compute_drift_metrics's docstring)."""
    fname = row["last_30_minutes_observation_filename"][-1]
    arr, _ = read_raster(f"{train_dir}/{satellite_folder}/{fname}")
    arr = arr[alignment]  # canonical band order
    return arr.reshape(arr.shape[0], -1).mean(axis=1)

def main():
    cfg = load_config()
    train_dir = cfg["paths"]["train_dir"]
    satellite_folder = cfg["satellites"]["goes"]["folder"]
    target_folder = cfg["target"]["folder"]
    alignment = BAND_ALIGNMENT["goes"]

    df = exclude_known_bad_rows(load_annotations(f"{train_dir}/{cfg['paths']['train_csv']}"))
    train_df, _ = split_by_location(df, cfg["split"]["val_locations"])

    print("Building stratified reference sample from GOES training locations...")
    ref_pool = train_df[train_df["name_location"].isin(GOES_TRAINING_LOCATIONS)]
    scan_subset = ref_pool.sample(n=min(260, len(ref_pool)), random_state=42)
    rainy_rows, clear_rows = classify_rows(scan_subset, train_dir, target_folder)
    print(f"  scanned {len(scan_subset)} candidate rows: {len(rainy_rows)} rainy, {len(clear_rows)} clear")

    rng = np.random.default_rng(42)
    ref_idx_rainy = rng.choice(len(rainy_rows), size=min(N_RAINY_REFERENCE, len(rainy_rows)), replace=False)
    ref_idx_clear = rng.choice(len(clear_rows), size=min(N_CLEAR_REFERENCE, len(clear_rows)), replace=False)
    ref_rows = [rainy_rows[i] for i in ref_idx_rainy] + [clear_rows[i] for i in ref_idx_clear]
    print(f"  reference sample: {len(ref_rows)} frames ({len(ref_idx_rainy)} rainy + {len(ref_idx_clear)} clear)")

    reference_means = np.stack([frame_band_means(r, train_dir, satellite_folder, alignment) for r in ref_rows])
    ref_filenames = [r["last_30_minutes_observation_filename"][-1] for r in ref_rows]

    payload = {
        "satellite": "goes",
        "locations": GOES_TRAINING_LOCATIONS,
        "band_labels": CANONICAL_BANDS[: reference_means.shape[1]],
        "n_rainy": int(len(ref_idx_rainy)),
        "n_clear": int(len(ref_idx_clear)),
        "reference_frame_filenames": ref_filenames,
        "reference_means": reference_means.tolist(),  # (n_frames, n_bands)
    }
    out_path = Path(cfg["paths"]["processed_dir"]) / "drift_reference.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"saved {reference_means.shape[0]} reference frames x {reference_means.shape[1]} bands to {out_path}")

if __name__ == "__main__":
    main()