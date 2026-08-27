"""Empirically calibrates a domain-appropriate PSI threshold, closing the gap flagged
in Round 24/25: the 0.1/0.25 convention is borrowed from banking/credit-risk practice
with no validation for satellite-band pixel distributions. Approach: scan+classify the
candidate pool once (the expensive I/O step), then repeatedly draw fresh random
reference/incoming splits from the SAME true distribution (genuinely no drift) purely
via array indexing (cheap, no more disk reads) - the resulting empirical PSI
distribution shows what normal sampling noise alone produces, which is what a
threshold should actually be set against.

Fix vs. test_drift_detection_real_data.py's original no-drift case: that script's
incoming window was `(remaining_clear + remaining_rainy)[:N_INCOMING_WINDOW]` - since
remaining_clear (~32 rows) exceeds N_INCOMING_WINDOW (20), the incoming window there
was accidentally ALL-CLEAR, while the reference is a stratified 50/50 rainy/clear mix.
That's a composition mismatch, not pure sampling noise - physically rain-sensitive
bands (water vapor/thermal) genuinely differ between an all-clear sample and a 50/50
sample, which plausibly explains part of that script's elevated PSI on those bands,
beyond small-n noise alone. This script draws the incoming window with the SAME
rainy/clear proportion as the reference every repetition, to isolate pure sampling
noise as the only variable - the calibration this produces is for that isolated
question specifically, not a full fix for reference-vs-live-composition differences
(a separate, still-open design question - see notebooks/00_project_history_strategy.md
Round 26)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.build_drift_reference import (
    GOES_TRAINING_LOCATIONS,
    N_CLEAR_REFERENCE,
    N_RAINY_REFERENCE,
    classify_rows,
    frame_band_means,
)
from src.config import load_config
from src.data.band_alignment import BAND_ALIGNMENT, CANONICAL_BANDS
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.drift_detection import compute_drift_metrics, default_psi_bins

N_REPETITIONS = 100
N_INCOMING_RAINY = 10  # matches the reference's 50/50 rainy/clear proportion, scaled to
N_INCOMING_CLEAR = 10  # a 20-frame incoming window
CALIBRATION_PERCENTILE = 95  # threshold = value that ~5% of genuine no-drift draws exceed,
                              # same false-positive-rate logic as KS's p<0.05

def main():
    cfg = load_config()
    train_dir = cfg["paths"]["train_dir"]
    satellite_folder = cfg["satellites"]["goes"]["folder"]
    target_folder = cfg["target"]["folder"]
    alignment = BAND_ALIGNMENT["goes"]

    df = exclude_known_bad_rows(load_annotations(f"{train_dir}/{cfg['paths']['train_csv']}"))
    train_df, _ = split_by_location(df, cfg["split"]["val_locations"])

    print("Scanning + classifying the full GOES candidate pool once...")
    ref_pool = train_df[train_df["name_location"].isin(GOES_TRAINING_LOCATIONS)]
    scan_subset = ref_pool.sample(n=min(260, len(ref_pool)), random_state=42)
    rainy_rows, clear_rows = classify_rows(scan_subset, train_dir, target_folder)
    print(f"  {len(scan_subset)} candidate rows: {len(rainy_rows)} rainy, {len(clear_rows)} clear")

    need_rainy = N_RAINY_REFERENCE + N_INCOMING_RAINY
    need_clear = N_CLEAR_REFERENCE + N_INCOMING_CLEAR
    if len(rainy_rows) < need_rainy or len(clear_rows) < need_clear:
        raise ValueError(
            f"pool too small: need {need_rainy} rainy (have {len(rainy_rows)}), "
            f"{need_clear} clear (have {len(clear_rows)})"
        )

    print(
        f"Computing per-band means for all candidate rows once "
        f"({len(rainy_rows) + len(clear_rows)} raster reads total)..."
    )
    rainy_means = np.stack([frame_band_means(r, train_dir, satellite_folder, alignment) for r in rainy_rows])
    clear_means = np.stack([frame_band_means(r, train_dir, satellite_folder, alignment) for r in clear_rows])
    band_names = CANONICAL_BANDS[: rainy_means.shape[1]]
    print("done - all repetitions below are pure resampling, no more disk I/O.\n")

    print(f"Running {N_REPETITIONS} repeated no-drift reference/incoming splits "
          f"(composition-matched: both {N_RAINY_REFERENCE}/{N_CLEAR_REFERENCE} rainy/clear)...")
    rng = np.random.default_rng(123)
    n_bins = default_psi_bins(N_RAINY_REFERENCE + N_CLEAR_REFERENCE)
    psi_samples = {b: [] for b in band_names}
    ks_pvalue_samples = {b: [] for b in band_names}

    for _ in range(N_REPETITIONS):
        rainy_idx = rng.choice(len(rainy_rows), size=N_RAINY_REFERENCE + N_INCOMING_RAINY, replace=False)
        clear_idx = rng.choice(len(clear_rows), size=N_CLEAR_REFERENCE + N_INCOMING_CLEAR, replace=False)

        ref_means = np.concatenate(
            [rainy_means[rainy_idx[:N_RAINY_REFERENCE]], clear_means[clear_idx[:N_CLEAR_REFERENCE]]]
        )
        inc_means = np.concatenate(
            [rainy_means[rainy_idx[N_RAINY_REFERENCE:]], clear_means[clear_idx[N_CLEAR_REFERENCE:]]]
        )

        for band_idx, band_name in enumerate(band_names):
            m = compute_drift_metrics(ref_means[:, band_idx], inc_means[:, band_idx], n_bins=n_bins)
            psi_samples[band_name].append(m["psi"])
            ks_pvalue_samples[band_name].append(m["ks_pvalue"])

    # --- summarize: empirical no-drift PSI distribution per band, proposed calibrated threshold ---
    print(
        f"\n{'band':22s} {'psi_p50':>8s} {'psi_p90':>8s} {'psi_p95':>8s} {'psi_p99':>8s}  "
        f"{'old(0.25)_fp_rate':>18s}  {'calibrated(p95)':>16s}"
    )
    print("-" * 100)
    calibration = {}
    for band_name in band_names:
        psi_vals = np.array(psi_samples[band_name])
        p50, p90, p95, p99 = np.percentile(psi_vals, [50, 90, 95, 99])
        old_threshold_fp_rate = float(np.mean(psi_vals > 0.25))
        calibration[band_name] = {
            "psi_p50": float(p50),
            "psi_p90": float(p90),
            "psi_p95": float(p95),
            "psi_p99": float(p99),
            "old_threshold_0.25_false_positive_rate": old_threshold_fp_rate,
            "calibrated_threshold_p95": float(p95),
        }
        print(
            f"{band_name:22s} {p50:8.3f} {p90:8.3f} {p95:8.3f} {p99:8.3f}  "
            f"{old_threshold_fp_rate:18.1%}  {p95:16.3f}"
        )

    # --- save ---
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "psi_calibration.json", "w") as f:
        json.dump(
            {
                "n_repetitions": N_REPETITIONS,
                "n_reference_frames": N_RAINY_REFERENCE + N_CLEAR_REFERENCE,
                "n_incoming_frames": N_INCOMING_RAINY + N_INCOMING_CLEAR,
                "n_bins": n_bins,
                "calibration_percentile": CALIBRATION_PERCENTILE,
                "note": "incoming window composition-matched to reference (50/50 rainy/clear) - "
                "isolates pure sampling noise, does not calibrate for reference-vs-live "
                "composition mismatch (see module docstring)",
                "by_band": calibration,
            },
            f,
            indent=2,
        )

    # --- plot: empirical no-drift PSI distribution per band, old threshold vs. calibrated ---
    figures_dir = Path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 6))
    data = [psi_samples[b] for b in band_names]
    ax.boxplot(data, tick_labels=band_names, showfliers=True)
    ax.axhline(0.25, color="red", linestyle="--", linewidth=0.8, label="old threshold (0.25, banking convention)")
    calibrated_vals = [calibration[b]["calibrated_threshold_p95"] for b in band_names]
    ax.plot(range(1, len(band_names) + 1), calibrated_vals, "gD", markersize=8, label="calibrated threshold (p95, this domain)")
    ax.set_xticklabels(band_names, rotation=90)
    ax.set_ylabel("PSI (genuine no-drift, per repetition)")
    ax.set_title(f"Empirical no-drift PSI distribution per band ({N_REPETITIONS} composition-matched repeated draws)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "psi_calibration.png")
    plt.close(fig)

    print("\nsaved results/metrics/psi_calibration.json and results/figures/psi_calibration.png")

if __name__ == "__main__":
    main()