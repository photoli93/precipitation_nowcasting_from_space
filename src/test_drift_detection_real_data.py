"""Real-data test of drift_detection.py - fixed version. The first version compared
raw pixels directly and produced false "significant shift" results even with zero real
drift (verified via a controlled synthetic experiment - spatial autocorrelation between
neighboring pixels violates the independence assumption every method here relies on).
Fix: reduce each frame to one summary value per band, and pool many frames on both
sides (a rolling window for the incoming side, not a single frame) - see
drift_detection.compute_drift_metrics's docstring for the full reasoning."""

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
from src.drift_detection import (
    KS_P_VALUE_THRESHOLD,
    PSI_MODERATE_THRESHOLD,
    PSI_SIGNIFICANT_THRESHOLD,
    compute_drift_metrics,
    load_calibrated_psi_thresholds,
)

N_INCOMING_WINDOW = 20  # rolling window size for the incoming side - a single frame isn't
                         # enough to form a distribution to compare against

def main():
    cfg = load_config()
    train_dir = cfg["paths"]["train_dir"]
    satellite_folder = cfg["satellites"]["goes"]["folder"]
    target_folder = cfg["target"]["folder"]
    alignment = BAND_ALIGNMENT["goes"]

    df = exclude_known_bad_rows(load_annotations(f"{train_dir}/{cfg['paths']['train_csv']}"))
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])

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

    # reference_means: (n_ref_frames, 16) - one row per frame, one column per band
    reference_means = np.stack([frame_band_means(r, train_dir, satellite_folder, alignment) for r in ref_rows])

    # No-drift incoming window: a DISJOINT set of frames from the SAME training locations
    # (not the reference rows themselves, not a val location) - genuinely comparable data.
    remaining_clear = [clear_rows[i] for i in range(len(clear_rows)) if i not in set(ref_idx_clear)]
    remaining_rainy = [rainy_rows[i] for i in range(len(rainy_rows)) if i not in set(ref_idx_rainy)]
    no_drift_pool = remaining_clear + remaining_rainy
    no_drift_rows = no_drift_pool[:N_INCOMING_WINDOW]
    print(f"  no-drift incoming window: {len(no_drift_rows)} frames, same training locations, disjoint from reference\n")

    incoming_normal_means = np.stack(
        [frame_band_means(r, train_dir, satellite_folder, alignment) for r in no_drift_rows]
    )
    # drift case: synthetic perturbation applied to each frame in the same window, before averaging
    incoming_drifted_means = np.clip(incoming_normal_means.astype(np.float32) * 1.5 + 20, 0, 255)

    # Round 26: the printed interpretation reflects the domain-calibrated threshold
    # when available (matching production behavior in simulate_streaming_inference.py)
    # - `bank_flag` is kept as a separate column specifically to show what the
    # (deliberately unchanged, still-shown-in-the-chart) banking convention alone
    # would have said about the exact same PSI value.
    calibrated_psi_thresholds = load_calibrated_psi_thresholds()
    print(
        f"{'band':22s} {'case':10s} {'psi':>7s} {'bins':>5s} {'ks_pval':>9s} {'wasserstein':>12s}  "
        f"{'bank_flag':>9s}  interpretation (calibrated when available)"
    )
    print("-" * 130)
    band_names = CANONICAL_BANDS[:13]
    results = {}
    for band_idx, band_name in enumerate(band_names):
        ref_values = reference_means[:, band_idx]
        results[band_name] = {}
        band_thr = calibrated_psi_thresholds.get(band_name) if calibrated_psi_thresholds else None
        for case_name, incoming in [("no-drift", incoming_normal_means), ("drifted", incoming_drifted_means)]:
            inc_values = incoming[:, band_idx]
            m = compute_drift_metrics(
                ref_values,
                inc_values,
                psi_moderate_threshold=band_thr["moderate"] if band_thr else None,
                psi_significant_threshold=band_thr["significant"] if band_thr else None,
            )
            bank_flag = m["psi"] >= PSI_SIGNIFICANT_THRESHOLD
            m["psi_bank_flag"] = bank_flag
            results[band_name][case_name] = m
            print(
                f"{band_name:22s} {case_name:10s} {m['psi']:7.3f} {m['psi_n_bins_used']:5d} "
                f"{m['ks_pvalue']:9.4f} {m['wasserstein_distance']:12.2f}  "
                f"{'YES' if bank_flag else 'no':>9s}  {m['psi_interpretation']}"
            )

    # --- save (same print+JSON+PNG pattern as fairness_audit.py / threshold_metrics.py) ---
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "drift_detection_test.json", "w") as f:
        json.dump(
            {
                "reference_size": int(reference_means.shape[0]),
                "incoming_window_size": N_INCOMING_WINDOW,
                "reference_locations": GOES_TRAINING_LOCATIONS,
                "calibrated_thresholds_available": calibrated_psi_thresholds is not None,
                "by_band": results,
            },
            f,
            indent=2,
        )

    # --- plot: PSI and KS p-value per band, no-drift vs drifted, threshold lines marked ---
    figures_dir = Path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(band_names))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    ax.bar(x - width / 2, [results[b]["no-drift"]["psi"] for b in band_names], width, label="no-drift")
    ax.bar(x + width / 2, [results[b]["drifted"]["psi"] for b in band_names], width, label="drifted")
    ax.axhline(PSI_MODERATE_THRESHOLD, color="orange", linestyle="--", linewidth=0.8, label="banking moderate (0.1)")
    ax.axhline(PSI_SIGNIFICANT_THRESHOLD, color="red", linestyle="--", linewidth=0.8, label="banking significant (0.25)")
    if calibrated_psi_thresholds:
        calibrated_vals = [
            calibrated_psi_thresholds[b]["significant"] if b in calibrated_psi_thresholds else np.nan
            for b in band_names
        ]
        ax.plot(x, calibrated_vals, "gD", markersize=8, label="calibrated significant (Round 26, per-band)")
    ax.set_xticks(x)
    ax.set_xticklabels(band_names, rotation=90)
    ax.set_title("PSI per band - banking convention (lines) vs. domain-calibrated (diamonds)")
    ax.legend(fontsize=8)

    ax = axes[1]
    # floored at 1e-10 for display only (log scale can't plot p=0.0 exactly) - JSON keeps the true value
    ks_pvals_no_drift = [max(results[b]["no-drift"]["ks_pvalue"], 1e-10) for b in band_names]
    ks_pvals_drifted = [max(results[b]["drifted"]["ks_pvalue"], 1e-10) for b in band_names]
    ax.bar(x - width / 2, ks_pvals_no_drift, width, label="no-drift")
    ax.bar(x + width / 2, ks_pvals_drifted, width, label="drifted")
    ax.axhline(KS_P_VALUE_THRESHOLD, color="red", linestyle="--", linewidth=0.8, label="p=0.05")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(band_names, rotation=90)
    ax.set_title("KS p-value per band (log scale, floored at 1e-10 for display)")
    ax.legend(fontsize=8)

    fig.suptitle("Drift detection: no-drift vs. synthetically drifted incoming window")
    fig.tight_layout()
    fig.savefig(figures_dir / "drift_detection_test.png")
    plt.close(fig)

    print("\nsaved results/metrics/drift_detection_test.json and results/figures/drift_detection_test.png")

if __name__ == "__main__":
    main()