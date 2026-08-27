import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

# Imported from banking/credit-risk practice, not validated for this domain (satellite
# band pixel distributions) - see notebooks/00_project_history_strategy.md Round 24 for
# the honest scope call. Kept as the reference baseline for comparison (e.g.
# calibrate_psi_threshold.py measures how wrong this convention is); actual live use
# prefers the calibrated per-band thresholds below when available.
PSI_MODERATE_THRESHOLD = 0.1
PSI_SIGNIFICANT_THRESHOLD = 0.25
KS_P_VALUE_THRESHOLD = 0.05

def load_calibrated_psi_thresholds(
    calibration_path: str = "results/metrics/psi_calibration.json",
) -> dict[str, dict[str, float]] | None:
    """Loads calibrate_psi_threshold.py's empirical per-band thresholds (Round 26):
    100 repeated composition-matched no-drift draws showed the banking-convention 0.25
    has a 57-74% false-positive rate at this project's actual sample size (n=30
    reference / n=20 incoming) - PSI's true no-drift distribution is far more
    heavy-tailed than that convention assumes. Returns {band: {"moderate": p90,
    "significant": p95}}, or None if calibrate_psi_threshold.py hasn't been run yet
    (callers should fall back to the PSI_*_THRESHOLD banking-convention defaults
    above, not fail)."""
    path = Path(calibration_path)
    if not path.exists():
        return None
    with open(path) as f:
        calibration = json.load(f)
    return {
        band: {"moderate": stats["psi_p90"], "significant": stats["calibrated_threshold_p95"]}
        for band, stats in calibration["by_band"].items()
    }

def default_psi_bins(n_reference: int, min_points_per_bin: int = 5) -> int:
    """PSI's bins need enough points each to give stable proportions - verified
    directly (see Round 24/25): with n_bins=10 on a 30-point reference (~3 points/bin),
    PSI read 2.76 on pure random noise from the identical distribution - a clear false
    positive from bin-count/sample-size mismatch, not real drift. This picks a bin
    count that keeps at least `min_points_per_bin` per bin on average, capped at 10."""
    return max(2, min(10, n_reference // min_points_per_bin))

def compute_psi(reference: np.ndarray, incoming: np.ndarray, n_bins: int | None = None) -> float:
    """Population Stability Index. Bins are built from the REFERENCE distribution's
    own quantiles (so each bin holds ~1/n_bins of the reference by construction) -
    this is what gives PSI its tail-sensitivity advantage over KS: a shift confined to
    a minority region still gets its own bin and its own term in the sum, rather than
    being outvoted by wherever the bulk of the data sits. n_bins defaults to
    default_psi_bins(len(reference)) if not given explicitly - see that function's
    docstring for why a fixed default is unsafe across different sample sizes."""
    if n_bins is None:
        n_bins = default_psi_bins(len(reference))
    quantile_edges = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    # open-ended outer edges so any incoming value, even outside today's reference
    # range, still falls into some bin rather than being silently dropped
    bin_edges = quantile_edges.copy()
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    inc_counts, _ = np.histogram(incoming, bins=bin_edges)

    # +1e-6 smoothing: an empty bin would otherwise divide by zero / take log(0) -
    # a tiny constant avoids that without materially changing a real bin's contribution
    ref_pct = ref_counts / ref_counts.sum() + 1e-6
    inc_pct = inc_counts / inc_counts.sum() + 1e-6

    return float(np.sum((inc_pct - ref_pct) * np.log(inc_pct / ref_pct)))

def interpret_psi(
    psi: float,
    low_confidence: bool = False,
    calibrated: bool = False,
    moderate_threshold: float = PSI_MODERATE_THRESHOLD,
    significant_threshold: float = PSI_SIGNIFICANT_THRESHOLD,
) -> str:
    if calibrated:
        suffix = " (domain-calibrated threshold)"
    elif low_confidence:
        suffix = " (low confidence at this sample size)"
    else:
        suffix = ""
    if psi < moderate_threshold:
        return "no significant shift" + suffix
    elif psi < significant_threshold:
        return "moderate shift - worth investigating" + suffix
    return "significant shift" + suffix

def compute_drift_metrics(
    reference: np.ndarray,
    incoming: np.ndarray,
    n_bins: int | None = None,
    psi_moderate_threshold: float | None = None,
    psi_significant_threshold: float | None = None,
) -> dict:
    """All three methods on the same pair of samples.

    IMPORTANT - sampling unit: `reference` and `incoming` must each be one summary
    value PER FRAME (e.g. that frame's mean for one band), not raw per-pixel values.
    Verified directly (Round 24/25): feeding raw pixels violates every method's
    independence assumption (neighboring pixels are spatially correlated, not
    independent draws), which produced a KS p-value of 2.8e-149 on two samples from
    the *identical* true distribution - a false positive from the input shape, not
    real drift. Per-frame summaries, pooled across many frames (a rolling window for
    `incoming`, not a single frame), fixed this for KS. Roles, in order of how much
    weight to give each at realistic small sample sizes (~20-30 frames):
    - KS-test: primary. Verified reliable at this sample size (correctly
      non-significant on pure noise, p=0.86-0.16 across two separate checks).
    - Wasserstein distance: primary-supporting. No pass/fail threshold to break in
      the first place - read as a magnitude/trend, not a binary call.
    - PSI: secondary only. Even with bin count corrected for sample size (see
      default_psi_bins), its true no-drift distribution is heavily right-skewed at
      this project's sample sizes (Round 26: 100 repeated no-drift draws put the
      banking-convention 0.25 threshold's false-positive rate at 57-74%, not the
      intended ~5%) - pass psi_significant_threshold/psi_moderate_threshold (see
      load_calibrated_psi_thresholds) to use the domain-calibrated values instead of
      the banking convention. Kept for the tail-sensitivity it uniquely offers over
      KS, not trusted alone either way.

    psi_moderate_threshold / psi_significant_threshold: override the banking-
    convention defaults (0.1/0.25) - e.g. with a specific band's calibrated p90/p95
    from load_calibrated_psi_thresholds(). None (default) uses the banking-convention
    defaults, e.g. for a band/domain with no calibration run yet."""
    n_bins = n_bins if n_bins is not None else default_psi_bins(len(reference))
    psi = compute_psi(reference, incoming, n_bins)
    calibrated = psi_significant_threshold is not None
    moderate_threshold = psi_moderate_threshold if psi_moderate_threshold is not None else PSI_MODERATE_THRESHOLD
    significant_threshold = (
        psi_significant_threshold if psi_significant_threshold is not None else PSI_SIGNIFICANT_THRESHOLD
    )
    ks_stat, ks_pvalue = ks_2samp(reference, incoming)
    w_dist = wasserstein_distance(reference, incoming)
    return {
        "psi": psi,
        "psi_interpretation": interpret_psi(
            psi,
            low_confidence=len(reference) < 100 and not calibrated,
            calibrated=calibrated,
            moderate_threshold=moderate_threshold,
            significant_threshold=significant_threshold,
        ),
        "psi_n_bins_used": n_bins,
        "psi_moderate_threshold_used": moderate_threshold,
        "psi_significant_threshold_used": significant_threshold,
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_pvalue),
        "ks_drift_flag": bool(ks_pvalue < KS_P_VALUE_THRESHOLD),
        "wasserstein_distance": float(w_dist),
    }

if __name__ == "__main__":
    # Verification against the hand-computed toy examples from the design discussion -
    # confirms the implementation matches the manual walkthrough before trusting it
    # on real data.
    print("=== KS-test toy example (expect D=1.0, complete separation) ===")
    a = np.array([10, 11, 12, 12, 13])
    b = np.array([20, 21, 22, 22, 23])
    stat, pvalue = ks_2samp(a, b)
    print(f"D={stat:.4f} (expected 1.0)  p-value={pvalue:.6f}")

    print("\n=== Wasserstein toy example - drifted (expect distance=10.0) ===")
    w = wasserstein_distance(a, b)
    print(f"distance={w:.4f} (expected 10.0)")

    print("\n=== Wasserstein toy example - no drift (expect distance=0.4) ===")
    a2 = np.array([10, 11, 12, 12, 13])
    b2 = np.array([9, 11, 12, 12, 13])
    w2 = wasserstein_distance(a2, b2)
    print(f"distance={w2:.4f} (expected 0.4)")

    print("\n=== PSI toy example (expect PSI=1.30, hand-computed) ===")
    ref = np.array([10, 11, 11, 12, 12, 12, 13, 13, 14, 15])
    inc = np.array([12, 13, 13, 14, 14, 14, 15, 15, 16, 17])
    psi = compute_psi(ref, inc, n_bins=2)
    print(f"PSI={psi:.4f} (expected ~1.30)  interpretation: {interpret_psi(psi)}")

    print("\n=== Full compute_drift_metrics() on the drifted pair ===")
    print(compute_drift_metrics(a, b, n_bins=2))