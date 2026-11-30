# Satellite Precipitation Nowcasting

Predicting rainfall from geostationary satellite imagery for flash-flood early warning in regions without ground radar, from data exploration to a trustworthy-AI audit and a model benchmarked on a Jetson Orin Nano.

> **Status (Oct 2026):** portfolio project, not a competition entry — the trustworthy-AI and deployment work (data pipeline through drift detection, 26 rounds) is complete. The headline limitation is still open: see [Limitations](#limitations).

## Problem

Flash-flood early-warning systems need rainfall estimates in regions with thin or no ground-based weather radar — a "data desert." This project predicts the next 10 minutes of real GPM-IMERG rainfall from the previous 30 minutes of three geostationary satellites' imagery (GOES, Himawari, Meteosat), and spends most of its effort verifying the result is actually trustworthy enough to act on, not just accurate on average.

## Data

- **Source:** [Solafune Precipitation Nowcasting competition](https://solafune.com/), files placed in `data/raw/train_dataset_.../` and `data/raw/evaluation_dataset_.../` (not tracked by git)
- `train_dataset.csv`: ~40,700 rows across ~20 locations and 3 satellites, each non-overlapping (GOES: Americas, Himawari: Asia-Pacific, Meteosat: Europe/Africa/Middle East). Each row is 3 timesteps (10 min apart) × 16 bands, labelled with the real GPM-IMERG rainfall 10 minutes later
- `evaluation_target.csv` / eval dataset: the real Solafune eval set, 29,090 samples / 18 locations. Imagery is shipped, **ground truth is not** — used only for the leaderboard submission
- Current model inputs: all 16 bands per satellite, reordered onto 13 shared canonical wavelengths plus 3 satellite-specific trailing bands (`src/data/band_alignment.py`), so channel *k* means the same physical band regardless of which satellite a sample came from
- Known, never-isolated imbalance: meteosat 17,222 rows, himawari 13,192, goes 10,272

## Evaluation protocol

All reported numbers come from `train_dataset.csv`, split by **location**, not row or timestamp:

```
20 locations, 3 satellites, non-overlapping regions
|<------------- 13 locations: train -------------->|<--- 7 locations: held-out val --->|
      fit model, checkpoint on smoothed val RMSE          reported once per round,
                                                            never trained on
```

- **Split unit:** location — a location's samples never appear on both sides, in either the primary split or the k-fold check below
- **Why geographic, not random or time-based:** the real deployment question is generalizing to an unseen region (the "data desert" framing), not interpolating within a region already seen — confirmed by a public reference solution whose chronological, same-location split read ~1.18 val RMSE but scored 0.69 on the real leaderboard, nearly half
- **Primary split:** 7 locations held out (`bahia_blanca`, `florida`, `dhaka`, `central_vietnam`, `borno_state`, `friuli_venezia_giulia`, `gaza_province`), 13 for training — used for every single-split result below
- **Robustness check:** `GroupKFold`, 5 folds across all ~20 locations, confirming the single 7-location split is noisy on its own (mean RMSE 1.13, std 0.26, fold range 0.67–1.46)
- **Thresholds:** WMO-style 2.5 mm/hr (light) and 7.5 mm/hr (heavy rain) for POD / FAR / CSI, computed per location and per satellite
- **Metric level:** per-pixel, aggregated per location/satellite (fairness audit) and over the full split (RMSE)

## Results

Single-split and 5-fold results (`results/metrics/`), `convlstm_unet` unless noted:

| Model | Split | RMSE (mm/hr) | Heavy-rain POD (≥7.5mm/hr) | Heavy-rain FAR |
|---|---|---|---|---|
| Zero baseline (always predict 0) | val, 7-loc | 1.386 | 0.000 | — |
| U-Net | val, 7-loc | 1.243 | ~0 | — |
| ConvLSTM+U-Net, buggy loss | val, 7-loc | 1.152 | 0.000–0.004 | 0.30–0.94 |
| | **leaderboard** | **0.749** | — | — |
| ConvLSTM+U-Net + dropout, buggy loss *(current default checkpoint)* | val, 7-loc | 1.144 | ~0 | — |
| | **leaderboard** | **0.707** | — | — |
| ConvLSTM+U-Net, loss-weighting fix | val, 7-loc | 1.172 | 0.003–0.166 | 0.30–1.00 |
| | 5-fold CV, 20 loc | 1.133 ± 0.262 | **0.189 ± 0.128** | 0.718 (mean) |

**What this says:**

- RMSE alone hid the real problem. Pre-fix, heavy-rain POD was 0.000–0.004 at every location and satellite, despite tens of thousands of real heavy-rain pixels in the validation set — the exact event this tool exists to catch, missed almost entirely
- The root cause was a one-line bug: the loss's rain-upweighting term was computed on the `log1p`-transformed target instead of raw millimeters, so a 50mm pixel got ~5× weight instead of the intended ~51×. Fixed via `expm1` (`src/losses.py`)
- The fix is real and verified, not fully proven. The one clean, matched before/after comparison (same 7 locations, only the loss changed) shows real improvement; the 5-fold result shows that improvement generalizing across the dataset's diversity — but no k-fold run exists for the *old* loss, so there's no fully matched k-fold-vs-k-fold delta
- **Even after the fix, mean heavy-rain POD is 0.189 — the model still misses roughly 4 in 5 heavy-rain events on average.** Not solved
- The two leaderboard-validated checkpoints both predate the loss fix; the fixed checkpoint has never been submitted, so its real external score is unknown
- Two very dry locations (`friuli_venezia_giulia`, `gaza_province`) show no improvement from the fix, reproduced independently in the k-fold run — read as a data-scarcity/climate-generalization limit, not an inconsistent fix

## Project structure

```
src/
  data/
    io.py                raster I/O, annotation loading, known-bad-file exclusion
    band_alignment.py    per-satellite band reordering onto 13 shared canonical wavelengths
    preprocessing.py     resize to the 41x41 target grid, per-band standardization
    dataset.py           PrecipitationDataset - 3 frames -> 48-channel tensor, log1p target
    split.py             by-location train/val split
  models/
    baseline.py          ZeroBaseline - always predicts 0 rain, the sanity floor
    unet.py               U-Net, depth=3, dropout at bottleneck + early decoder stages
    convlstm.py           ConvLSTM front-end feeding the same U-Net decoder
  losses.py               weighted MSE - weight = 1 + expm1(target), recovers raw mm
  train.py / train_kfold.py / train_loss_fix_ablation.py
                          single-split training, GroupKFold CV, isolated loss-fix ablation
  fairness_audit.py       per-location/per-satellite RMSE, NRMSE, signed bias
  threshold_metrics.py / threshold_metrics_kfold.py
                          POD/FAR/CSI at WMO light/heavy-rain thresholds, single-split + k-fold
  permutation_importance.py   global band importance (shuffle-and-measure)
  integrated_gradients.py     local, per-example spatial/band attribution (Captum)
  mc_dropout_inference.py     epistemic uncertainty via MC-Dropout
  export_onnx.py               ONNX export + numerical verification vs PyTorch
  simulate_streaming_inference.py
                          frame-by-frame rolling-buffer inference, drift-check wired in
  drift_detection.py / build_drift_reference.py / calibrate_psi_threshold.py
                          data-drift monitoring - KS-test, PSI, Wasserstein
  generate_submission.py  real Solafune eval-set GeoTIFF predictions
  evaluate_ensemble.py    U-Net + ConvLSTM equal-weight ensemble check (negative result)
notebooks/
  01_exploration.ipynb              EDA
  00_project_history_strategy.md    round-by-round experiment log, 26 rounds (local only, gitignored)
configs/
  config.yaml             data paths, band lists, split locations, model/training hyperparameters
models/                   checkpoints + ONNX bundle (gitignored, kept locally)
results/
  figures/, metrics/      tracked JSON/PNG outputs from every audit/explainability/uncertainty/drift script
MODEL_CARD.md             external-facing model card, Sections 1-12
```

## How to run

Conda env, Python 3.10 (`environment.yml`): pytorch, torchvision, rasterio, gdal, scikit-learn, captum, onnx, onnxruntime, onnxscript.

```bash
# from the repo root, with the env activated
python -m src.train                    # single-split training (unet | convlstm_unet, config-switchable)
python -m src.train_kfold              # 5-fold GroupKFold across ~20 locations
python -m src.fairness_audit           # per-location/per-satellite RMSE, NRMSE, bias
python -m src.threshold_metrics        # POD/FAR/CSI at WMO light/heavy-rain thresholds
python -m src.permutation_importance   # global band importance
python -m src.integrated_gradients     # local spatial/band attribution
python -m src.mc_dropout_inference     # epistemic uncertainty
python -m src.export_onnx              # ONNX export + verification vs PyTorch
python -m src.simulate_streaming_inference --location bahia_blanca   # rolling-buffer inference + drift checks
```

Outputs: `results/metrics/*.json`, `results/figures/*.png`, checkpoints in `models/` (all gitignored).

## Edge deployment

The loss-fix checkpoint exports to ONNX (opset 18, verified numerically against PyTorch, max abs. difference ~0.000002) and runs as FP32/FP16 TensorRT engines on a real Jetson Orin Nano: FP16 mean latency **0.86 ms**, ~5.2× faster than the Mac CPU baseline (4.47 ms), with no thermal throttling over a 60-second sustained-load test (confirmed via `tegrastats` and TensorRT's own stats, independently). `src/simulate_streaming_inference.py` reconstructs the true per-frame stream (not the pre-packaged training windows) and wires in live data-drift checks (KS-test primary, PSI/Wasserstein alongside) against a stratified reference sample. See `MODEL_CARD.md` Section 9 for the full deployment/monitoring writeup, including what's still open (no prediction/output monitoring, no held-out-in-time testing, no genuine temporal-drift test).

## Limitations

- **Heavy-rain detection is still far from adequate even after the fix** — mean POD 0.189 across 5-fold CV. The single biggest reason this isn't deployment-ready
- **The fix's verification has a real, named gap** — no matched k-fold run exists for the old, buggy loss, so confidence rests on one valid single-split comparison plus a generalization check, not an exhaustive k-fold-vs-k-fold proof
- **Uneven benefit** — very dry, heavy-rain-scarce regions (`friuli_venezia_giulia`, `gaza_province`) show no improvement, reproduced independently across two different experiments
- **No aleatoric uncertainty** — MC-Dropout covers epistemic uncertainty only, and there's no formal interval-calibration check, only a directional correlation with intensity
- **Largest systematic bias sits in the wettest, highest-flood-risk location** (`central_vietnam`) — a general property of MSE-style losses on zero-inflated data, not fully resolved
- **Not tested on a genuinely unseen climate/region, nor on genuinely future-in-time data** — all evaluation, including every drift-detection test, stays within the ~20 training-adjacent locations and the training time period
- **Training-data volume imbalance across satellites** (10,272–17,222 rows) never isolated as its own variable
- **Drift detection is unvalidated against real temporal drift** — every test compares different locations or a synthetic perturbation, never the same location's distribution at two real points in time; the reference sample's composition also doesn't match a real incoming stream's natural, mostly-clear base rate
