# Model Card: Satellite Precipitation Nowcasting (ConvLSTM + U-Net)

**Version:** as of Round 26 (see `notebooks/00_project_history_strategy.md` for full history, local-only/gitignored)
**Author:** Olivier Liu
**Status:** portfolio / research project — **not validated for operational deployment**

## 1. Model details

- **Task:** predict 30-minute-ahead precipitation (GPM-IMERG, mm/hr) from 3 timesteps (10 min apart) of 16-band geostationary satellite imagery.
- **Inputs:** 48 channels (3 frames x 16 bands), per-satellite band-aligned to a shared canonical wavelength order (`src/data/band_alignment.py`) so the same channel index means the same physical band across GOES-16 ABI, Himawari-8/9 AHI, and Meteosat FCI. Per-band, per-satellite z-score standardized.
- **Target:** GPM-IMERG precipitation, `log1p`-transformed for training (heavy-tailed, zero-inflated distribution — 84.6% of pixels near-zero).
- **Architecture:** ConvLSTM front-end (recurrent + convolutional, extracts motion across the 3 input frames) feeding a U-Net (`src/models/convlstm.py`, `src/models/unet.py`). Dropout2d (rate 0.2) at the bottleneck and first `depth-1` decoder stages — used both as a training-time regularizer and, kept active at inference, as an epistemic-uncertainty estimator (MC-Dropout).
- **Loss:** weighted MSE, `weight = 1 + expm1(target)` (raw-mm-space weighting on rare heavy-rain pixels — see Section 6, this is a corrected version of an earlier, weaker implementation).
- **Training:** Adam, `ReduceLROnPlateau` LR scheduling, gradient clipping, weight decay, early stopping on a smoothed validation RMSE.

## 2. Intended use

This model was built as a **portfolio demonstration of trustworthy-AI process** (uncertainty quantification, explainability, fairness auditing, transparent documentation) applied to a real satellite-precipitation-nowcasting problem (Solafune competition data), for a career-transition application (space instrumentation → data science/AI). It is explicitly **not** a competition leaderboard entry — the project deliberately prioritized building and documenting these trustworthy-AI pillars over maximizing leaderboard rank.

**Appropriate uses:** demonstrating the ML/trustworthy-AI workflow (data pipeline, uncertainty, explainability, fairness auditing, honest iteration); as a reference implementation for how to audit a geophysical regression model.

## 3. Out-of-scope uses

- **Real-world flood early warning without further validation.** Section 6 below documents that this model, even after a significant fix, still misses most heavy-rain events on average and fails close to entirely in at least one class of region. Using it as-is for actual warning decisions would be irresponsible.
- **Any life-safety-critical decision-making.**
- **Deployment in a climate/region not represented in the ~20 training locations**, without re-evaluating generalization first (see Section 8).

## 4. Training data

- ~20 locations globally, sourced from 3 different geostationary satellites, each satellite covering a fixed, non-overlapping region (GOES: Americas; Himawari: Asia-Pacific; Meteosat: Europe/Africa/Middle East). ~40,700 total samples.
- Known data-volume imbalance across satellites: meteosat 17,222 rows, himawari 13,192, goes 10,272 — never separately tested for its own effect on model quality.
- A handful of raw files ship fewer than 16 bands; excluded from training (`exclude_known_bad_rows`), zero-padded at inference time (eval set can't skip rows).

## 5. Evaluation — disaggregated by group (fairness audit, Round 14)

Standard aggregate metrics can hide subgroup-specific problems, so performance is reported per location and per satellite, not just pooled. Full results: `results/metrics/fairness_audit.json`.

| location | satellite | RMSE (mm/hr) | NRMSE | mean bias |
|---|---|---|---|---|
| central_vietnam | himawari | 2.11 | 4.03 | **-0.31** (largest under-prediction) |
| bahia_blanca | goes | 1.36 | 3.50 | -0.12 |
| florida | goes | 1.15 | 3.51 | -0.09 |
| borno_state | meteosat | 0.74 | 4.57 | +0.04 |
| friuli_venezia_giulia | meteosat | 0.73 | 5.48 | +0.02 |
| gaza_province | meteosat | 0.67 | 6.46 | -0.04 |
| dhaka | himawari | 0.03 | 110.4 (artifact — near-zero rain in this val set, not a real signal) | +0.01 |

**Finding:** no evidence of a satellite-source fairness problem — the apparent meteosat NRMSE pattern is explained by those locations happening to be the driest in this val split (rainfall amount correlates with RMSE at r=0.97, with NRMSE at r=-0.77 across locations), not by anything satellite-specific. The one real, verified disparity: **the model under-predicts most in the wettest location (central_vietnam)** — consistent with a general property of MSE-style losses being conservative on rare extreme values, not evidence of discriminatory treatment of that region specifically.

## 6. Detection-capability evaluation (POD/FAR/CSI) — the most important finding in this project

RMSE/NRMSE/bias, above, all measure continuous-value error — they cannot tell you whether the model actually detects dangerous rain events, which is the real question for a flood-warning use case. Threshold verification metrics (`src/threshold_metrics.py`) fill that gap: POD (probability of detection), FAR (false alarm ratio), CSI (critical success index / IoU on a binary rain mask), at WMO-style light (2.5mm/hr) and heavy (7.5mm/hr) rain thresholds.

### 6.1 Original finding (Round 16): heavy-rain detection was essentially zero, everywhere

| location | POD @ >=7.5mm/hr | FAR @ >=7.5mm/hr | real events in val set |
|---|---|---|---|
| bahia_blanca | 0.003 | 0.937 | 34,530 |
| borno_state | 0.002 | 0.859 | 6,889 |
| central_vietnam | 0.004 | 0.303 | 39,494 |
| florida | 0.003 | 0.915 | 15,587 |
| friuli_venezia_giulia | 0.000 | — | 6,012 |
| gaza_province | 0.000 | — | 4,499 |

Despite thousands of real heavy-rain pixels in the validation set, the model correctly flagged almost none of them, at every location tested. **A flood-warning tool with this detection rate would almost never sound the alarm for the events it exists to catch.**

### 6.2 Root cause and fix (Rounds 14, 17)

The training loss (`weighted_mse_loss`, meant to up-weight rare heavy-rain pixels via `weight = 1 + target`) was, due to an implementation detail, computing that weight on the already-`log1p`-compressed target rather than the raw millimeter value — a 50mm/hr pixel was being weighted ~4.9x instead of the intended ~51x. Fixed: `weight = 1 + expm1(target)`, recovering the true mm value while keeping `log1p` on the target/prediction for training stability.

### 6.3 Verification (Rounds 17-19) — real improvement, not fully closed, one important methodological caveat

**Round 17 (valid, controlled, same-locations before/after comparison):** heavy-rain POD improved from ~0 to 0.003-0.166 at 5 of 7 original val locations.

**Round 19 (k-fold, all 20 locations, new-loss checkpoints only):** mean heavy-rain POD 0.189 (std 0.128) across 5 folds — 4 of 5 folds show substantial, genuine detection capability (0.144-0.398).

**Important caveat, stated explicitly rather than glossed over:** the Round 19 k-fold result is *not* a directly matched comparison against the Round 16 baseline — the baseline was measured on the fixed 7 locations, the k-fold result pools 5 different checkpoints across all 20 locations. **No k-fold run exists yet for the old, buggy loss**, so a fully matched before/after comparison across the whole dataset has not been performed. Confidence that the fix genuinely helps rests on Round 17's valid single-split comparison, reinforced (not proven) by Round 19's generalization check — not on an exhaustive, matched k-fold-vs-k-fold test.

**Two things the fix does *not* solve:**
- **It's uneven.** One fold (france, friuli_venezia_giulia) shows POD=0.000 at the heavy threshold even after the fix — reproducing, independently, the same failure Round 17 found for friuli_venezia_giulia specifically. This looks like a real, reproducible limitation for very dry, heavy-rain-scarce regions, likely a data-scarcity/climate-generalization problem, not something a global reweighting fix resolves.
- **The false-alarm tradeoff is real.** Mean FAR at the heavy threshold after the fix is 0.718 — when the model does call heavy rain, it's wrong about 72% of the time on average. A less conservative model catches more real events but also raises more false alarms.

**Bottom line: even after the fix, mean heavy-rain POD is 0.189, far from a level that would justify operational use.** This is the single most important limitation of this model.

## 7. Uncertainty quantification

**Epistemic uncertainty:** MC-Dropout (`src/mc_dropout_inference.py`) — 30 stochastic forward passes with dropout kept active at inference, mean/std over the passes. Sanity-checked (MC-mean vs. a single deterministic pass agree closely) and spatially validated (uncertainty concentrates where there's real rain structure, not scattered arbitrarily).

**Aleatoric uncertainty: not covered.** MC-Dropout only estimates model uncertainty from limited training data, not inherent noise in the observation itself. Would require a different approach (e.g. a Gaussian NLL loss or quantile regression) — not built in this project. Explicitly named as an open gap, not silently omitted.

## 8. Explainability

**Global, band-level (permutation importance, Round 13):** shuffling each of the 13 cross-satellite-aligned bands and measuring RMSE degradation on the frozen model. `co2_13.3um` dominates (importance +3.85, baseline RMSE 1.14 -> 4.99 when shuffled) — a surprising result, since water-vapor bands are the more standard meteorological precipitation indicator and an external reference's own EDA found those dominant instead.

**Investigation (Rounds 13-14):** ruled out a band-mapping bug (hand-verified). Re-ran the CO2 check separately per satellite (Round 14) — importance was large and positive across all three satellites (GOES +4.12, Himawari +1.19, Meteosat +4.53), arguing against a single-satellite artifact/leakage explanation and toward a genuine physical signal: the CO2-absorption channel is a standard proxy for cloud-top height, itself an indicator of deep convection.

**Local, spatial (Integrated Gradients, Round 15):** per-prediction attribution via Captum, zero baseline (meaningful here — standardized zero equals the per-band training mean, a genuine "typical atmosphere" reference). Attribution correctly concentrates on real storm cells across multiple examples (a real trust check). Refined the CO2 finding: CO2 dominates the *local* attribution only in the highest-predicted-total examples; most examples are instead led by `cloud_particle_2.2um` (positive) / `red_vis_0.64um` (negative) — a hypothesis (CO2 reliance scales with predicted storm magnitude), not a confirmed conclusion (n=7).

**Residual, unresolved risk:** a model calibrated on the CO2 cue for its training regions' climates has no guarantee that calibration holds for a genuinely new climate at deployment.

## 9. Deployment & monitoring

**ONNX export and TensorRT (Rounds 21-22).** Exported to ONNX (opset 18), verified numerically against the PyTorch model (max abs diff within tolerance), then benchmarked. FP32/FP16 TensorRT engines built and benchmarked on a real Jetson Orin Nano — FP16 ~5.2x faster than the Mac CPU baseline. Sustained-load validation (60s, `tegrastats` + `trtexec`'s own stats measured in parallel, independently) confirmed no thermal throttling. ONNX-vs-TensorRT-FP16 accuracy verified via `polygraphy`.

**Streaming simulation (Round 23).** `src/simulate_streaming_inference.py` reconstructs the true individual-frame stream (not the pre-packaged training windows) and runs real-time-style inference with a rolling buffer. Input-data monitoring (per-frame raw stats) caught a real corrupted frame organically, before the resulting bad prediction printed — a genuine, not staged, validation of the monitoring.

**Data-drift detection (Rounds 24-26).** `src/drift_detection.py` — KS-test (primary), PSI (secondary), Wasserstein distance (complementary magnitude signal), computed per band against a precomputed, stratified reference sample (`src/build_drift_reference.py`) built from training-only locations. Fixed a real methodological bug along the way: comparing raw pixels directly violates the independence assumption every method relies on (neighboring pixels are spatially correlated, not independent draws) — confirmed via a controlled synthetic experiment, fixed by reducing each frame to one summary value per band before comparison. Wired into the live streaming buffer, checking periodically once the rolling window fills and printing an explicit "flag for investigation, not automatic action" alert rather than any automated response.

**PSI threshold empirically calibrated (Round 26).** PSI's initial thresholds (0.1/0.25) were an unvalidated import from banking/credit-risk practice. 100 repeated, composition-matched no-drift resampling trials showed the borrowed 0.25 threshold had a **57-74% false-positive rate** at this project's actual sample size (n=30 reference / n=20 incoming) — replaced with domain-calibrated per-band thresholds in the live system; the banking convention is kept only as an explicit comparison baseline, not deleted.

**What's still open here, named rather than silently left out:**
- No prediction monitoring (tracking the model's own output distribution over time — distinct from input-data drift).
- No held-out-in-time testing — every evaluation, including all drift-detection tests, uses data from within the training period; "the future" has never actually been simulated.
- Drift detection has only been validated against cross-location differences and a synthetic perturbation, not genuine temporal drift within one location over real time — the actual failure mode it exists to catch in deployment.
- A real, unresolved tension: the reference sample is deliberately stratified 50/50 rainy/clear for representativeness, while real incoming data would follow its natural, mostly-clear base rate — reference and live composition won't actually match by design.
- No formal fault-injection test suite (Round 23's catch was organic, not constructed), no long-running soak test, no packaged reproducible deployment bundle, no ground-truth follow-up mechanism (retroactively scoring a "deployed" prediction once real IMERG data for that time/place is later published).

## 10. Known limitations, summarized

1. **Heavy-rain detection is far from adequate even after the fix** (mean POD 0.189) — see Section 6. The single biggest reason this model is not deployment-ready.
2. **Uneven benefit from the loss fix** — very dry, heavy-rain-scarce regions (e.g. friuli_venezia_giulia) show no improvement, reproduced independently across two different experiments.
3. **The fix's verification has a real, named gap** — no matched k-fold comparison against the old loss exists; confidence is reasonable but not exhaustively proven.
4. **No aleatoric uncertainty.**
5. **Largest bias (systematic under-prediction) occurs in the wettest, highest-flood-risk region** (central_vietnam) — general property of the loss family, not fully resolved.
6. **Not tested on a genuinely unseen climate/region, nor on genuinely future-in-time data** — all evaluation, including k-fold and every drift-detection test, stays within the ~20 training-adjacent locations and the training time period.
7. **Small validation samples for the heaviest rain events at some locations** (e.g. gaza_province: 4,499 heavy-rain pixels) — statistical confidence at the extreme tail is limited.
8. **Training-data volume imbalance across satellites** (10,272-17,222 rows) never isolated as its own variable.
9. **Drift detection is unvalidated against real temporal drift**, and its reference sample's composition doesn't match real incoming data's natural composition by design — see Section 9.

## 11. Ethical considerations

The competition's own motivation is equitable flash-flood early warning for regions with thin ground-based weather infrastructure — often the same regions with the least alternative means of warning. Section 5 found no evidence of *discriminatory* treatment by region/satellite in continuous-error terms. However, Section 6 is the more operationally important finding for this equity goal: **the model's core weakness (heavy-rain detection) directly undermines the use case it would need to serve for exactly the populations the competition is motivated by** — this is a limitation of capability, not of fairness in the narrow technical sense, but it matters more in practice.

## 12. Recommendations for anyone extending this work

- Do not deploy for real warning use without closing the heavy-rain-detection gap (Section 6) substantially further.
- If pursuing operational use, prioritize: (a) the missing old-loss k-fold comparison, (b) a targeted investigation/fix for the friuli_venezia_giulia-style failure mode, (c) aleatoric uncertainty, (d) evaluation on at least one genuinely held-out climate/region, (e) evaluation on genuinely held-out-in-time data, (f) prediction monitoring and resolving the reference/live composition mismatch (Section 9).
- See `notebooks/00_project_history_strategy.md` (local, gitignored) for the full experimental history, including negative and inconclusive results.