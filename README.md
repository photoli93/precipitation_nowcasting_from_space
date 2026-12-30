# Satellite Precipitation Nowcasting

Predicting rainfall from geostationary satellite imagery for flash-flood early warning in regions without ground radar, from data exploration to a trustworthy-AI audit and a model benchmarked on a Jetson Orin Nano.

> **Status (Oct 2026):** portfolio project, not a competition entry — the trustworthy-AI and deployment work (data pipeline through drift detection, 26 rounds) is complete. The headline limitation is still open: see [Limitations](#limitations).
>
> **Dec 2026:** the model is being extended to **federated learning** with Flower, one client per satellite, benchmarked against centralized and local-only training: see [Federated learning (in progress)](#federated-learning-in-progress).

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
  train_groupnorm.py      centralized GroupNorm run, same recipe as the BatchNorm reference
  federated/
    partition.py          one client per satellite, no example shared between clients
    task.py               data loaders, local training (FedProx proximal term), lr schedule
    client_app.py         Flower ClientApp: local training on one satellite's data
    server_app.py         Flower ServerApp: FedAvg / FedProx, server-side evaluation, checkpoints
    run_simulation.py     local simulation of the 3 clients (Ray backend)
    train_local_only.py   local-only baseline, one model per satellite
    compare_runs.py       per-satellite RMSE / CSI / FAR table across all runs
docs/learning/            technical notes: project status, FedAvg basics, non-IID and GroupNorm, CAFEIN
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

Conda env, Python 3.10 (`environment.yml`): pytorch, torchvision, rasterio, gdal, scikit-learn, captum, onnx, onnxruntime, onnxscript, flwr[simulation] 1.30 (the last Flower line supporting Python 3.10, the version on Jetson JetPack 6).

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

# federated learning (run from a path without spaces: Ray workers break on them)
python -m src.federated.run_simulation --smoke-test                                  # 2 rounds on random tensors, seconds
python -m src.federated.run_simulation --strategy fedavg --lr-decay-every 5          # 15 rounds x 2 local epochs
python -m src.federated.run_simulation --strategy fedprox --mu 0.01 --lr-decay-every 5
python -m src.federated.train_local_only                                             # one model per satellite
python -m src.federated.compare_runs                                                 # per-satellite comparison table
```

Outputs: `results/metrics/*.json`, `results/figures/*.png`, checkpoints in `models/` (all gitignored).

## Edge deployment

The loss-fix checkpoint exports to ONNX (opset 18, verified numerically against PyTorch, max abs. difference ~0.000002) and runs as FP32/FP16 TensorRT engines on a real Jetson Orin Nano: FP16 mean latency **0.86 ms**, ~5.2× faster than the Mac CPU baseline (4.47 ms), with no thermal throttling over a 60-second sustained-load test (confirmed via `tegrastats` and TensorRT's own stats, independently). `src/simulate_streaming_inference.py` reconstructs the true per-frame stream (not the pre-packaged training windows) and wires in live data-drift checks (KS-test primary, PSI/Wasserstein alongside) against a stratified reference sample. See `MODEL_CARD.md` Section 9 for the full deployment/monitoring writeup, including what's still open (no prediction/output monitoring, no held-out-in-time testing, no genuine temporal-drift test).

## Federated learning (in progress)

> **Status (Dec 2026):** federated training works **in simulation** and is benchmarked per client. Real deployment on hardware (Mac + NVIDIA Jetson), communication security and differential privacy are the next steps; see [Roadmap](#roadmap).

**Question:** if each satellite operator kept its imagery on its own premises, could they still train one shared model, and would every operator gain from it?

**Setup:** the model is trained with [Flower](https://flower.ai/) 1.30 (ClientApp / ServerApp, simulation engine), with **one client per satellite**. This is a natural, strongly non-IID split: different sensors and spectral bands (feature skew), different climates and rain intensities, and different data volumes (7,338 / 10,266 / 12,953 training samples for GOES / Himawari / Meteosat). Every model below is scored on the same 7 held-out validation locations, per satellite.

```mermaid
flowchart TB
    subgraph server["Server: Flower ServerApp"]
        direction LR
        agg["Aggregation<br/>FedAvg / FedProx<br/>weighted by n_k"]
        ev["Evaluation<br/>7 held-out locations,<br/>per satellite"]
        agg --> ev
    end
    subgraph clients["Clients: data stays local"]
        direction LR
        goes["GOES<br/>ClientApp<br/>7,338 samples"]
        him["Himawari<br/>ClientApp<br/>10,266 samples"]
        met["Meteosat<br/>ClientApp<br/>12,953 samples"]
        goes ~~~ him ~~~ met
    end
    server <-- "↓ global weights, lr, mu<br/>↑ local weights, n_k" --> clients
    classDef srv fill:#dbe8f7,stroke:#1a4f8b,stroke-width:2px,color:#0b2545
    classDef cli fill:#e3f3e6,stroke:#2e7d32,stroke-width:2px,color:#0f3d14
    class agg,ev srv
    class goes,him,met cli
    style server fill:#f4f8fd,stroke:#1a4f8b,stroke-width:2px,color:#0b2545
    style clients fill:#f3faf4,stroke:#2e7d32,stroke-width:2px,color:#0f3d14
    linkStyle 0 stroke:#1a4f8b,stroke-width:2px
```

Raw imagery never leaves a client: only model weights and the number of training examples travel each round. 15 rounds × 2 local epochs, learning rate halved every 5 rounds.

**Prerequisite, GroupNorm instead of BatchNorm:** BatchNorm running statistics are averaged across clients whose input distributions differ, which breaks FedAvg on non-IID data. Normalization is now configurable (`norm: batch | group` in `configs/config.yaml`). In centralized training, GroupNorm (8 groups) does not degrade the model and improves heavy-rain detection: val RMSE 1.106 / 1.137 over 2 seeds vs 1.172 for BatchNorm, heavy-rain CSI up from 0.095 to 0.19 on GOES and from 0.110 to 0.16-0.19 on Himawari, Meteosat unchanged (single-seed BatchNorm reference).

### Results per satellite

RMSE (mm/hr, lower is better), raw RMSE of each saved checkpoint, from `python -m src.federated.compare_runs`:

| Model | GOES | Himawari | Meteosat | Overall |
|---|---|---|---|---|
| Predict zero | 1.605 | 1.759 | 0.817 | 1.386 |
| Centralized, BatchNorm | 1.307 | 1.406 | 0.841 | 1.168 |
| **Centralized, GroupNorm** (upper bound) | **1.225** | **1.347** | **0.766** | **1.098** |
| FedAvg | 1.278 | 1.513 | 1.041 | 1.262 |
| FedProx, mu = 0.01 | 1.281 | 1.526 | 1.021 | 1.260 |
| **Local only** (each satellite alone, lower bound) | 1.293 | 1.352 | 0.809 | 1.135 |

Heavy-rain CSI (≥ 7.5 mm/hr, higher is better) and false-alarm ratio:

| Model | GOES CSI | Himawari CSI | Meteosat CSI | Meteosat FAR |
|---|---|---|---|---|
| Centralized, GroupNorm | **0.185** | 0.194 | 0.036 | 0.890 |
| FedAvg | 0.115 | 0.036 | 0.070 | 0.903 |
| FedProx, mu = 0.01 | 0.148 | 0.001 | **0.073** | 0.893 |
| Local only | 0.182 | **0.218** | 0.011 | 0.933 |

Full tables (CSI at 2.5 mm/hr, FAR for every model): [`results/metrics/federated_comparison.md`](results/metrics/federated_comparison.md).

**What this says:**

- **Pooling the data helps every operator:** centralized GroupNorm beats each satellite's local-only model on all three clients (overall RMSE 1.098 vs 1.135), so there is knowledge worth sharing across satellites.
- **Plain FedAvg does not capture that gain on this non-IID split.** It ties local-only training on GOES and falls below it on Himawari (RMSE 1.51 vs 1.35, heavy-rain CSI 0.04 vs 0.22) and Meteosat (1.04 vs 0.81). One global model averaged across such different clients flattens Himawari's extreme rain and over-predicts rain in Meteosat's dry regions. FedProx with mu = 0.01 does not change this, which points to a conflict between the clients' objectives rather than client drift alone.
- **The one federated gain is on rare events:** Meteosat alone almost never sees heavy rain (CSI 0.011) and reaches 0.07 when federated, at the cost of a 0.90 false-alarm ratio. Cross-evaluation also suggests GOES and Himawari behave like similar domains while Meteosat is an outlier (Himawari's local model scores well on GOES locations, Meteosat's scores near zero elsewhere), which motivates personalized or clustered federated learning as a next step.
- **The learning rate mattered more than the algorithm:** with a constant learning rate, FedAvg's best model was its round-1 model, which almost never predicted heavy rain (heavy-rain CSI 0 on every satellite). A round-based decay fixed it.

### Implemented vs planned

| | Status |
|---|---|
| Flower 1.30 simulation, one client per satellite, leak-free partitioning (tested) | Done |
| FedAvg and FedProx, round-based learning-rate decay, server-side evaluation per satellite | Done |
| Centralized and local-only baselines, per-satellite comparison table | Done |
| Configurable BatchNorm / GroupNorm, checkpoints of both kinds load automatically | Done |
| Real deployment: Flower SuperLink on a Mac, SuperNodes on a Mac and an NVIDIA Jetson | Planned |
| Round time, bytes exchanged, Mac vs Jetson training time, client disconnection | Planned |
| Mutual TLS with a private certificate authority, SuperNode authentication | Planned |
| Threat model | Planned |
| Differential privacy: example-level (Opacus) and client-level (Flower), epsilon / accuracy trade-off | Planned |
| Secure aggregation, personalization, FedAdam, homomorphic encryption | Backlog |

### Roadmap

| Target | Step |
|---|---|
| Dec 19, 2026 | First real federated round: 2 SuperNodes on a Mac (GOES, Himawari), 1 on a Jetson (Meteosat) |
| Dec 20-22, 2026 | Performance and robustness measurements, mutual TLS, client authentication |
| Dec 23-27, 2026 | Threat model, differential privacy experiments |
| Dec 28, 2026 | Final write-up in this README and in `MODEL_CARD.md` |

### Federated limitations

- **Single seed for every federated run:** FedAvg vs FedProx differences are within noise.
- **Only one FedProx setting** (mu = 0.01, 2 local epochs); no larger mu, FedAdam or personalization tested yet.
- **Model selection uses the validation locations it is scored on**, the same way for every row, so the comparison is fair but absolute values are optimistic.
- **Small real deployment:** 3 clients on 2 machines (Mac and a Jetson over Wi-Fi), reduced rounds so far; the full run in deployment mode is still to do. See [docs/flower_deployment.md](docs/flower_deployment.md).
- **Slow edge client:** on the Jetson, data loading (SD card and CPU preprocessing) dominates a full round, and the network a short one. The whole round waits for it (synchronous FedAvg).
- **No round timeout:** a lost client is detected after 2 missed heartbeats (about 1 min) and the round goes on without it, but the next round waits for all 3 clients, so one that never comes back blocks the run.
- **Federated learning alone is not a privacy guarantee:** shared weights can still leak information about the training data. Differential privacy and secure aggregation are not implemented yet.

## Limitations

- **Heavy-rain detection is still far from adequate even after the fix** — mean POD 0.189 across 5-fold CV. The single biggest reason this isn't deployment-ready
- **The fix's verification has a real, named gap** — no matched k-fold run exists for the old, buggy loss, so confidence rests on one valid single-split comparison plus a generalization check, not an exhaustive k-fold-vs-k-fold proof
- **Uneven benefit** — very dry, heavy-rain-scarce regions (`friuli_venezia_giulia`, `gaza_province`) show no improvement, reproduced independently across two different experiments
- **No aleatoric uncertainty** — MC-Dropout covers epistemic uncertainty only, and there's no formal interval-calibration check, only a directional correlation with intensity
- **Largest systematic bias sits in the wettest, highest-flood-risk location** (`central_vietnam`) — a general property of MSE-style losses on zero-inflated data, not fully resolved
- **Not tested on a genuinely unseen climate/region, nor on genuinely future-in-time data** — all evaluation, including every drift-detection test, stays within the ~20 training-adjacent locations and the training time period
- **Training-data volume imbalance across satellites** (10,272–17,222 rows) never isolated as its own variable
- **Drift detection is unvalidated against real temporal drift** — every test compares different locations or a synthetic perturbation, never the same location's distribution at two real points in time; the reference sample's composition also doesn't match a real incoming stream's natural, mostly-clear base rate
