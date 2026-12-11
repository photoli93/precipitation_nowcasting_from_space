# 00 - Project status (federated branch)

_Last updated: 2026-12-09_

## Summary
The centralized ConvLSTM + U-Net nowcasting model has been turned into a federated system with Flower 1.30, in simulation: one client per satellite operator (GOES, Himawari, Meteosat), benchmarked against centralized and local-only training. Real deployment on hardware, communication security and differential privacy are the next steps.

## Done
| Area | What | Where |
|---|---|---|
| Model | Configurable normalization (`batch` / `group`), automatic detection when loading a checkpoint | `src/models/unet.py`, `src/train.py` (`norm_from_state_dict`) |
| Centralized baseline | GroupNorm retrained with the BatchNorm recipe, 2 seeds | `src/train_groupnorm.py` |
| Partitioning | One client per satellite, no example shared between clients | `src/federated/partition.py` |
| Federated training | Flower ClientApp / ServerApp, FedAvg and FedProx, round-based lr decay, server-side evaluation per satellite, best and final checkpoints | `src/federated/` |
| Baselines | Local-only model per satellite | `src/federated/train_local_only.py` |
| Evaluation | Per-satellite RMSE, POD / FAR / CSI at 2.5 and 7.5 mm/hr, comparison table | `src/threshold_metrics.py`, `src/federated/compare_runs.py` |
| Tests | 22 passing (`python -m pytest -q`): model normalization, satellite partitioning (no shared examples), federated helpers (GroupNorm forced, ArrayRecord round trip, proximal term, lr schedule) | `tests/` |
| Notes | FedAvg basics, non-IID and GroupNorm, CAFEIN | `docs/learning/01-03` |

## Key results (validation locations)
| Model | RMSE overall | Heavy-rain CSI (GOES / Himawari / Meteosat) |
|---|---|---|
| Centralized, BatchNorm | 1.168 | 0.095 / 0.110 / 0.027 |
| Centralized, GroupNorm | 1.098 | 0.185 / 0.194 / 0.036 |
| FedAvg, lr decay | 1.262 | 0.115 / 0.036 / 0.070 |
| FedProx mu=0.01, lr decay | 1.260 | 0.148 / 0.001 / 0.073 |
| Local only | 1.135 | 0.182 / 0.218 / 0.011 |

Full tables: `results/metrics/federated_comparison.md`.

Takeaways:
- GroupNorm does not hurt centralized training and improves heavy-rain detection (2 seeds).
- A constant learning rate made FedAvg collapse to near-zero predictions; a round-based decay fixed it.
- Plain FedAvg ties local-only on GOES and falls below it on Himawari and Meteosat; FedProx (mu=0.01) does not change this.
- The one federated gain is heavy-rain detection for Meteosat, at the cost of many false alarms.

## Incomplete or known limitations
- Federated runs use a single seed; FedAvg vs FedProx differences are within noise.
- Models are selected on the same validation locations they are scored on (same for every row, so the comparison is fair, but absolute values are optimistic).
- Only mu=0.01 tested for FedProx; no FedAdam, no personalization yet.
- Everything runs in simulation on one machine (Ray backend).
- `train_local_only.py` and `compare_runs.py` have no unit tests yet (checked by running them end to end).

## Planned
| Date | Step |
|---|---|
| Dec 10-11 | README section and architecture diagram, merge `federated` into `main` |
| Dec 13-15 | Flower on NVIDIA Jetson, Flower App packaging (SuperLink / SuperNodes), local dress rehearsal |
| Dec 17-19 | First real federated round: 2 SuperNodes on a Mac, 1 on a Jetson |
| Dec 20 | Round time, bytes exchanged, Mac vs Jetson timings, client disconnection |
| Dec 21-22 | Mutual TLS with X.509 certificates, SuperNode authentication |
| Dec 23 | Threat model |
| Dec 26-27 | Differential privacy: Opacus (example-level) and client-level DP in Flower, epsilon / accuracy table |
| Dec 28 | Final README, model card section, merge into `main` |

Backlog (only if the above is done): SecAgg+, personalization, FedAdam, CKKS with TenSEAL, MedMNIST, Docker images, energy measurement.