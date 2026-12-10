## Centralized vs federated vs local-only, per satellite (validation locations)

### RMSE (mm/hr, lower is better)

| Model | goes | himawari | meteosat | overall |
|---|---|---|---|---|
| Predict zero | 1.605 | 1.759 | 0.817 | 1.386 |
| Centralized, BatchNorm | 1.307 | 1.406 | 0.841 | 1.168 |
| Centralized, GroupNorm | **1.225** | **1.347** | **0.766** | **1.098** |
| FedAvg (lr decay) | 1.278 | 1.513 | 1.041 | 1.262 |
| FedProx mu=0.01 (lr decay) | 1.281 | 1.526 | 1.021 | 1.260 |
| Local only | 1.293 | 1.352 | 0.809 | 1.135 |

### CSI >= 2.5 mm/hr (higher is better)

| Model | goes | himawari | meteosat |
|---|---|---|---|
| Predict zero | 0.000 | 0.000 | 0.000 |
| Centralized, BatchNorm | 0.360 | 0.349 | 0.213 |
| Centralized, GroupNorm | **0.402** | **0.400** | **0.224** |
| FedAvg (lr decay) | 0.314 | 0.244 | 0.186 |
| FedProx mu=0.01 (lr decay) | 0.334 | 0.254 | 0.190 |
| Local only | 0.373 | 0.351 | 0.207 |

### CSI >= 7.5 mm/hr, heavy rain (higher is better)

| Model | goes | himawari | meteosat |
|---|---|---|---|
| Predict zero | 0.000 | 0.000 | 0.000 |
| Centralized, BatchNorm | 0.095 | 0.110 | 0.027 |
| Centralized, GroupNorm | **0.185** | 0.194 | 0.036 |
| FedAvg (lr decay) | 0.115 | 0.036 | 0.070 |
| FedProx mu=0.01 (lr decay) | 0.148 | 0.001 | **0.073** |
| Local only | 0.182 | **0.218** | 0.011 |

### FAR >= 7.5 mm/hr (lower is better)

| Model | goes | himawari | meteosat |
|---|---|---|---|
| Predict zero | n/a | n/a | n/a |
| Centralized, BatchNorm | 0.739 | **0.224** | 0.928 |
| Centralized, GroupNorm | **0.612** | 0.307 | **0.890** |
| FedAvg (lr decay) | 0.639 | 0.285 | 0.903 |
| FedProx mu=0.01 (lr decay) | 0.617 | 0.473 | 0.893 |
| Local only | 0.646 | 0.314 | 0.933 |

Local only: each satellite's own model, trained and scored on that satellite only.
