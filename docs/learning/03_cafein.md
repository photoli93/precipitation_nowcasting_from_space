# 03 — CAFEIN: CERN's federated learning platform

## 1. What it is
CAFEIN is CERN's federated learning platform. Several sites train one shared model,
and the raw data never leaves the site that owns it. Only model updates (weights)
are exchanged.

It started as an internal CERN tool for **predictive maintenance of accelerator
equipment**: the data is spread across many machines and systems, and some of it
cannot easily be centralized. It is now mostly used in **healthcare**, where
patient data cannot legally or ethically be moved between hospitals.

## 2. Architecture

| Component | Role in CAFEIN | Equivalent in my project |
|---|---|---|
| Parameter server | Holds the global model, aggregates client updates, sends the new model back | Flower `ServerApp` with the `FedAvg` / `FedProx` strategy (`src/federated/server_app.py`) |
| Client nodes | Each site (e.g. a hospital) trains on its own local data | Flower `ClientApp`, one client per satellite: GOES, Himawari, Meteosat (`src/federated/client_app.py`) |
| Message broker (MQTT) | Carries models and commands between the server and the clients | Flower's own transport (gRPC); in simulation, Ray processes on one machine |
| Control center | Starts and monitors trainings, manages clients | `src/federated/run_simulation.py` + the per-round metrics JSON and curve |

The flow of one round is the same in both systems:
1. The server sends the current global model to the clients.
2. Each client trains locally for a few epochs.
3. Each client sends back its updated weights and its number of samples (n_k).
4. The server averages the weights, weighted by n_k (FedAvg), and starts the next round.

## 3. Applications (healthcare)
- **TRUSTroke**: stroke patient outcome prediction across hospitals.
- **CAFEIN2**, **UMBRELLA**, **AIM-SAFE**: follow-up and related projects using
  the platform on medical data.

What these projects have in common:
- The data is sensitive (privacy law, GDPR).
- The data is **non-IID**: each hospital has different patients, devices and protocols.
- Hospitals do not fully trust each other, so security matters: authentication of
  clients, encrypted communication, protection of the updates themselves.

## 4. Links with my project
- **Non-IID data**: each satellite covers a different region and climate, much like
  each hospital has a different patient population. This is the main difficulty in
  both cases.
- **BatchNorm vs GroupNorm**: the problem is the same for medical images: BatchNorm
  running statistics computed on one site do not fit the others.
- **Edge devices**: running a client on a Jetson is close to running one on a
  hospital machine with limited resources.
- **Predictive maintenance**: my background on time series and monitoring is
  close to CAFEIN's original use case at CERN.
- **Next steps in my plan** that match what CAFEIN needs: differential privacy
  (Opacus), secure aggregation, mTLS with client authentication, MQTT, Docker
  deployment, CI.

## 5. Questions to be ready for
- Why federated learning instead of anonymizing and centralizing the data?
  Anonymized medical data can often be re-identified, and centralizing it is
  slow legally. FL removes the need to move the data at all.
- Does FL guarantee privacy by itself? **No**. Model updates can leak
  information (model inversion, gradient leakage). That is why DP and secure
  aggregation are added on top.
- What is the hardest part in practice? Non-IID data, heterogeneous hardware,
  and trust between sites, not the averaging algorithm itself.

## Glossary
- **MQTT**: lightweight publish/subscribe messaging protocol. Clients publish
  messages to *topics* on a *broker*, and other clients subscribed to those topics
  receive them. Common in IoT because it is simple and works on unreliable networks.
- **Broker**: the server that receives MQTT messages and routes them to the subscribers.
- **Parameter server**: the central component that stores the global model
  parameters and combines the updates sent by the clients.
- **Model inversion**: an attack that reconstructs information about the training
  data (e.g. what a patient's image looks like) from the model or its updates.
- **Gradient leakage (Deep Leakage from Gradients)**: reconstructing training
  samples directly from the gradients or weight updates sent by a client.