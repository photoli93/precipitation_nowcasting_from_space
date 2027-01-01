# 04 - Privacy fundamentals: what updates reveal and what protects them

## 1. Keeping the data local is not enough

In federated learning the raw data never leaves the site, but the model updates do, and they are computed from that data. Three kinds of leaks are known:

- **Reconstruction (gradient inversion, e.g. DLG):** the attacker optimises dummy inputs until their gradient matches the shared one, and recovers training samples. It works best on one gradient of a small batch (FedSGD). Several local steps, larger batches and many samples per update (as in this project: FedAvg, batches of 16, hundreds of steps) make it much harder, not impossible.
- **Membership inference:** was this sample in the training set? Overfitted models answer it more confidently on samples they have seen.
- **Property inference:** a global property of a client's data (e.g. how often it rains at a location), without any single sample.

The final model leaks too: it can memorise rare training samples, and anyone who can query it can run membership inference.

## 2. Who can see what

| Observer | Sees | Protection |
|---|---|---|
| The network | Every message, if not encrypted | TLS (2026-12-31) |
| The server / SuperLink | Every individual update in clear | Secure aggregation, DP added by the clients |
| Other clients | The global model of each round | DP |
| Users of the final model | The model and its predictions | DP, limited access |

## 3. Differential privacy (DP)

- **Guarantee:** a mechanism M is (epsilon, delta)-DP if, for any two neighbouring datasets D and D' and any set of outputs S, P[M(D) in S] <= e^epsilon * P[M(D') in S] + delta. Whatever the attacker knows, the output barely changes whether one individual is in the data or not. Smaller epsilon = stronger privacy.
- **Mechanism:** bound the influence of one individual by clipping (norm at most C), then add Gaussian noise scaled to C. The guarantee comes from the clipping bound, not from the noise alone.
- **What "one individual" means:** sample-level DP protects one training example (DP-SGD, e.g. Opacus); client-level DP protects a whole client (here, a whole satellite) by clipping and noising each client update.
- **Where the noise is added:** central DP (the server adds it) requires trusting the server; local or client-side DP (each client adds it) does not, but needs more noise for the same accuracy.
- **Budget:** epsilon adds up over rounds (composition). Accountants track the total.
- **Cost:** accuracy. With only 3 clients, client-level DP needs a lot of noise per client.
- **In Flower 1.30:** `DifferentialPrivacyServerSideFixedClipping`, `DifferentialPrivacyClientSideFixedClipping` (with the client mod `fixedclipping_mod`) and their adaptive-clipping versions wrap an existing strategy; `LocalDpMod` adds noise on the client.

## 4. Secure aggregation (SecAgg, SecAgg+)

- Each pair of clients agrees on random masks that cancel out in the sum. The server only learns the sum of the updates, never an individual one. SecAgg+ only pairs each client with a few neighbours, which scales better, and tolerates clients that drop out.
- It protects individual updates from a curious server. It does not protect the aggregate or the final model (that is the role of DP), and it prevents the server from inspecting updates, which conflicts with robust aggregation against poisoning.
- In Flower 1.30: `SecAggPlusWorkflow` and the client mod `secaggplus_mod`, in the workflow API.

## 5. Corrected answer to question 5 of note 01

Federated learning alone does not protect privacy: updates and the final model can leak training data. The protections answer different questions and are combined:

- **Who could read an individual update?** TLS against the network; secure aggregation (or homomorphic encryption, multi-party computation, a trusted execution environment) against the server.
- **What can the result reveal about one individual?** Differential privacy, the only one of these with a mathematical guarantee, applied to the updates or to the model.
- **Can a client corrupt the model?** That is integrity, not privacy: robust aggregation (median, trimmed mean, Krum) and update checks. See note 06.

## 6. In this project

The satellite data is public, so there is no legal confidentiality constraint: the project uses it as a stand-in for sensitive data, as in CAFEIN's hospitals. TLS and SuperNode authentication are in place since 2026-12-31; client-level DP is tested in simulation on 2027-01-01; secure aggregation is planned.