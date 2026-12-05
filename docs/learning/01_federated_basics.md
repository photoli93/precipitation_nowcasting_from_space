# 01 - Federated learning: the basics

Sources: Google's federated learning comic, DeepLearning.AI × Flower course (lessons 1–3).

## 1. What travels between the clients and the server? What never does?

The raw data never leaves the client. The server sends the current global model to the clients and the clients send back only their model updates: the trained weights or the difference from the global model, plus small metadata like the number of samples they trained on. This keeps the data where it lives (which helps with privacy, regulation, data ownership and bandwidth). One caveat: the updates are computed from the data so they can still leak information. Federated learning reduces exposure but doesn't remove it on its own.

## 2. What happens during one round?

1. The server selects a subset of available clients.
2. It sends them the current global model.
3. Each client trains the model locally for a few epochs on its own data.
4. Each client sends its updated weights back to the server.
5. The server aggregates them with Federated Averaging (FedAvg): a weighted average where each client counts in proportion to its amount of data.
6. This new global model starts the next round and we repeat until convergence.

## 3. In my project, who would the clients be?

For my precipitation nowcasting project, the natural clients are the data holders: ground stations or organizations like national weather agencies and satellite operators, such as EUMETSAT, NOAA or JMA. Each has its own imagery and regional coverage and may not be able to share it. The satellites themselves could also be clients. That's an active research area but onboard compute is limited and they can only communicate during short ground passes.
Here the motivation isn't personal privacy since weather data isn't personal. It's bandwidth (satellite imagery is huge so sending model updates is cheaper than downlinking or centralizing everything), data ownership and licensing and the benefit of learning from many different climates.

In this project I simulate three clients, one per satellite operator: GOES/NOAA (10,272 samples), Himawari/JMA (13,192) and Meteosat/EUMETSAT (17,222). In healthcare (CERN's CAFEIN platform), the motivation is the opposite: personal privacy and GDPR come first.

## 4. Why is this harder than centralized training?

Four main challenges:
- Non-IID data: each client sees a different distribution. In my data, Himawari covers monsoon regions like central Vietnam while Meteosat covers dry regions like Gaza or Friuli, so local models drift apart. FedProx keeps local weights close to the global model, SCAFFOLD corrects the drift and local fine-tuning can personalize the final model.
- System heterogeneity: clients have different compute and connectivity and slow clients delay each round. Partial participation, round deadlines and asynchronous aggregation (FedBuff) handle this.
- Communication cost: bandwidth is the bottleneck. We do more local training per round and compress updates with quantization or by sending only the largest values (sparsification).
- No visibility into the data: we can't inspect, clean or tune centrally so data quality checks and evaluation have to run on each client (federated evaluation).

On top of that comes deployment. Every client needs the same runtime and model format which is where containers like Docker, formats like ONNX and frameworks like Flower or NVIDIA FLARE come in.

## 5. Is federated learning enough to protect privacy?

No. Model updates can leak data through gradient inversion (reconstructing training samples), membership inference (was this sample used?) or property inference. FL has to be combined with other techniques:
- Differential privacy: clip each update to bound its influence then add calibrated noise. This gives a mathematical guarantee that the model barely depends on any single data point, at some cost in accuracy.
- Secure aggregation: clients mask their updates so the masks cancel out when summed. The server only sees the total, never an individual update.
- Homomorphic encryption: the server averages encrypted updates without decrypting them. It's strong but computationally expensive.
- Secure multi-party computation: the aggregation is split across several non-colluding servers.
- Trusted execution environments: aggregation runs in a hardware enclave that even the server operator can't inspect.
- Robust aggregation such as median, trimmed mean or Krum: this protects against malicious clients sending poisoned updates.

These are complementary. Secure aggregation hides individual updates from the server, differential privacy protects the final model from anyone who observes it and robust aggregation protects the model's integrity.

## Glossary

### Aggregation and optimization
- **FedAvg**: the server averages client weights, each client weighted by its number of samples.
- **FedProx**: adds a penalty term (μ) to the local loss so a client's weights can't drift too far from the global model. ([Li et al., 2018](https://arxiv.org/abs/1812.06127))
- **SCAFFOLD**: each client keeps a correction term estimating how its local update direction differs from the global one, and subtracts it during training to reduce drift. ([Karimireddy et al., 2019](https://arxiv.org/abs/1910.06378))
- **FedAdam**: the server applies an Adam-style optimizer to the averaged update instead of simply replacing the weights, which helps convergence on non-IID data. ([Reddi et al., 2020](https://arxiv.org/abs/2003.00295))
- **FedBuff**: asynchronous aggregation; the server aggregates updates from a buffer as they arrive instead of waiting for every client of a round. ([Nguyen et al., 2021](https://arxiv.org/abs/2106.06639))

### Communication
- **Quantization**: sending weights with fewer bits (e.g. FP16 or INT8 instead of FP32).
- **Sparsification**: sending only the largest values of an update and treating the rest as zero.

### Attacks
- **Gradient inversion**: reconstructing training samples from the gradients or updates a client sends. ([Zhu et al., 2019](https://arxiv.org/abs/1906.08935))
- **Membership inference**: guessing whether a given sample was part of the training set. ([Shokri et al., 2017](https://arxiv.org/abs/1610.05820))
- **Property inference**: guessing a global property of a client's data (e.g. the share of a class) that the training task was not meant to reveal.
- **Poisoning**: a malicious client sends corrupted updates to degrade or backdoor the global model.

### Defences
- **Differential privacy (DP)**: clip each update to bound its influence, then add calibrated noise; ε measures how much any single data point can change the result.
- **Secure aggregation (SecAgg)**: clients add masks that cancel out when summed, so the server only sees the total. ([Bonawitz et al., 2017](https://eprint.iacr.org/2017/281))
- **Homomorphic encryption (HE)**: the server computes on encrypted updates (e.g. averages them) without decrypting them.
- **Secure multi-party computation (SMPC)**: the aggregation is split across several servers so that no single one sees the inputs, as long as they don't collude.
- **Trusted execution environment (TEE)**: a hardware enclave where the aggregation runs isolated from the server's operator.
- **Krum**: robust aggregation; the server keeps the update closest to its neighbours and discards outliers that may be poisoned. ([Blanchard et al., 2017](https://arxiv.org/abs/1703.02757))
- **Trimmed mean / median**: robust aggregation that ignores extreme values coordinate by coordinate.

### Tools
- **Flower**: open-source Python framework to build federated learning systems (client, strategy, server).
- **NVIDIA FLARE**: NVIDIA's open-source federated learning framework, widely used in healthcare.

<!-- To revise on Dec 6 after reading "Deep Leakage from Gradients" -->