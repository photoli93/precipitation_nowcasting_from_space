# 02 - FedAvg, non-IID data and GroupNorm

Sources: McMahan et al. 2017 (FedAvg), Hsieh et al. 2020 (The Non-IID Data Quagmire), Wu & He 2018 (Group Normalization).

## 1. FedAvg in a nutshell

In federated learning, communication is the bottleneck, not computation. FedSGD makes each client compute a single gradient per round, which needs a huge number of rounds. FedAvg instead lets each client run several local epochs of SGD and send back its weights; the server averages them, weighting each client by its share of the data (n_k / n).

Algorithm 1 has three knobs:
- C, the fraction of clients selected each round;
- E, the number of local epochs;
- and B, the local batch size.

Each client therefore performs E x n_k / B local updates per round. Averaging weights works because every client starts each round from the same global model.

A larger E means more progress per round so fewer rounds: the paper reports 10 to 100× fewer rounds than FedSGD. But with non-IID data, each client moves towards its own local optimum so a too large E makes clients drift apart and the averaged model can stall or degrade. This is the problem FedProx and SCAFFOLD address.

## 2. My FedAvg weights

Sample counts per satellite (full dataset, from the model card; the training split will differ slightly):

| Client | Operator | Samples | FedAvg weight |
|---|---|---|---|
| Meteosat | EUMETSAT | 17,222 | 0.42 |
| Himawari | JMA | 13,192 | 0.32 |
| GOES | NOAA | 10,272 | 0.25 |
| **Total** | | **40,686** | **1.00** |

Meteosat weighs almost twice as much as GOES, so the global model will be pulled towards Europe, Africa and the Middle East. It could perform worse on the Americas (GOES) and Asia-Pacific (Himawari). Since each satellite covers different climates, a bias towards one client is also a bias towards some climates, for example dry regions over monsoon regions.

What I can do about it:
- Report metrics per client, not only the global average, exactly like the fairness audit in my model card.
- Compare with equal weighting (1/3 each) to see whether the weighting actually hurts the smaller clients.
- Try FedProx, which limits how far each client drifts from the global model.

## 3. Why BatchNorm breaks in federated learning

BatchNorm normalizes each channel with the mean and variance of the current batch and keeps running averages of these statistics (running_mean, running_var) to use at inference.

In federated learning, each client computes these statistics on its own data, which follows its own distribution: Meteosat sees Africa and Europe, Himawari sees Asia. When the server averages them, the result matches no client's real distribution so the global model is normalized with wrong statistics at inference.

Hsieh et al. show this is one of the main causes of accuracy loss with non-IID data and that replacing BatchNorm with GroupNorm recovers much of it.

## 4. GroupNorm and where it goes in my code

GroupNorm splits the channels into groups and normalizes each group within a single sample. It never looks at other samples in the batch, so the result is the same whatever the batch size or the client. It has no running statistics, so it behaves the same in train() and eval().

- `src/models/unet.py`, `DoubleConv`, lines 15 and 18: the two `nn.BatchNorm2d(out_channels)` to replace with `nn.GroupNorm(8, out_channels)`.
- Channel counts with `base_filters: 32` and `depth: 3`: 32, 64, 128, 256. All divisible by 8, so 8 groups work everywhere.
- Why 8 and not the paper's default of 32: my first layer has only 32 channels, so 32 groups would mean one channel per group, which is InstanceNorm. With 8 groups, each group has 4 channels in the first layer and 32 in the last.
- `src/models/convlstm.py`: no normalization layer, nothing to change.

## Glossary

- **FedSGD**: each selected client computes one gradient on its local data per round and the server averages the gradients.
- **Non-IID data**: data that is not independent and identically distributed across clients; each client sees a different distribution.
- **Unbalanced data**: clients hold very different amounts of data.
- **Client drift**: with many local steps on non-IID data, each client's model moves towards its own optimum instead of the global one.
- **Running statistics**: the moving averages of mean and variance that BatchNorm keeps during training and uses at inference.
- **GroupNorm**: normalizes groups of channels within each sample; independent of the batch, no running statistics.
- **LayerNorm / InstanceNorm**: the two extreme cases of GroupNorm, with one group or one group per channel.