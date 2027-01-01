# Flower deployment mode

The simulation (`python -m src.federated.run_simulation`) runs the server and the
three satellite clients as processes of one machine, started by Ray. Deployment
mode runs the same `ServerApp` and `ClientApp` as long-lived services that talk
over the network, which is how a real federation (or the Mac + Jetson setup) works.

## 1. Components (Flower 1.30)

| Component | Command | Role | Default ports |
|---|---|---|---|
| SuperLink | `flower-superlink` | Server-side service. Accepts SuperNodes, stores runs and messages, starts the `ServerApp` of each run. | 9091 ServerAppIo (to the ServerApp), **9092 Fleet API (to the SuperNodes)**, **9093 Control API (to `flwr` CLI)** |
| SuperNode | `flower-supernode` | Client-side service, one per data owner. Connects to the Fleet API, pulls messages, starts the `ClientApp` on local data. | 9094 ClientAppIo (local only) |
| ServerApp | `src.federated.server_app:app` | Strategy (FedAvg/FedProx), centralized evaluation, checkpoints. | - |
| ClientApp | `src.federated.client_app:app` | Local training on one satellite's data. | - |
| `flwr` CLI | `flwr run`, `flwr ls`, `flwr log`, `flwr stop` | Builds the Flower App Bundle (FAB) from `pyproject.toml` and submits it to the SuperLink. | - |

Only SuperNodes open connections (outbound to port 9092): clients never accept
incoming connections, which suits devices behind NAT or a firewall.

## 2. What is configured where

| Setting | Set by | Read with | Examples |
|---|---|---|---|
| Run config (same for the whole run) | `[tool.flwr.app.config]` in `pyproject.toml`, overridden by `flwr run --run-config` | `context.run_config` (ServerApp) | `num-server-rounds`, `local-epochs`, `strategy`, `max-train-samples`, `project-root` (server data) |
| Node config (one per SuperNode) | `flower-supernode --node-config` | `context.node_config` (ClientApp) | `partition-id`, `project-root` (client data) |
| Per-round config | the strategy (`train_config`) | `msg.content["config"]` (ClientApp) | `server-round`, `lr`, `local-epochs`, `max-train-samples` |

`project-root` exists because, in deployment mode, the apps run from an unpacked
copy of the FAB under `~/.flwr/apps/<publisher>.<name>.<version>.<hash>/`. That copy
holds only `src/**/*.py` and `configs/config.yaml` (see `fab-include`), never data,
so each machine says where its own `data/` folder is.

## 3. Rehearsal on the Mac (1 SuperLink + 3 SuperNodes, insecure)

Each command in its own terminal tab, with the conda env activated and from the
repository root (`~/projets_perso/precipitation_nowcasting_from_space`).

```bash
flower-superlink --insecure
```

```bash
flower-supernode --insecure --superlink 127.0.0.1:9092 --clientappio-api-address 127.0.0.1:9094 \
  --node-config "partition-id=0 project-root='$HOME/projets_perso/precipitation_nowcasting_from_space'"
```

Same for `partition-id=1` on port 9095 and `partition-id=2` on port 9096: SuperNodes
on one machine need distinct ClientAppIo ports.

Connection used by the CLI, appended once to `~/.flwr/config.toml`:

```toml
[superlink.mac-deployment]
address = "127.0.0.1:9093"
insecure = true
```

```bash
flwr run . mac-deployment --stream --run-config "smoke-test=true"
flwr run . mac-deployment --stream --run-config "max-train-samples=200 max-val-samples=300 project-root='$HOME/projets_perso/precipitation_nowcasting_from_space'"
```

`--insecure` disables TLS and node authentication: acceptable on localhost only.
TLS (`--ssl-*`, `--root-certificates`) and SuperNode authentication come next.

## 4. Data of the remote Meteosat client

The Jetson receives only what the Meteosat client trains on:

```bash
python -m src.federated.export_client_data --satellite meteosat --out data/export/meteosat
```

writes `train_dataset.csv` (Meteosat training rows only: no other satellite's
locations or dates, no validation rows) and `files.txt` (the frames and targets
those rows reference), then `rsync --files-from=data/export/meteosat/files.txt`
copies the files. `norm_stats.json` is copied as well: it is a shared
preprocessing artifact computed once from the training split.

## 5. Results

| Date | Setup | Config | Outcome |
|---|---|---|---|
| 2026-12-27 | Mac, 3 SuperNodes, insecure | `smoke-test=true` | 19.4 s. Val RMSE 5.7359 -> 4.8842 -> 3.6309 (random tensors: checks the pipeline, not model quality). Same as simulation at round 0, within 0.002 afterwards (MPS non-determinism). |
| 2026-12-27 | Mac, 3 SuperNodes, insecure, Meteosat killed in round 1 | `smoke-test=true` | 42.6 s. Round 1: 2 results, 1 failure (missed heartbeat), aggregated on 2 clients. Round 2 waited for 3 connected nodes (`min_available_nodes`), then ran after the restart. |
| 2026-12-27 | Mac, 3 SuperNodes, insecure | `max-train-samples=200 max-val-samples=300`, 2 rounds | 58.3 s, 3 results and 0 failures per round. Val RMSE 1.4928 -> 1.3855 -> 1.3766 (GOES 1.374, Himawari 1.667, Meteosat 1.009). Not comparable to full runs: 200 samples per client, equal FedAvg weights, 300 validation samples per satellite. |
| 2026-12-28 | Mac (GOES, Himawari) + Jetson (Meteosat) over Wi-Fi, insecure | `smoke-test=true` | ~7 min, 3 results and 0 failures per round. A Jetson round took ~2 min 50, of which 91-119 s uploading the weights. |
| 2026-12-28 | Mac (GOES, Himawari) + Jetson (Meteosat) over Wi-Fi, insecure | `max-train-samples=200 max-val-samples=300`, 2 rounds | 257.7 s (rounds of 2 min 31 and 1 min 14), 3 results and 0 failures per round. Val RMSE 1.4928 -> 1.3913 -> 1.3696, within 0.01 of the Mac-only run (CUDA vs MPS floating point). The Jetson is the straggler: the Mac clients finish in ~10 s. |
| 2026-12-30 | Mac and Jetson, one client at a time, no Flower | `benchmark_client.py`, 400 samples, page cache dropped | Per training step (batch 16), Jetson vs Mac on Meteosat: data loading 0.616 vs 0.188 s, compute 0.082 vs 0.062 s; startup 20.6 vs 2.5 s. Estimated full epoch 565 vs 202 s. See section 7. |
| 2026-12-30 | Mac (GOES, Himawari) + Jetson (Meteosat) over Wi-Fi, insecure, Jetson Wi-Fi cut for 2 min at the start of round 2 | `num-server-rounds=3 max-train-samples=200 max-val-samples=300` | 451.8 s. Round 2: 2 results and 1 failure (Node Unavailable, 43 s after the cut), aggregated on 2 clients. Round 3 waited for 3 nodes, started 1 s after the Jetson reconnected on its own, 3 results and 0 failures. Val RMSE 1.4928 -> 1.3912 -> 1.4266 -> 1.3825. |

## 6. Mac + Jetson: the first real round

Same as the rehearsal (section 3), except that the Meteosat SuperNode runs on the
Jetson and reaches the SuperLink over Wi-Fi. Do not start a `partition-id=2`
SuperNode on the Mac as well: Meteosat would be counted twice.

1. Mac: check the address the Jetson will use. DHCP can change it from one day
   to the next.

   ```bash
   ipconfig getifaddr en0
   ```

2. Mac: SuperLink, kept awake for the whole run, then the GOES and Himawari
   SuperNodes as in section 3 (ports 9094 and 9095).

   ```bash
   caffeinate -dims flower-superlink --insecure
   ```

3. Jetson (`ssh jetson`, inside `tmux new -A -s fl`, with `~/fl-env` activated):
   check that the Fleet API is reachable, then start the SuperNode. A single
   SuperNode on the machine keeps the default ClientAppIo port.

   ```bash
   nc -vz <mac-ip> 9092
   flower-supernode --insecure --superlink <mac-ip>:9092 \
     --node-config "partition-id=2 project-root='/home/ollie/precipitation_nowcasting_from_space'"
   ```

4. Mac: the same `flwr run` commands as in section 3.

To time each step, every command was piped through a small timestamping
function and saved with `tee`, with `PYTHONUNBUFFERED=1` so that lines are not
buffered:

```bash
ts() { while IFS= read -r l; do printf '%s %s\n' "$(date +%H:%M:%S)" "$l"; done; }
flower-supernode ... 2>&1 | ts | tee supernode.log
```

### Where a Jetson round spends its time (reduced run)

| Step | Round 1 | Round 2 |
|---|---|---|
| Start the ClientApp process | 5 s | 2 s |
| Receive the global model (7.6 MB) | 23 s | 14 s |
| Read 200 samples and train 13 steps (incl. torch import and CUDA init) | 32 s | 16 s |
| Upload the updated weights (7.6 MB) | 88 s | 38 s |
| Total | 2 min 28 | 1 min 11 |

- Communication, not compute, dominates. The 13 training steps take about
  1 s, while the upload took 38 to 119 s over the four rounds of the evening.
- The Jetson's raw Wi-Fi upload is 0.45-0.92 MB/s (scp of a 7.8 MB file), so
  part of the delay is the link and part is Flower's overhead on large messages
  (2-7x slower than scp for the same size).
- Round 2 is faster because the same 200 samples are already in the page cache,
  and the FAB is already installed.
- These numbers motivate more local epochs per round, update compression
  (FP16 halves the payload) and, for many slow clients, a fraction of clients
  below 1 or asynchronous aggregation.

## 7. Where a client spends its time, and a network failure (2026-12-30)

### Client benchmark

`python -m src.federated.benchmark_client --partition-id <id> --device-name <name>`
times one client on the machine it runs on, outside Flower: startup (torch
import and GPU init), data loading (read and preprocess 400 training samples,
twice: first from the disk after dropping the page cache, then from memory),
and compute (training steps on a batch already in memory, through
`train_local`). Results in `results/metrics/distributed_benchmark.csv`.

| Device | Satellite | Startup (s) | Data, cold (s/step) | Data, warm (s/step) | Compute (s/step) | Steps/epoch | Est. epoch (s) |
|---|---|---|---|---|---|---|---|
| Mac (MPS) | GOES | 2.5 | 0.196 | 0.144 | 0.062 | 459 | 119 |
| Mac (MPS) | Himawari | 2.5 | 0.124 | 0.092 | 0.062 | 642 | 120 |
| Mac (MPS) | Meteosat | 2.5 | 0.188 | 0.144 | 0.062 | 810 | 202 |
| Jetson (CUDA) | Meteosat | 20.6 | 0.616 | 0.332 | 0.082 | 810 | 565 |

- An update is 52 tensors: 7.96 MB in FP32, 3.98 MB in FP16, about 104 Flower
  objects (no tensor reaches the 5 MiB chunk size).
- On the Jetson, data loading is about 88 % of a training step, split roughly
  evenly between the SD card (cold minus warm) and CPU preprocessing (decode,
  band reordering, resize, z-score). Its GPU is only 1.3x slower than the Mac's.
- A full Meteosat epoch reads about 7.6 GB, more than the Jetson's 7.3 GiB of
  shared memory, so every epoch reads the SD card again: the cold figure applies.
- The bottleneck depends on the workload. In the reduced rounds of 2026-12-28
  (13 steps) the network dominated; in a full round (2 local epochs) data
  loading takes about 17 min on the Jetson, the network 1-3 min.
- Not used yet, since the full run must keep the simulation config:
  `num_workers > 0` to prepare batches on the CPU cores while the GPU trains,
  and preprocessing the inputs once.

### Full-run estimate

Same config as the simulation (15 rounds, 2 local epochs, lr halved every 5
rounds, all data, full validation). A round lasts as long as the slowest
client plus the server evaluation (124 s on the Mac):

| Case (Wi-Fi of 2026-12-28) | Jetson client | Mac clients (summed) | Round | 15 rounds |
|---|---|---|---|---|
| Best | 20.0 min | 8.1 min | 22.1 min | 5.6 h |
| Worst | 21.9 min | 8.1 min | 24.0 min | 6.0 h |

The simulation, all on the Mac, took 2 h 29. The Jetson is the straggler: the
Mac clients wait about 12 min per round.

### Network failure on the Jetson

Reduced config, 3 rounds. At the start of round 2, the Jetson's Wi-Fi was turned
off for 120 s (`sudo nmcli radio wifi off; sleep 120; sudo nmcli radio wifi on`),
with the SuperNode running in tmux. Power was not cut, to protect the SD card.

| Time | Event |
|---|---|
| 22:48:18 | Round 2 starts, 3 nodes sampled |
| 22:48:35 | Jetson Wi-Fi off |
| 22:49:18 | Round 2 closes: 2 results and 1 failure ("Node Unavailable: failed to report a heartbeat within 2x its expected interval"), aggregated on GOES and Himawari |
| 22:49:28 | Round 3: "Waiting for nodes to connect: 2 connected (minimum required: 3)" |
| ~22:50:35 | Jetson Wi-Fi back on |
| 22:50:46 | The SuperNode reconnects on its own and pushes its round 2 reply; the SuperLink rejects it ("Message with ID ... does not exist": that round is closed) |
| 22:50:47 | Round 3 starts with 3 nodes, then 3 results and 0 failures |

- No manual action was needed: the SuperNode process kept running and retried
  the connection; only the SSH session had to be reopened.
- A late reply never reaches the aggregation: the weights of a closed round are
  discarded, not mixed into the next one.
- Without its client, Meteosat is forgotten: its val RMSE went from 1.073 to
  1.337 in the round aggregated without it, then back to 0.891 in round 3.
- With `min_available_nodes=3`, a client that never comes back would block the
  run indefinitely: there is no timeout.

## 8. TLS and SuperNode authentication

Two separate mechanisms, both checked with flwr 1.30.0:

- **TLS** encrypts the Fleet API (9092) and the Control API (9093) and proves
  the SuperLink's identity: its certificate is signed by a private CA, and
  every SuperNode and the `flwr` CLI trust that CA. It is server-side TLS only
  (Flower does not ask clients for a certificate).
- **SuperNode authentication** identifies the clients: each SuperNode holds an
  EC P-384 key pair, its public key is registered on the SuperLink beforehand,
  and every Fleet API request carries a signed timestamp. The SuperLink checks
  the signature, that the key is registered, and that the timestamp is less
  than about 5 minutes old (replay protection; the clocks must agree within
  5 s). It requires TLS.

### Certificates

```bash
bash scripts/generate_certificates.sh <mac-ip> <mac-name>.local
```

Writes `certificates/ca.crt`, `ca.key`, `server.pem` and `server.key`
(gitignored). Every address a client uses must be in the certificate: if the
Mac's IP changes, run the script again (or reach the Mac by its `.local`
name). Only `ca.crt` is copied to the Jetson. The `flwr` CLI connection, in
`~/.flwr/config.toml`:

```toml
[superlink.mac-tls]
address = "127.0.0.1:9093"
root-certificates = "/absolute/path/to/certificates/ca.crt"
```

### Keys and registration

Each SuperNode gets its own key pair, created on the machine that runs it (the
private key never leaves it):

```bash
ssh-keygen -t ecdsa -b 384 -N "" -f keys/<name> -C <name>
flwr supernode register keys/<name>.pub mac-tls
flwr supernode ls mac-tls
```

### Commands

```bash
flower-superlink --ssl-ca-certfile certificates/ca.crt --ssl-certfile certificates/server.pem \
  --ssl-keyfile certificates/server.key --enable-supernode-auth
flower-supernode --superlink <mac>:9092 --root-certificates certificates/ca.crt \
  --auth-supernode-private-key keys/<name> --node-config "partition-id=<id> project-root='...'"
flwr run . mac-tls --stream
```

The SuperLink keeps its state in memory, so it forgets the registered keys at
every restart and they must be registered again. `--database <file>` would keep
them, but with Flower 1.30.0 it fails when the Flower install path contains a
space (here `Projets perso Python`): the migration directories are joined with
spaces, Alembic splits the path, finds no migration, and the SuperLink starts
with an empty schema (`no such table: task`). Reproduced in a clean environment;
the in-memory state is not affected.

### Refusal tests

| Client | Result |
|---|---|
| Registered key | Accepted: `[Fleet.ActivateNode] Activated node_id=...`, stable node ID across restarts |
| Unregistered key | Refused: `FAILED_PRECONDITION: No SuperNode found with the given public key.` The SuperNode stops |
| No key | Refused: `FAILED_PRECONDITION: SuperNode authentication is enabled. All SuperNodes must be registered via the CLI.` |
| `--insecure` (no TLS) | Never connects: `Connection attempt failed`, retried forever |
| Address not in the certificate | Same symptom as above: the TLS handshake fails, while `nc -vz` succeeds |

What this guarantees and what it does not: see `docs/learning/06_threat_model.md`.