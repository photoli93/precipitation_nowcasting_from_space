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
