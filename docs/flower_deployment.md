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
| | Mac, 3 SuperNodes, insecure | `smoke-test=true` | |
| | Mac, 3 SuperNodes, insecure | `max-train-samples=200 max-val-samples=300`, 2 rounds | |
