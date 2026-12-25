"""Training/evaluation helpers shared by the Flower client and server apps."""
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import PROJECT_ROOT, load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import exclude_known_bad_rows, load_annotations
from src.data.split import split_by_location
from src.federated.partition import CLIENT_SATELLITES, partition_by_satellite
from src.train import build_loss_fn, build_model


def load_fl_config(project_root: str | Path | None = None) -> dict:
    """The project config with GroupNorm forced on (BatchNorm running stats break
    under non-IID FedAvg) and data/output paths made absolute, since Ray workers
    and Flower app processes do not necessarily share the launcher's working directory.

    project_root: where data/, models/ and results/ live. Defaults to this checkout.
    In deployment mode, Flower runs the apps from an unpacked copy of the code
    (~/.flwr/apps/...) that holds no data, so each SuperNode passes its own data
    location through --node-config "project-root=..." and the ServerApp through
    the run config."""
    cfg = load_config()
    cfg["model"]["norm"] = "group"
    root = Path(project_root).expanduser() if project_root else PROJECT_ROOT
    for key, value in cfg["paths"].items():
        if key.endswith("_dir") and not Path(value).is_absolute():
            cfg["paths"][key] = str(root / value)
    return cfg


def get_device() -> torch.device:
    if torch.cuda.is_available():  # Jetson / NVIDIA GPU
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def _train_val_split(cfg: dict) -> tuple:
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    return _cached_split(csv_path, tuple(cfg["split"]["val_locations"]))


@lru_cache(maxsize=2)
def _cached_split(csv_path: str, val_locations: tuple) -> tuple:
    df = exclude_known_bad_rows(load_annotations(csv_path))
    return split_by_location(df, list(val_locations))


def limit_rows(df, max_rows: int, seed: int):
    """A fixed random subset of at most max_rows rows (0 = keep everything). Used for
    the reduced config of real deployment rounds, where a full local epoch would
    take too long on the Jetson."""
    if max_rows <= 0 or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True)


def _synthetic_dataset(cfg: dict, num_samples: int, seed: int) -> TensorDataset:
    """Random tensors with the real input/target shapes. Used by --smoke-test to
    check the whole federated loop in seconds, without the satellite data."""
    generator = torch.Generator().manual_seed(seed)
    size = cfg["target"]["image_size"]
    x = torch.randn(num_samples, cfg["model"]["in_channels"], size, size, generator=generator)
    y = torch.log1p(torch.rand(num_samples, 1, size, size, generator=generator) * 10)
    return TensorDataset(x, y)


def load_client_train_loader(cfg: dict, partition_id: int, smoke_test: bool = False,
                             max_samples: int = 0) -> DataLoader:
    """The training rows of one satellite (= one client). Validation stays on the
    server (see make_val_loaders), so every run is scored on the same 7 locations
    as the centralized baseline. max_samples > 0 trains on a fixed random subset."""
    if smoke_test:
        dataset = _synthetic_dataset(cfg, num_samples=8 * (partition_id + 1), seed=partition_id)
    else:
        train_df, _ = _train_val_split(cfg)
        client_df = partition_by_satellite(train_df)[CLIENT_SATELLITES[partition_id]]
        client_df = limit_rows(client_df, max_samples, seed=cfg["seed"])
        dataset = PrecipitationDataset(client_df, cfg["paths"]["train_dir"], cfg)
    return DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=True,
                      num_workers=cfg["train"]["num_workers"])


def make_val_loaders(cfg: dict, smoke_test: bool = False, max_samples: int = 0) -> dict[str, DataLoader]:
    """One validation loader per satellite, so the server can report both the
    overall val RMSE (comparable to the centralized runs) and a per-satellite one.
    max_samples > 0 keeps a fixed random subset per satellite (quick rehearsals only:
    such scores are not comparable to the full validation set)."""
    loaders = {}
    if smoke_test:
        for i, satellite in enumerate(CLIENT_SATELLITES):
            loaders[satellite] = DataLoader(_synthetic_dataset(cfg, 4, seed=100 + i), batch_size=cfg["train"]["batch_size"])
        return loaders
    _, val_df = _train_val_split(cfg)
    for satellite, sat_df in partition_by_satellite(val_df).items():
        sat_df = limit_rows(sat_df, max_samples, seed=cfg["seed"])
        if len(sat_df) > 0:
            loaders[satellite] = DataLoader(PrecipitationDataset(sat_df, cfg["paths"]["train_dir"], cfg),
                                            batch_size=cfg["train"]["batch_size"], shuffle=False,
                                            num_workers=cfg["train"]["num_workers"])
    return loaders


def round_lr(base_lr: float, server_round: int, decay: float = 1.0, every: int = 0) -> float:
    """Step learning-rate schedule over federated rounds: multiply base_lr by
    `decay` every `every` rounds (every=0 means constant lr). Centralized training
    halves its lr on plateaus via ReduceLROnPlateau, which a client cannot do on its
    own since it never sees the global validation score - so the server fixes the
    schedule up front and each client derives its lr from the round number."""
    if every <= 0:
        return base_lr
    return base_lr * decay ** ((server_round - 1) // every)


def train_local(model, loader, cfg: dict, device, local_epochs: int, lr: float, proximal_mu: float = 0.0) -> float:
    """Local training on one client, same objective as src/train.py (loss, Adam,
    weight decay, gradient clipping). With proximal_mu > 0 this is FedProx: the
    term mu/2 * ||w - w_global||^2 keeps the local weights close to the global
    model received at the start of the round, which limits client drift.
    Returns the mean training loss of the last local epoch."""
    model.to(device).train()
    loss_fn = build_loss_fn(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["train"]["weight_decay"])
    global_params = [p.detach().clone() for p in model.parameters()]
    epoch_loss = 0.0
    for _ in range(local_epochs):
        loss_sum, num_batches = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            if proximal_mu > 0:
                proximal_term = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (proximal_mu / 2) * proximal_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip_norm"])
            optimizer.step()
            loss_sum += loss.item()
            num_batches += 1
        epoch_loss = loss_sum / max(num_batches, 1)
    return epoch_loss


def squared_error_sums(model, loader, device) -> tuple[float, int]:
    """Sum of squared errors in mm (expm1 of the log1p space, like src/train.py)
    and the number of pixels, so RMSEs can be pooled across satellites exactly."""
    model.to(device).eval()
    squared_error_sum, element_count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            squared_error_sum += ((torch.expm1(pred.clamp(min=0)) - torch.expm1(y)) ** 2).sum().item()
            element_count += y.numel()
    return squared_error_sum, element_count


def new_model(cfg: dict) -> torch.nn.Module:
    model = build_model(cfg)
    assert cfg["model"]["norm"] == "group", "federated runs must use GroupNorm"
    return model