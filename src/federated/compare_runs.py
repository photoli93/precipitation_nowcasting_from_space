"""Final comparison table per satellite (= per federated client): predict-zero,
centralized, federated and local-only, with RMSE (mm/hr) and CSI.

Every model is scored on the same per-satellite validation loaders the Flower
server uses, so the numbers are directly comparable (raw RMSE of the saved
checkpoint, not the smoothed value printed during training). The local-only row
uses, for each satellite, the model trained only on that satellite.

CSI/FAR are read from the threshold_metrics JSONs, so run
`python -m src.threshold_metrics <run>` first for every run listed below.

    python -m src.federated.compare_runs            # reuses cached RMSEs
    python -m src.federated.compare_runs --recompute
"""
import argparse
import json
import math
from pathlib import Path

import torch

from src.federated.partition import CLIENT_SATELLITES
from src.federated.task import get_device, load_fl_config, make_val_loaders, squared_error_sums
from src.train import build_model, norm_from_state_dict

ZERO = "predict_zero"
LOCAL_ONLY = "local_only"
# (row label, run name); LOCAL_ONLY expands to local_only_<satellite> per column
ROWS = [
    ("Predict zero", ZERO),
    ("Centralized, BatchNorm", "convlstm_unet_raw_mm_weight"),
    ("Centralized, GroupNorm", "convlstm_unet_groupnorm"),
    ("FedAvg (lr decay)", "federated_fedavg_r15_e2_lrdecay"),
    ("FedProx mu=0.01 (lr decay)", "federated_fedprox_r15_e2_lrdecay"),
    ("Local only", LOCAL_ONLY),
]


def run_for(run: str, satellite: str) -> str:
    return f"{run}_{satellite}" if run == LOCAL_ONLY else run


def zero_squared_error_sums(loader) -> tuple[float, int]:
    squared_error_sum, element_count = 0.0, 0
    for _, y in loader:
        squared_error_sum += (torch.expm1(y) ** 2).sum().item()
        element_count += y.numel()
    return squared_error_sum, element_count


def load_model(cfg: dict, run: str, device: torch.device) -> torch.nn.Module | None:
    path = Path(cfg["paths"]["models_dir"]) / f"{run}_best.pt"
    if not path.exists():
        print(f"  missing checkpoint {path}, skipped")
        return None
    state_dict = torch.load(path, map_location=device)
    model_cfg = {**cfg, "model": {**cfg["model"], "norm": norm_from_state_dict(state_dict)}}
    model = build_model(model_cfg).to(device)
    model.load_state_dict(state_dict)
    return model


def compute_sums(cfg: dict, cache: dict, recompute: bool) -> dict:
    """cache[run][satellite] = [squared_error_sum, element_count]. A local-only
    model is scored on its own satellite only, every other run on all three."""
    device = get_device()
    loaders = make_val_loaders(cfg)
    jobs = []
    for _, run in ROWS:
        if run == LOCAL_ONLY:
            jobs += [(f"{LOCAL_ONLY}_{sat}", [sat]) for sat in CLIENT_SATELLITES]
        else:
            jobs.append((run, CLIENT_SATELLITES))
    for name, satellites in jobs:
        if not recompute and all(sat in cache.get(name, {}) for sat in satellites):
            continue
        print(f"scoring {name} on {satellites}")
        if name == ZERO:
            cache[name] = {sat: list(zero_squared_error_sums(loaders[sat])) for sat in satellites}
            continue
        model = load_model(cfg, name, device)
        if model is not None:
            cache[name] = {sat: list(squared_error_sums(model, loaders[sat], device)) for sat in satellites}
    return cache


def rmse(cache: dict, run: str, satellite: str) -> float:
    sums = cache.get(run_for(run, satellite), {}).get(satellite)
    return math.sqrt(sums[0] / sums[1]) if sums else float("nan")


def overall_rmse(cache: dict, run: str) -> float:
    pairs = [cache.get(run_for(run, sat), {}).get(sat) for sat in CLIENT_SATELLITES]
    if any(p is None for p in pairs):
        return float("nan")
    return math.sqrt(sum(p[0] for p in pairs) / sum(p[1] for p in pairs))


def threshold_score(cfg: dict, run: str, satellite: str, threshold: str, key: str) -> float:
    if run == ZERO:
        return 0.0 if key in ("csi", "pod") else float("nan")
    path = Path(cfg["paths"]["metrics_dir"]) / f"threshold_metrics_{run_for(run, satellite)}.json"
    if not path.exists():
        return float("nan")
    return json.loads(path.read_text())["by_satellite"][satellite][threshold][key]


def fmt(value: float, best: bool = False) -> str:
    text = "n/a" if math.isnan(value) else f"{value:.3f}"
    return f"**{text}**" if best else text


def table(title: str, values: dict, lower_is_better: bool, with_overall: bool = False) -> list[str]:
    """values[label][satellite]; the best model per column is in bold (predict-zero excluded)."""
    columns = CLIENT_SATELLITES + (["overall"] if with_overall else [])
    lines = [f"### {title}", "", "| Model | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    best = {}
    for col in columns:
        candidates = [(v, lbl) for lbl, row in values.items() if lbl != "Predict zero"
                      for v in [row.get(col, float("nan"))] if not math.isnan(v)]
        if candidates:
            best[col] = (min if lower_is_better else max)(candidates)[1]
    for label, row in values.items():
        cells = [fmt(row.get(col, float("nan")), best.get(col) == label) for col in columns]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def main(recompute: bool) -> None:
    cfg = load_fl_config()
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    cache_path = metrics_dir / "per_satellite_rmse_sums.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cache = compute_sums(cfg, cache, recompute)
    cache_path.write_text(json.dumps(cache, indent=2))

    rmse_values, csi25, csi75, far75 = {}, {}, {}, {}
    for label, run in ROWS:
        rmse_values[label] = {sat: rmse(cache, run, sat) for sat in CLIENT_SATELLITES} | {"overall": overall_rmse(cache, run)}
        csi25[label] = {sat: threshold_score(cfg, run, sat, "2.5", "csi") for sat in CLIENT_SATELLITES}
        csi75[label] = {sat: threshold_score(cfg, run, sat, "7.5", "csi") for sat in CLIENT_SATELLITES}
        far75[label] = {sat: threshold_score(cfg, run, sat, "7.5", "far") for sat in CLIENT_SATELLITES}

    lines = ["## Centralized vs federated vs local-only, per satellite (validation locations)", ""]
    lines += table("RMSE (mm/hr, lower is better)", rmse_values, lower_is_better=True, with_overall=True)
    lines += table("CSI >= 2.5 mm/hr (higher is better)", csi25, lower_is_better=False)
    lines += table("CSI >= 7.5 mm/hr, heavy rain (higher is better)", csi75, lower_is_better=False)
    lines += table("FAR >= 7.5 mm/hr (lower is better)", far75, lower_is_better=True)
    lines.append("Local only: each satellite's own model, trained and scored on that satellite only.")
    text = "\n".join(lines) + "\n"
    print("\n" + text)

    (metrics_dir / "federated_comparison.md").write_text(text)
    (metrics_dir / "federated_comparison.json").write_text(json.dumps(
        {"rmse": rmse_values, "csi_2.5": csi25, "csi_7.5": csi75, "far_7.5": far75}, indent=2))
    print(f"saved {metrics_dir / 'federated_comparison.md'} and federated_comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recompute", action="store_true", help="ignore the cached RMSE sums")
    main(parser.parse_args().recompute)