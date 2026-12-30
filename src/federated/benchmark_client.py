"""Times the local training of one federated client on this machine and appends
one row to a CSV, to see where a deployment round spends its time.

It separates:
  - startup: importing torch and initialising the GPU, paid by every new ClientApp
    process, so once per round;
  - data: reading the images and preprocessing them on the CPU (DataLoader with
    num_workers=0, as in training), timed twice over the same samples: the first
    pass reads from the disk if the page cache was dropped beforehand, the second
    from memory;
  - compute: forward, backward and optimizer steps on batches already in memory,
    through the same train_local loop as the ClientApp.

It also records the size of the update a client sends (FP32 and FP16) and
extrapolates the duration of one full local epoch.

    python -m src.federated.benchmark_client --partition-id 2 --device-name jetson \
        --out results/metrics/distributed_benchmark.csv

A full Meteosat epoch (about 7.6 GB of images) does not fit in the Jetson's RAM,
so in a full run every epoch reads from the SD card again: drop the page cache
before the run and use the first-pass figure for the estimate.
"""
import time

_PROCESS_START = time.perf_counter()  # before importing torch, to time the import

import argparse
import csv
import math
from datetime import date
from pathlib import Path

import torch

from src.federated.partition import CLIENT_SATELLITES, partition_by_satellite
from src.federated.task import (_train_val_split, get_device, load_client_train_loader,
                                load_fl_config, new_model, train_local)

FIELDS = ["date", "device_name", "torch_device", "satellite", "samples_timed", "batch_size",
          "startup_s", "data_first_pass_s_per_step", "data_second_pass_s_per_step",
          "compute_s_per_step", "train_rows", "steps_per_epoch", "est_epoch_s",
          "num_tensors", "update_mb_fp32", "update_mb_fp16"]


def synchronize(device: torch.device) -> None:
    """Wait for the GPU to finish its queued work, so that timings are real."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_data_pass(loader) -> tuple[float, int]:
    """One pass over the loader with no compute: disk read and preprocessing."""
    start = time.perf_counter()
    num_batches = sum(1 for _ in loader)
    return time.perf_counter() - start, num_batches


def time_compute(cfg: dict, device: torch.device, batch, steps: int) -> float:
    """Seconds per training step on one batch held in memory, with the ClientApp's
    own loop (train_local), so the loss, optimizer and gradient clipping match."""
    model = new_model(cfg)
    lr = cfg["train"]["lr"]
    train_local(model, [batch] * 3, cfg, device, local_epochs=1, lr=lr)  # warm-up
    synchronize(device)
    start = time.perf_counter()
    train_local(model, [batch] * steps, cfg, device, local_epochs=1, lr=lr)
    synchronize(device)
    return (time.perf_counter() - start) / steps


def update_size(cfg: dict) -> tuple[int, float, float]:
    """Number of tensors and size in MB of the weights a client sends back,
    in FP32 (as now) and in FP16 (floating-point tensors stored on 2 bytes)."""
    state_dict = new_model(cfg).state_dict()
    fp32 = sum(t.numel() * t.element_size() for t in state_dict.values())
    fp16 = sum(t.numel() * (2 if t.is_floating_point() else t.element_size()) for t in state_dict.values())
    return len(state_dict), fp32 / 1e6, fp16 / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--partition-id", type=int, required=True, help="0 goes, 1 himawari, 2 meteosat")
    parser.add_argument("--device-name", required=True, help="label for the CSV, e.g. mac or jetson")
    parser.add_argument("--samples", type=int, default=400, help="training samples read for the data timing")
    parser.add_argument("--compute-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123,
                        help="picks which samples are read; differs from the deployment runs (42) "
                             "so that they are not already in the page cache")
    parser.add_argument("--project-root", default="")
    parser.add_argument("--out", default="results/metrics/distributed_benchmark.csv")
    args = parser.parse_args()

    cfg = load_fl_config(args.project_root or None)
    device = get_device()
    torch.zeros(1, device=device)
    synchronize(device)
    startup_s = time.perf_counter() - _PROCESS_START

    satellite = CLIENT_SATELLITES[args.partition_id]
    batch_size = cfg["train"]["batch_size"]
    cfg["seed"] = args.seed
    loader = load_client_train_loader(cfg, args.partition_id, max_samples=args.samples)
    first_s, num_batches = time_data_pass(loader)
    second_s, _ = time_data_pass(loader)
    print(f"[{satellite}] data: {first_s:.1f} s then {second_s:.1f} s for {num_batches} batches")

    compute_s = time_compute(cfg, device, next(iter(loader)), args.compute_steps)
    print(f"[{satellite}] compute: {compute_s:.3f} s per step on {device}")

    train_rows = len(partition_by_satellite(_train_val_split(cfg)[0])[satellite])
    steps_per_epoch = math.ceil(train_rows / batch_size)
    data_per_step = first_s / num_batches
    num_tensors, fp32_mb, fp16_mb = update_size(cfg)

    row = {
        "date": date.today().isoformat(), "device_name": args.device_name, "torch_device": device.type,
        "satellite": satellite, "samples_timed": len(loader.dataset), "batch_size": batch_size,
        "startup_s": round(startup_s, 1),
        "data_first_pass_s_per_step": round(data_per_step, 3),
        "data_second_pass_s_per_step": round(second_s / num_batches, 3),
        "compute_s_per_step": round(compute_s, 3),
        "train_rows": train_rows, "steps_per_epoch": steps_per_epoch,
        "est_epoch_s": round(steps_per_epoch * (data_per_step + compute_s)),
        "num_tensors": num_tensors, "update_mb_fp32": round(fp32_mb, 2), "update_mb_fp16": round(fp16_mb, 2),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    print(f"[{satellite}] startup {startup_s:.1f} s, {steps_per_epoch} steps per epoch, "
          f"estimated epoch {row['est_epoch_s']} s, update {fp32_mb:.2f} MB (FP16 {fp16_mb:.2f} MB), "
          f"{num_tensors} tensors -> {out}")


if __name__ == "__main__":
    main()