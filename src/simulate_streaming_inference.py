import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.data.band_alignment import BAND_ALIGNMENT
from src.data.io import exclude_known_bad_rows, load_annotations, read_raster
from src.data.preprocessing import resize_to_target, standardize_input
from src.data.split import split_by_location
from src.train import build_model

RUN_NAME = "convlstm_unet_raw_mm_weight"

def load_and_preprocess_frame(filepath, stats, alignment, num_bands, target_size):
    """Same per-frame logic as PrecipitationDataset.__getitem__'s loop, applied to one
    frame at a time as it "arrives" instead of a whole pre-packaged window at once."""
    arr, _ = read_raster(filepath)
    if arr.shape[0] < num_bands:
        missing = num_bands - arr.shape[0]
        pad = np.zeros((missing, arr.shape[1], arr.shape[2]), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    # input-data monitoring: per-band stats on the RAW frame, before alignment/standardization -
    # this is what a real deployment would compare against norm_stats.json for drift detection
    raw_stats = {
        "mean": float(arr.mean()), "std": float(arr.std()),
        "min": float(arr.min()), "max": float(arr.max()),
    }
    arr = arr[alignment]
    arr = resize_to_target(arr, target_size)
    arr = standardize_input(arr, stats["mean"], stats["std"])
    return arr, raw_stats

def run_simulation(location: str, tick_interval: float, max_ticks: int):
    cfg = load_config()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    _, val_df = split_by_location(df, cfg["split"]["val_locations"])
    loc_df = val_df[val_df["name_location"] == location].sort_values("datetime").reset_index(drop=True)
    if loc_df.empty:
        raise ValueError(f"no val rows for location={location}")
    satellite = loc_df["satellite_target"].iloc[0]

    with open(Path(cfg["paths"]["processed_dir"]) / "norm_stats.json") as f:
        raw_norm_stats = json.load(f)
    alignment = BAND_ALIGNMENT[satellite]
    stats = {
        "mean": [raw_norm_stats[satellite]["mean"][i] for i in alignment],
        "std": [raw_norm_stats[satellite]["std"][i] for i in alignment],
    }
    num_bands = len(cfg["satellites"][satellite]["bands"])
    target_size = cfg["target"]["image_size"]
    sat_dir = Path(cfg["paths"]["train_dir"]) / cfg["satellites"][satellite]["folder"]

    model = build_model(cfg).to(device)
    checkpoint_path = Path(cfg["paths"]["models_dir"]) / f"{RUN_NAME}_best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # Ground-truth lookup: exact 3-filename tuple -> (target datetime, gpm_imerg filename).
    # Row blocks are non-overlapping and tile perfectly (verified: row N's frames end exactly
    # 10 min before row N+1's frames start) - flattening frames in row order reconstructs the
    # true individual-frame stream with no dedup/timestamp-parsing needed.
    row_lookup = {}
    stream_frames = []
    for _, row in loc_df.iterrows():
        frames = row["last_30_minutes_observation_filename"]
        row_lookup[tuple(frames)] = (row["datetime"], row["gpm_imerg_filename"])
        stream_frames.extend(frames)

    if max_ticks:
        stream_frames = stream_frames[:max_ticks]

    print(
        f"simulating {location} ({satellite}) - {len(stream_frames)} individual frames "
        f"(true ~10min cadence reconstructed from {len(loc_df)} rows), tick_interval={tick_interval}s\n"
        f"NOTE: tick_interval is a demo-pacing convenience value, not the real satellite cadence "
        f"(same caveat as the anomaly-detection project's telemetry_replay.py --interval)\n"
    )

    num_input_frames = cfg["data"]["num_input_frames"]
    buffer = deque(maxlen=num_input_frames)
    num_predictions = 0
    self_check_rmses = []

    for tick, fname in enumerate(stream_frames):
        arr, raw_stats = load_and_preprocess_frame(sat_dir / fname, stats, alignment, num_bands, target_size)
        buffer.append((fname, arr))

        print(
            f"tick {tick:4d}  frame={fname}  raw mean={raw_stats['mean']:.2f} std={raw_stats['std']:.2f} "
            f"min={raw_stats['min']:.1f} max={raw_stats['max']:.1f}"
        )

        if len(buffer) == num_input_frames:
            x = np.concatenate([a for _, a in buffer], axis=0)
            x_batch = torch.from_numpy(x).unsqueeze(0).float().to(device)
            with torch.no_grad():
                pred_mm = torch.expm1(model(x_batch).clamp(min=0)).squeeze().cpu().numpy()
            num_predictions += 1
            print(f"    -> prediction: mean={pred_mm.mean():.4f}mm  max={pred_mm.max():.4f}mm")

            window_key = tuple(f for f, _ in buffer)
            if window_key in row_lookup:
                target_dt, gpm_file = row_lookup[window_key]
                target_arr, _ = read_raster(Path(cfg["paths"]["train_dir"]) / cfg["target"]["folder"] / gpm_file)
                rmse = float(np.sqrt(np.mean((pred_mm - target_arr) ** 2)))
                self_check_rmses.append(rmse)
                print(f"    == matches labeled row (target={target_dt}) - rmse vs ground truth: {rmse:.4f}mm")

        time.sleep(tick_interval)

    print(f"\n{'=' * 60}")
    print(
        f"stream complete: {len(stream_frames)} ticks, {num_predictions} predictions made, "
        f"{len(self_check_rmses)} coincided exactly with a labeled row"
    )
    if self_check_rmses:
        print(
            f"self-check RMSE (streaming reconstruction vs ground truth): "
            f"mean={np.mean(self_check_rmses):.4f}  min={np.min(self_check_rmses):.4f}  max={np.max(self_check_rmses):.4f}"
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--location", default=None, help="val location to simulate (default: first val location)")
    parser.add_argument("--tick-interval", type=float, default=0.05, help="seconds between simulated frame arrivals")
    parser.add_argument("--max-ticks", type=int, default=60, help="cap total frames simulated (0 = no cap, full history)")
    args = parser.parse_args()

    cfg = load_config()
    location = args.location or cfg["split"]["val_locations"][0]
    run_simulation(location, args.tick_interval, args.max_ticks)