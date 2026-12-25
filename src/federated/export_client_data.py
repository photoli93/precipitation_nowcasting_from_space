"""Prepares the data of ONE federated client for a remote SuperNode (e.g. the Jetson).

Writes, in an output folder:
  - train_dataset.csv  the CSV restricted to this client's training rows: the remote
                       machine never sees the rows (locations, dates) of the other
                       satellites, nor the server-side validation rows;
  - files.txt          the image files those rows reference, relative to the data
                       folder, to feed `rsync --files-from`.

    python -m src.federated.export_client_data --satellite meteosat --out data/export/meteosat
"""
import argparse
import ast
from pathlib import Path

import pandas as pd

from src.data.io import exclude_known_bad_rows
from src.data.split import split_by_location
from src.federated.partition import CLIENT_SATELLITES
from src.federated.task import load_fl_config

ROW_ID = "_row_id"


def client_train_rows(raw_df: pd.DataFrame, cfg: dict, satellite: str) -> pd.DataFrame:
    """The rows of raw_df (CSV as read, frames column still a string) that the given
    client trains on, with the same filters as the federated training: known bad
    rows removed, validation locations removed, this satellite only."""
    parsed = raw_df.assign(**{ROW_ID: range(len(raw_df))})
    parsed["last_30_minutes_observation_filename"] = parsed["last_30_minutes_observation_filename"].apply(ast.literal_eval)
    parsed = exclude_known_bad_rows(parsed)
    train_df, _ = split_by_location(parsed, cfg["split"]["val_locations"])
    keep = train_df.loc[train_df["satellite_target"] == satellite, ROW_ID]
    return raw_df.iloc[sorted(keep)].reset_index(drop=True)


def referenced_files(rows: pd.DataFrame, cfg: dict) -> list[str]:
    """Input frames and target files of the given rows, relative to the data folder."""
    files = set()
    for _, row in rows.iterrows():
        sat_folder = cfg["satellites"][row["satellite_target"]]["folder"]
        for frame in ast.literal_eval(row["last_30_minutes_observation_filename"]):
            files.add(f"{sat_folder}/{frame}")
        files.add(f"{cfg['target']['folder']}/{row['gpm_imerg_filename']}")
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--satellite", choices=CLIENT_SATELLITES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_fl_config()
    data_dir = Path(cfg["paths"]["train_dir"])
    raw_df = pd.read_csv(data_dir / cfg["paths"]["train_csv"])
    rows = client_train_rows(raw_df, cfg, args.satellite)
    files = referenced_files(rows, cfg)

    missing = [f for f in files if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} referenced files are missing, e.g. {missing[:3]}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / cfg["paths"]["train_csv"], index=False)
    (args.out / "files.txt").write_text("\n".join(files) + "\n")
    size_mb = sum((data_dir / f).stat().st_size for f in files) / 1e6
    print(f"{args.satellite}: {len(rows)} training rows, {len(files)} files, {size_mb:.0f} MB")
    print(f"-> {args.out / cfg['paths']['train_csv']}")
    print(f"-> {args.out / 'files.txt'}")


if __name__ == "__main__":
    main()
