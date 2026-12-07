import pandas as pd

# One federated client per satellite: each geostationary satellite only sees its
# own part of the globe, which gives a natural (and realistic) non-IID split.
# The order is fixed so that partition_id 0/1/2 always means the same satellite.
CLIENT_SATELLITES = ["goes", "himawari", "meteosat"]


def partition_by_satellite(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Splits an annotation dataframe into one dataframe per satellite."""
    unknown = set(df["satellite_target"]) - set(CLIENT_SATELLITES)
    if unknown:
        raise ValueError(f"rows from satellites without a client: {sorted(unknown)}")
    return {
        satellite: df[df["satellite_target"] == satellite].reset_index(drop=True)
        for satellite in CLIENT_SATELLITES
    }


def get_client_partition(df: pd.DataFrame, partition_id: int) -> pd.DataFrame:
    """Returns the rows owned by one client (partition_id = index in CLIENT_SATELLITES)."""
    if not 0 <= partition_id < len(CLIENT_SATELLITES):
        raise ValueError(f"partition_id must be in [0, {len(CLIENT_SATELLITES) - 1}], got {partition_id}")
    return partition_by_satellite(df)[CLIENT_SATELLITES[partition_id]]


if __name__ == "__main__":
    from src.config import load_config
    from src.data.io import exclude_known_bad_rows, load_annotations
    from src.data.split import split_by_location

    cfg = load_config()
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = exclude_known_bad_rows(load_annotations(csv_path))
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])
    for split_name, split_df in [("train", train_df), ("val", val_df)]:
        for satellite, part in partition_by_satellite(split_df).items():
            share = len(part) / len(split_df)
            print(f"{split_name:5s} {satellite:9s} rows={len(part):5d} share={share:.2f} "
                  f"locations={part['name_location'].nunique()}")