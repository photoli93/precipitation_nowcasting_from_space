import pandas as pd

def split_by_location(df: pd.DataFrame, val_locations: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_val = df["name_location"].isin(val_locations)
    train_df = df[~is_val].reset_index(drop=True)
    val_df = df[is_val].reset_index(drop=True)
    return train_df, val_df


if __name__ == "__main__":
    from src.config import load_config
    from src.data.io import load_annotations

    cfg = load_config()
    csv_path = f"{cfg['paths']['train_dir']}/{cfg['paths']['train_csv']}"
    df = load_annotations(csv_path)
    train_df, val_df = split_by_location(df, cfg["split"]["val_locations"])
    print("train rows:", len(train_df), "val rows:", len(val_df))
    print("val fraction:", len(val_df) / len(df))
    print("train/val locations disjoint:", set(train_df["name_location"]).isdisjoint(val_df["name_location"]))