import pandas as pd
import pytest

from src.federated.partition import CLIENT_SATELLITES, get_client_partition, partition_by_satellite


def make_df() -> pd.DataFrame:
    rows = []
    for satellite, locations in [("goes", ["florida", "texas"]), ("himawari", ["dhaka"]), ("meteosat", ["friuli", "borno"])]:
        for location in locations:
            for t in range(4):
                rows.append({"id": f"{location}_{t}", "satellite_target": satellite, "name_location": location})
    return pd.DataFrame(rows)


def test_one_partition_per_satellite():
    parts = partition_by_satellite(make_df())
    assert list(parts) == CLIENT_SATELLITES
    for satellite, part in parts.items():
        assert set(part["satellite_target"]) == {satellite}


def test_partitions_share_no_sample_and_cover_everything():
    df = make_df()
    ids = [set(part["id"]) for part in partition_by_satellite(df).values()]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert ids[i].isdisjoint(ids[j])
    assert set().union(*ids) == set(df["id"])
    assert sum(len(s) for s in ids) == len(df)


def test_partitions_share_no_location():
    locations = [set(part["name_location"]) for part in partition_by_satellite(make_df()).values()]
    assert locations[0].isdisjoint(locations[1]) and locations[1].isdisjoint(locations[2])


def test_partition_id_maps_to_a_fixed_satellite():
    df = make_df()
    for partition_id, satellite in enumerate(CLIENT_SATELLITES):
        assert set(get_client_partition(df, partition_id)["satellite_target"]) == {satellite}
    with pytest.raises(ValueError):
        get_client_partition(df, 3)


def test_unknown_satellite_is_rejected():
    df = make_df()
    df.loc[0, "satellite_target"] = "fengyun"
    with pytest.raises(ValueError):
        partition_by_satellite(df)