from src.config import load_config
from src.data.dataset import PrecipitationDataset
from src.data.io import load_annotations
from src.data.split import split_by_location

# Loading config file and train_df for tests
def load_train_df():
    config = load_config()
    csv_path = f"{config['paths']['train_dir']}/{config['paths']['train_csv']}"
    train_df = load_annotations(csv_path)
    return config, train_df

# Test 1 : No missing frame, test of shape
def test_dataset_shape_with_3_frames():
    config, train_df = load_train_df()
    obs_len = train_df["last_30_minutes_observation_filename"].apply(len)
    idx = obs_len[obs_len == 3].index[0]
    ds = PrecipitationDataset(train_df, config["paths"]["train_dir"], config)
    x, y = ds[idx]

    satellite = train_df.iloc[idx]["satellite_target"]
    num_bands = len(config["satellites"][satellite]["bands"])
    num_frames = config["data"]["num_input_frames"]
    target_size = config["target"]["image_size"]

    assert x.shape == (num_frames * num_bands, target_size, target_size)
    assert y.shape == (1, target_size, target_size)

# Test 2 : Missing one frame, test of shape
def test_dataset_shape_with_2_frames():
    config, train_df = load_train_df()
    obs_len = train_df["last_30_minutes_observation_filename"].apply(len)
    idx = obs_len[obs_len == 2].index[0]
    ds = PrecipitationDataset(train_df, config["paths"]["train_dir"], config)
    x, y = ds[idx]

    satellite = train_df.iloc[idx]["satellite_target"]
    num_bands = len(config["satellites"][satellite]["bands"])
    num_frames = config["data"]["num_input_frames"]
    target_size = config["target"]["image_size"]

    assert x.shape == (num_frames * num_bands, target_size, target_size)
    assert y.shape == (1, target_size, target_size)

# Test 3 : Missing 2 frames, test of shape
def test_dataset_shape_with_1_frame():
    config, train_df = load_train_df()
    obs_len = train_df["last_30_minutes_observation_filename"].apply(len)
    idx = obs_len[obs_len == 1].index[0]
    ds = PrecipitationDataset(train_df, config["paths"]["train_dir"], config)
    x, y = ds[idx]

    satellite = train_df.iloc[idx]["satellite_target"]
    num_bands = len(config["satellites"][satellite]["bands"])
    num_frames = config["data"]["num_input_frames"]
    target_size = config["target"]["image_size"]

    assert x.shape == (num_frames * num_bands, target_size, target_size)
    assert y.shape == (1, target_size, target_size)

# Test 4 : Missing all frames, test of shape
def test_dataset_shape_with_0_frames():
    config, train_df = load_train_df()
    obs_len = train_df["last_30_minutes_observation_filename"].apply(len)
    idx = obs_len[obs_len == 0].index[0]
    ds = PrecipitationDataset(train_df, config["paths"]["train_dir"], config)
    x, y = ds[idx]

    satellite = train_df.iloc[idx]["satellite_target"]
    num_bands = len(config["satellites"][satellite]["bands"])
    num_frames = config["data"]["num_input_frames"]
    target_size = config["target"]["image_size"]

    assert x.shape == (num_frames * num_bands, target_size, target_size)
    assert y.shape == (1, target_size, target_size)

# Test 5 : Validation locations differents than train locations
def test_split_by_location_is_disjoint():
    config, train_df = load_train_df()
    train_split, val_split = split_by_location(train_df, config["split"]["val_locations"])
    train_locations = set(train_split["name_location"])
    val_locations = set(val_split["name_location"])

    assert train_locations.isdisjoint(val_locations)
    assert len(train_split) + len(val_split) == len(train_df)