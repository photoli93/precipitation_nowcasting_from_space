"""Checks for the deployment-mode pieces: Flower App config, per-machine data
location, reduced config and the per-client data export."""
import ast
from pathlib import Path

import pandas as pd
import tomli
from flwr.common.config import validate_config
from flwr.serverapp import ServerApp

from src.config import PROJECT_ROOT
from src.federated import server_app
from src.federated.export_client_data import client_train_rows, referenced_files
from src.federated.task import limit_rows, load_fl_config


def read_pyproject() -> dict:
    return tomli.loads((PROJECT_ROOT / "pyproject.toml").read_text())


def test_pyproject_is_a_valid_flower_app():
    is_valid, errors, _ = validate_config(read_pyproject(), check_module=True, project_dir=PROJECT_ROOT)
    assert is_valid, errors


def test_deployment_server_app_reads_only_declared_run_config_keys():
    assert isinstance(server_app.app, ServerApp)
    declared = set(read_pyproject()["tool"]["flwr"]["app"]["config"])
    source = Path(server_app.__file__).read_text()
    used = {node.slice.value for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == "rc" and isinstance(node.slice, ast.Constant)}
    assert used == declared


def test_project_root_moves_data_paths(tmp_path):
    cfg = load_fl_config(tmp_path)
    assert cfg["paths"]["train_dir"].startswith(str(tmp_path))
    assert cfg["paths"]["processed_dir"] == str(tmp_path / "data" / "processed")
    assert load_fl_config()["paths"]["processed_dir"] == str(PROJECT_ROOT / "data" / "processed")
    assert load_fl_config("")["paths"]["processed_dir"] == str(PROJECT_ROOT / "data" / "processed")


def test_limit_rows_is_a_fixed_subset():
    df = pd.DataFrame({"x": range(100)})
    assert len(limit_rows(df, 0, seed=0)) == 100
    assert len(limit_rows(df, 500, seed=0)) == 100
    subset = limit_rows(df, 10, seed=0)
    assert len(subset) == 10
    assert subset["x"].tolist() == limit_rows(df, 10, seed=0)["x"].tolist()


def test_export_keeps_only_the_client_training_rows():
    cfg = load_fl_config()
    val_location = cfg["split"]["val_locations"][0]
    raw = pd.DataFrame({
        "name_location": ["paris", "paris", val_location, "paris", "lima"],
        "satellite_target": ["meteosat", "meteosat", "meteosat", "goes", "goes"],
        "last_30_minutes_observation_filename": [
            "['m1.tif', 'm2.tif']", "['m2.tif', 'm3.tif']", "['v1.tif']",
            "['train_jamaica_GOES_20251020_1610.tif']", "['g1.tif']"],
        "gpm_imerg_filename": ["t1.tif", "t2.tif", "tv.tif", "tbad.tif", "tg.tif"],
    })
    rows = client_train_rows(raw, cfg, "meteosat")
    assert rows["gpm_imerg_filename"].tolist() == ["t1.tif", "t2.tif"]
    # frames column stays a string, exactly as in the original CSV
    assert rows["last_30_minutes_observation_filename"].iloc[0] == "['m1.tif', 'm2.tif']"
    sat_folder = cfg["satellites"]["meteosat"]["folder"]
    target_folder = cfg["target"]["folder"]
    assert referenced_files(rows, cfg) == sorted([
        f"{sat_folder}/m1.tif", f"{sat_folder}/m2.tif", f"{sat_folder}/m3.tif",
        f"{target_folder}/t1.tif", f"{target_folder}/t2.tif"])
    assert client_train_rows(raw, cfg, "goes")["gpm_imerg_filename"].tolist() == ["tg.tif"]
