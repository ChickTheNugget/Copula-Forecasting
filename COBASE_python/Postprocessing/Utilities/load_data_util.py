import os
import pickle
import re

import numpy as np
import pandas as pd


def load_data(config, file_name="ifs_and_kis_dataset"):
    """Load CSV data, parse dates, add dense rank index."""
    path = os.path.join(config["cobase_dir"], config["data_folder"], "Datasets", file_name + ".csv")
    all_data = pd.read_csv(path)

    # Transformations
    all_data["date"] = pd.to_datetime(all_data["validTime"]).dt.date
    all_data["station"] = all_data["station"].astype("category")

    # Remove unused columns
    for col in ["X", "validTime", "runtime"]:
        if col in all_data.columns:
            all_data.drop(columns=[col], inplace=True)

    # Add date indices (dense rank)
    all_data = all_data.sort_values("date").reset_index(drop=True)
    all_data["td"] = all_data["date"].rank(method="dense").astype(int)

    # For compatibility
    all_data["ytime"] = all_data["date"]

    return all_data


def load_uvpp(config, file_name):
    """Load pickled uvpp DataFrame."""
    path = os.path.join(config["cobase_dir"], config["results_folder"], "UVPP", f"uvpp_{file_name}.pkl")
    with open(path, "rb") as f:
        uvpp = pickle.load(f)
    return uvpp


def load_sim_matrix(config, file_name):
    """Load pickled similarity matrix."""
    path = os.path.join(config["cobase_dir"], config["results_folder"], "SimilarityMatrix", f"simMatrix_{file_name}.pkl")
    with open(path, "rb") as f:
        sim_matrix = pickle.load(f)
    return sim_matrix


def load_dimension_transform(stations, observation_columns):
    """Return a closure that maps (station, obs_column) to a 0-based dimension index."""
    stations_list = list(stations)
    obs_list = list(observation_columns)

    def get_dimension(stat, obs):
        stat_idx = stations_list.index(stat)
        obs_idx = obs_list.index(obs)
        return stat_idx + len(stations_list) * obs_idx

    return get_dimension


def load_transformed_data(config, file_name):
    """Load pickled transformed data dict."""
    path = os.path.join(config["cobase_dir"], config["data_folder"], "ENS", f"transformed_data_{file_name}.pkl")
    with open(path, "rb") as f:
        transformed_data = pickle.load(f)
    return transformed_data


def load_score_env(config, file_name):
    """Load pickled score environment dict."""
    fName = os.path.join(config["cobase_dir"], config["results_folder"], "Scores", f"score_env_{file_name}.pkl")
    print(f"In Postprocessing/Utilities/load_data_util.py: fName == {fName}")
    if os.path.exists(fName):
        with open(fName, "rb") as f:
            return pickle.load(f)
    else:
        print(f"In Postprocessing/Utilities/load_data_util.py: The file {fName} does not exist.")
        return {}


def load_scores(res):
    """Return list of score names to iterate over."""
    input_scores = [
        "crps_list",
        "es_list",
        "vs0_list",
        "vs0w_list",
        "vs1_list",
        "vs1w_list",
    ]

    d = res["d"]
    observation_columns = res["observation_columns"]
    stations = res["stations"]

    # Generate per-station CRPS score names: "crps_obs-station"
    for obs_col in observation_columns:
        for stat in stations:
            input_scores.append(f"crps_{obs_col}-{stat}")

    return input_scores


def load_dm_statistics(config, file_name="all_data_kiri", comparison=False):
    """Load pickled DM statistics DataFrame."""
    if comparison:
        path = os.path.join(config["cobase_dir"], config["results_folder"], "TestStatistic",
                            f"dm_statistics_comparison_{file_name}.pkl")
    else:
        path = os.path.join(config["cobase_dir"], config["results_folder"], "TestStatistic",
                            f"dm_statistics_{file_name}.pkl")
    with open(path, "rb") as f:
        all_dfmc = pickle.load(f)
    return all_dfmc


def pretty_score_name(score_name):
    """Pretty-print a score name."""
    if re.match(r"^crps_\d+$", score_name):
        return re.sub(r"^crps_(\d+)$", r"CRPS-\1", score_name)

    mapping = {
        "crps_list": "CRPS",
        "es_list": "ES",
        "vs0_list": "VS-0.5",
        "vs0w_list": "VS-w-0.5",
        "vs1_list": "VS-1",
        "vs1w_list": "VS-w-1",
    }
    return mapping.get(score_name, "???")


def pretty_model_name(model_name):
    """Pretty-print a model name."""
    if model_name == "SimSchaake-CopGCAsh":
        return "SimShuffled GCA"

    if model_name.endswith("-66sh"):
        return pretty_model_name(model_name[:-5]) + "-66-sh"
    elif model_name.endswith("sh"):
        return pretty_model_name(model_name[:-2]) + "-sh"
    elif model_name.startswith("Sim"):
        return "Sim-" + pretty_model_name(model_name[3:])

    mapping = {
        "ens": "Raw Ensemble",
        "CopGCA": "GCA",
        "SimSchaake-H": "SimSchaake",
    }
    return mapping.get(model_name, model_name)
