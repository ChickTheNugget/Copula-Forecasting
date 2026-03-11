import os
import pickle
from datetime import datetime

import numpy as np

from Postprocessing.Utilities.load_data_util import load_dimension_transform, load_uvpp


def transform_data(config, data, file_name, observation_columns, ensemble_regex, store_uvpp=True):
    """Build 3D arrays for ensemble forecasts, observations, and EMOS output.

    Arrays use 0-based indexing. Shapes:
        ensfc:      (nout, m, d)
        ensfc_init: (trainingDays, m, d)
        obs:        (nout, d)
        obs_init:   (trainingDays, d)
        pp_out:     (nout, d, 2)   [mu, sd]
        pp_out_init:(trainingDays, d, 2)
    """
    print("running transform data...")

    stations = data["station"].unique()
    days = sorted(data["td"].unique())
    trainingDays = config["UVPP_Training_Window"] + config["MVPP_Training_Window"]
    nout = len(days) - trainingDays
    d = len(stations) * len(observation_columns)
    get_dimension = load_dimension_transform(stations, observation_columns)

    # Number of ensemble members (from first regex)
    ens_cols_first = [c for c in data.columns if __import__("re").match(ensemble_regex[0], c)]
    m = len(ens_cols_first)

    ##############################################
    ## Ensemble and observation data structures ##
    ##############################################

    print("Formatting ensemble and observations...")

    ensfc_init = np.full((trainingDays, m, d), np.nan)
    ensfc = np.full((nout, m, d), np.nan)
    obs_init = np.full((trainingDays, d), np.nan)
    obs = np.full((nout, d), np.nan)

    for var_idx, obs_column in enumerate(observation_columns):
        ens_regex_v = ensemble_regex[var_idx]
        ensemble_cols = [c for c in data.columns if __import__("re").match(ens_regex_v, c)]

        for station_nr in stations:
            dd = get_dimension(station_nr, obs_column)

            ts = datetime.now().strftime("%H:%M:%S")
            print(f"{ts} | Creating ensemble structures for (station, obs) = ({station_nr}, {obs_column})")

            for day_idx, day_val in enumerate(days):
                dat = data[(data["td"] == day_val) & (data["station"] == station_nr)]
                ens_values = dat[ensemble_cols].values.flatten()
                obs_value = dat[obs_column].values[0]

                if day_idx < trainingDays:
                    ensfc_init[day_idx, :, dd] = ens_values
                    obs_init[day_idx, dd] = obs_value
                else:
                    ensfc[day_idx - trainingDays, :, dd] = ens_values
                    obs[day_idx - trainingDays, dd] = obs_value

    if store_uvpp:
        #################
        ## EMOS output ##
        #################

        print("\nFormatting EMOS output...")

        uvpp = load_uvpp(config, file_name)

        pp_out = np.full((nout, d, 2), np.nan)
        pp_out_init = np.full((trainingDays, d, 2), np.nan)

        for var_idx, obs_column in enumerate(observation_columns):

            for station_nr in stations:
                dd = get_dimension(station_nr, obs_column)

                ts = datetime.now().strftime("%H:%M:%S")
                print(f"{ts} | Storing EMOS output for (station, obs) = ({station_nr}, {obs_column})")

                for day_idx in range(trainingDays):
                    temp = uvpp[
                        (uvpp["td"] == days[day_idx])
                        & (uvpp["station"] == station_nr)
                        & (uvpp["obs_type"] == obs_column)
                    ]
                    if len(temp) > 0:
                        pp_out_init[day_idx, dd, 0] = temp["ens_mu"].values[0]
                        pp_out_init[day_idx, dd, 1] = temp["ens_sd"].values[0]

                for day_idx in range(trainingDays, len(days)):
                    temp = uvpp[
                        (uvpp["td"] == days[day_idx])
                        & (uvpp["station"] == station_nr)
                        & (uvpp["obs_type"] == obs_column)
                    ]
                    if len(temp) > 0:
                        pp_out[day_idx - trainingDays, dd, 0] = temp["ens_mu"].values[0]
                        pp_out[day_idx - trainingDays, dd, 1] = temp["ens_sd"].values[0]
    else:
        pp_out = None
        pp_out_init = None

    transformed_data = {
        "obs": obs,
        "obs_init": obs_init,
        "ensfc": ensfc,
        "ensfc_init": ensfc_init,
        "pp_out": pp_out,
        "pp_out_init": pp_out_init,
    }

    savename = os.path.join(config["cobase_dir"], config["data_folder"], "ENS", f"transformed_data_{file_name}.pkl")
    os.makedirs(os.path.dirname(savename), exist_ok=True)
    print(f"in ensfc_util.py/transform_data, saving transformed_data to {savename}")
    with open(savename, "wb") as f:
        pickle.dump(transformed_data, f)

    return transformed_data
