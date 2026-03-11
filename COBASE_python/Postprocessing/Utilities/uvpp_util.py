import os
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import optimize, stats


# -------------------------------------------------------------------
# CRPS subfunctions
# -------------------------------------------------------------------

def crps_normal(param, t_obs, t_ens, t_var, K):
    """CRPS objective for EMOS optimization (Gneiting et al. 2005).

    param: [a, B, c, d] where param[1:] are squared inside.
    t_ens: (n_train, K) design matrix with intercept column.
    t_var: (n_train,) ensemble variance.
    """
    param = param.copy()
    param[1:] = param[1:] ** 2

    MEAN = t_ens @ param[:K]
    VAR = param[K] + param[K + 1] * t_var
    SIGMA = np.sqrt(VAR)
    obs_stdz = (t_obs - MEAN) / SIGMA

    crps_obs = SIGMA * (
        obs_stdz * (2 * stats.norm.cdf(obs_stdz) - 1)
        + 2 * stats.norm.pdf(obs_stdz)
        - 1.0 / np.sqrt(np.pi)
    )

    return np.sum(crps_obs)


def crps_ensemble(obs, fcst):
    """CRPS for a discrete ensemble forecast (ECDF-based)."""
    fcst = np.sort(fcst.flatten())
    fun_ecdf = _ecdf(fcst)

    combined = np.sort(np.append(fcst, obs))
    diff = np.diff(combined)
    cdfs = fun_ecdf(combined)[: len(fcst)]
    indicator = (fcst > obs).astype(float)
    crps = np.sum((cdfs - indicator) ** 2 * diff)
    return crps


def crps_norm(obs, mu, sd):
    """Closed-form CRPS for normal distribution (Gneiting et al. 2005)."""
    z = (obs - mu) / sd
    crps = sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return crps


def _ecdf(data):
    """Return an ECDF function matching R's ecdf() behavior."""
    sorted_data = np.sort(data)
    n = len(sorted_data)

    def ecdf_func(x):
        x = np.asarray(x)
        return np.searchsorted(sorted_data, x, side="right") / n

    return ecdf_func


# -------------------------------------------------------------------
# EMOS fitting
# -------------------------------------------------------------------

def emos_T2M_mean_singleForecast(data_lt, trainingDays, ens_regex, obs_column):
    """Apply EMOS (CRPS minimization) with rolling training window.

    Returns DataFrame with columns: td, obs, ens_mu, ens_sd, crps_emos, crps_raw_ens.
    """
    # Group the ensemble members
    ens_cols = [c for c in data_lt.columns if pd.Series([c]).str.match(ens_regex).any()]
    ens_data = data_lt[ens_cols].values

    # Ensemble statistics
    ensmean = np.mean(ens_data, axis=1)
    enssd = np.std(ens_data, axis=1, ddof=1)
    ensvar = np.var(ens_data, axis=1, ddof=1)

    nd = len(data_lt["td"].unique())
    td_emos = trainingDays
    npred = 1

    ytime_values = data_lt["ytime"].values

    valid_records = []

    total_days = nd - td_emos
    print(f"  UVPP: {total_days} days to process", flush=True)
    uvpp_loop_start = time.time()

    for i_d in range(nd - td_emos):
        if i_d % 50 == 0 or i_d == total_days - 1:
            elapsed = time.time() - uvpp_loop_start
            print(f"    UVPP optim day {i_d+1}/{total_days} (elapsed: {elapsed:.1f}s)", flush=True)
        # Training and validation indices (0-based)
        train_dates = ytime_values[i_d: i_d + td_emos]
        valid_date = ytime_values[i_d + td_emos]

        train_mask = np.isin(data_lt["ytime"].values, train_dates)
        valid_mask = data_lt["ytime"].values == valid_date

        # Training data
        train_obs = data_lt.loc[train_mask, obs_column].values.astype(float)
        train_ensmean = ensmean[train_mask]
        train_ensvar = ensvar[train_mask]

        # Fit linear regression for initial values: obs ~ ensmean
        X_lm = np.column_stack([np.ones(len(train_ensmean)), train_ensmean])
        lm_coef, _, _, _ = np.linalg.lstsq(X_lm, train_obs, rcond=None)

        a_init = lm_coef[0]
        B_init = np.sqrt(abs(lm_coef[1]))
        c_init = np.sqrt(5.0)
        d_init = np.sqrt(1.0)

        par_init = np.array([a_init, B_init, c_init, d_init])

        t_obs = train_obs
        t_ens = np.column_stack([np.ones(len(train_ensmean)), train_ensmean])
        t_var = train_ensvar

        # CRPS minimization
        result = optimize.minimize(
            crps_normal,
            par_init,
            args=(t_obs, t_ens, t_var, t_ens.shape[1]),
            method="BFGS",
            options={"maxiter": int(1e7)},
        )

        # Transform parameters
        fitted_par = result.x.copy()
        fitted_par[1:] = fitted_par[1:] ** 2

        slopeCoef = fitted_par[: npred + 1]
        varCoef = fitted_par[npred + 1:]

        # Validation
        valid_ensmean = ensmean[valid_mask]
        valid_ensvar = ensvar[valid_mask]
        valid_obs_val = data_lt.loc[valid_mask, obs_column].values.astype(float)

        ens_mu = slopeCoef @ np.array([1.0, valid_ensmean[0]])
        ens_var = varCoef @ np.array([1.0, valid_ensvar[0]])
        ens_sd = np.sqrt(ens_var)

        crps_emos = crps_norm(valid_obs_val[0], ens_mu, ens_sd)

        valid_ens = ens_data[valid_mask][0]
        crps_raw = crps_ensemble(valid_obs_val[0], valid_ens)

        valid_td = data_lt.loc[valid_mask, "td"].values[0]

        valid_records.append({
            "td": valid_td,
            "obs": valid_obs_val[0],
            "ens_mu": float(ens_mu),
            "ens_sd": float(ens_sd),
            "crps_emos": float(crps_emos),
            "crps_raw_ens": float(crps_raw),
        })

    print(f"  UVPP loop done in {time.time() - uvpp_loop_start:.1f}s", flush=True)
    valid_df = pd.DataFrame(valid_records)
    return valid_df


# -------------------------------------------------------------------
# Compute UVPP for all stations and variables
# -------------------------------------------------------------------

def compute_uvpp(config, data, group_name, observation_columns, ensemble_regex):
    """Apply EMOS per (station, obs_column) group. Save and return results."""
    uvpp_frames = []
    stations = data["station"].unique()

    print("In Postprocessing/uvpp_util.py: Computing UVPP output...")

    for var_idx, obs_column in enumerate(observation_columns):
        ens_regex = ensemble_regex[var_idx]

        for station_nr in stations:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"{ts} | Computing UVPP for (station, obs) = ({station_nr}, {obs_column})")

            # Subset on station
            uvpp_data = data[data["station"] == station_nr].copy().reset_index(drop=True)

            emos_result = emos_T2M_mean_singleForecast(
                uvpp_data,
                config["UVPP_Training_Window"],
                ens_regex,
                obs_column,
            )

            emos_result["station"] = station_nr
            emos_result["obs_type"] = obs_column
            uvpp_frames.append(emos_result)

    print()

    uvpp = pd.concat(uvpp_frames, ignore_index=True)

    savename = os.path.join(config["cobase_dir"], config["results_folder"], "UVPP", f"uvpp_{group_name}.pkl")
    os.makedirs(os.path.dirname(savename), exist_ok=True)

    ts = datetime.now().strftime("%H:%M:%S")
    print(f"{ts} | In Postprocessing/uvpp_util.py: saving uvpp to {savename}")

    with open(savename, "wb") as f:
        pickle.dump(uvpp, f)

    return uvpp
