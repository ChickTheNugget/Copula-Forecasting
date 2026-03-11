import os
import pickle
import re

import numpy as np
import pandas as pd
from itertools import product

from Postprocessing.Utilities.load_data_util import load_score_env, load_scores


def dm_test(e1, e2, h=1, power=1, varestimator="bartlett"):
    """Diebold-Mariano test statistic.

    Mirrors R's forecast::dm.test() with Bartlett kernel variance estimator.

    Parameters
    ----------
    e1, e2 : array-like
        Loss series for two forecasts.
    h : int
        Forecast horizon.
    power : int
        Power for loss differential (1 = absolute, 2 = squared).
    varestimator : str
        Variance estimator: 'acf' or 'bartlett'.

    Returns
    -------
    float : DM test statistic.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)

    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    d_bar = np.mean(d)

    if varestimator == "bartlett":
        # Bartlett kernel long-run variance estimator
        gamma_0 = np.var(d, ddof=0)
        gamma_sum = 0.0
        for k in range(1, h):
            gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
            weight = 1 - k / h
            gamma_sum += weight * gamma_k

        var_d = (gamma_0 + 2 * gamma_sum) / n
    else:
        # ACF-based (Harvey, Leybourne and Newbold)
        gamma_0 = np.var(d, ddof=0)
        gamma_sum = 0.0
        for k in range(1, h):
            gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
            gamma_sum += gamma_k
        var_d = (gamma_0 + 2 * gamma_sum) / n

    if var_d <= 0:
        return 0.0

    statistic = d_bar / np.sqrt(var_d)
    return statistic


def compute_dfmc(config, res, benchmark, count=0, bootstrap=True):
    """Compute DM test stats for all models and scores vs a benchmark.

    Returns DataFrame with columns: model, score, bootstrap_<count> or full.
    """
    # Models with scores
    input_models = [m for m in res.get("es_list", {}).keys() if m not in (benchmark, "EMOS")]

    # Score names
    input_scores = load_scores(res)

    np.random.seed(count)

    nout = res["nout"]
    if bootstrap:
        sample_indices = np.random.choice(nout, size=nout, replace=True)
        column_name = f"bootstrap_{count}"
    else:
        sample_indices = np.arange(nout)
        column_name = "full"

    # Build output dataframe
    rows = list(product(input_models, input_scores))
    dfmc = pd.DataFrame(rows, columns=["model", "score"])
    dfmc[column_name] = np.nan

    dm_power = 1
    varestimator = "bartlett"

    for this_model in input_models:
        for this_score in input_scores:
            ind = (dfmc["model"] == this_model) & (dfmc["score"] == this_score)

            if re.search(r"[0-9]+$", this_score) and not this_score.startswith("crps_list"):
                # Per-station CRPS: extract station number
                station_str = re.sub(r"[^-]+-", "", this_score)
                station_number = re.sub(r"[^0-9]", "", station_str)
                station_number = int(station_number)

                stations_list = res["stations"]
                n_col = stations_list.index(str(station_number))

                e1 = res["crps_list"][this_model][sample_indices, n_col]
                e2 = res["crps_list"][benchmark][sample_indices, n_col]

                if np.sum(np.abs(e1 - e2)) != 0:
                    tmp = dm_test(e1, e2, h=1, power=dm_power, varestimator=varestimator)
                else:
                    tmp = 0.0

            elif this_score == "crps_list":
                e1 = res["crps_list"][this_model][sample_indices]
                e2 = res["crps_list"][benchmark][sample_indices]

                # For matrices, sum across dimensions to get per-day CRPS
                if e1.ndim > 1:
                    e1 = np.mean(e1, axis=1)
                if e2.ndim > 1:
                    e2 = np.mean(e2, axis=1)

                if np.sum(np.abs(e1 - e2)) != 0:
                    tmp = dm_test(e1, e2, h=1, power=dm_power, varestimator=varestimator)
                else:
                    tmp = 0.0

            else:
                # ES or VS scores
                score_key = this_score  # e.g. "es_list", "vs0_list", etc.
                try:
                    e1_data = res[score_key][this_model][sample_indices]
                    e2_data = res[score_key][benchmark][sample_indices]
                    tmp = dm_test(e1_data, e2_data, h=1, power=dm_power, varestimator=varestimator)
                except Exception:
                    tmp = 0.0

            dfmc.loc[ind, column_name] = tmp

    return dfmc


def compute_DM_scores(config, file_name, benchmarks):
    """Compute DM test statistics with 100 bootstrap samples + 1 full sample."""
    import time as _time

    res = load_score_env(config, file_name)

    n_bootstrap_samples = 100
    all_dfmc = pd.DataFrame()

    print(f"DM: {len(benchmarks)} benchmarks, {n_bootstrap_samples} bootstrap samples", flush=True)

    for bm_idx, benchmark in enumerate(benchmarks):
        bm_start = _time.time()
        print(f"DM benchmark {bm_idx+1}/{len(benchmarks)}: {benchmark}", flush=True)

        # First compute the base (model, score) grid
        dfmc_base = compute_dfmc(config, res, benchmark, count=1, bootstrap=True)
        result_cols = {"model": dfmc_base["model"], "score": dfmc_base["score"]}
        result_cols[dfmc_base.columns[-1]] = dfmc_base.iloc[:, -1]

        for i in range(2, n_bootstrap_samples + 1):
            if i % 25 == 0:
                print(f"  Bootstrap {i}/{n_bootstrap_samples} ({_time.time()-bm_start:.1f}s)", flush=True)
            df = compute_dfmc(config, res, benchmark, count=i, bootstrap=True)
            result_cols[df.columns[-1]] = df.iloc[:, -1]

        df_full = compute_dfmc(config, res, benchmark, bootstrap=False)
        result_cols[df_full.columns[-1]] = df_full.iloc[:, -1]

        dfmc = pd.DataFrame(result_cols)
        dfmc["benchmark"] = benchmark

        all_dfmc = pd.concat([all_dfmc, dfmc], ignore_index=True)
        print(f"  DM benchmark '{benchmark}' completed in {_time.time()-bm_start:.1f}s", flush=True)

    fName = os.path.join(config["cobase_dir"], config["results_folder"], "TestStatistic",
                         f"dm_statistics_{file_name}.pkl")
    print(f"In Postprocessing/Utilities/DM_util.py: Saving scores in: {fName}", flush=True)
    os.makedirs(os.path.dirname(fName), exist_ok=True)

    with open(fName, "wb") as f:
        pickle.dump(all_dfmc, f)
