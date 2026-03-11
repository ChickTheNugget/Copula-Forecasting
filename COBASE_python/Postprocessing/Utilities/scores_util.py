import time

import numpy as np
import properscoring as ps
from scipy.spatial.distance import cdist

from Postprocessing.Utilities.load_data_util import load_scores


def get_method_name(method, variant=None, shuffle=False):
    """Build method name string matching R convention."""
    if variant is not None:
        return get_method_name(method, variant=None, shuffle=shuffle) + "-" + variant

    method_name = method
    if shuffle:
        method_name = "COBASE-" + method_name
    return method_name


def crps_wrapper(mvpp_out, obs):
    """CRPS per (day, dim) using properscoring.crps_ensemble.

    Parameters
    ----------
    mvpp_out : ndarray (n, m, d)
    obs : ndarray (n, d)

    Returns
    -------
    ndarray (n, d)
    """
    n, m, d = mvpp_out.shape
    out = np.full((n, d), np.nan)
    for nn in range(n):
        for dd in range(d):
            out[nn, dd] = ps.crps_ensemble(obs[nn, dd], mvpp_out[nn, :, dd])
    return out


def es_wrapper(mvpp_out, obs):
    """Energy Score per day (vectorized).

    ES = (1/m) * sum_j ||y - x_j|| - (1/(2*m^2)) * sum_j sum_k ||x_j - x_k||
    """
    n, m, d = mvpp_out.shape
    out = np.empty(n)
    for nn in range(n):
        y = obs[nn, :]            # (d,)
        dat = mvpp_out[nn, :, :]  # (m, d)

        # Term 1: (1/m) * sum ||y - x_j||
        term1 = np.mean(np.linalg.norm(dat - y[np.newaxis, :], axis=1))

        # Term 2: (1/(2*m^2)) * sum_j sum_k ||x_j - x_k|| -- vectorized via cdist
        pairwise = cdist(dat, dat, metric='euclidean')
        term2 = np.sum(pairwise) / (2.0 * m * m)

        out[nn] = term1 - term2
    return out


def vs_wrapper(mvpp_out, obs, weight, p):
    """Variogram Score per day (vectorized).

    Parameters
    ----------
    mvpp_out : ndarray (n, m, d)
    obs : ndarray (n, d)
    weight : bool
    p : float

    Returns
    -------
    ndarray (n,)
    """
    if not isinstance(weight, bool):
        raise ValueError("'weight' must be bool")

    n, m, d = mvpp_out.shape

    # Build weight matrix
    if weight:
        idx = np.arange(d)
        w = np.zeros((d, d))
        diff_idx = np.abs(idx[:, None] - idx[None, :])
        mask = diff_idx > 0
        w[mask] = 1.0 / diff_idx[mask]
        nf = 0.5 * np.sum(w)
        w = w / nf
    else:
        w = np.ones((d, d))
        np.fill_diagonal(w, 0.0)

    # Precompute upper triangle indices (i < j only, since w is symmetric and diag=0)
    ii, jj = np.triu_indices(d, k=1)
    w_pairs = w[ii, jj]  # weights for upper triangle

    out = np.empty(n)
    for nn in range(n):
        y = obs[nn, :]            # (d,)
        dat = mvpp_out[nn, :, :]  # (m, d)

        # Obs differences for all pairs
        obs_diff = np.abs(y[ii] - y[jj]) ** p

        # Ensemble mean differences for all pairs -- vectorized
        ens_diff = np.mean(np.abs(dat[:, ii] - dat[:, jj]) ** p, axis=0)

        # VS = sum over pairs (symmetric, so multiply by 2 for off-diagonal)
        out[nn] = 2.0 * np.sum(w_pairs * (obs_diff - ens_diff) ** 2)

    return out


def add_scores(score_env, res, method, start_time):
    """Store CRPS, ES, VS scores in score_env dict."""
    import time as _t
    _t0 = _t.time()

    # CRPS
    crps = crps_wrapper(res["mvppout"], score_env["obs"])
    print(f"  [{method}] CRPS done in {_t.time()-_t0:.1f}s", flush=True); _t0 = _t.time()
    if "crps_list" not in score_env:
        score_env["crps_list"] = {}
    score_env["crps_list"][method] = crps

    # ES and VS
    tmp = eval_all_mult(res["mvppout"], score_env["obs"])
    print(f"  [{method}] ES+VS done in {_t.time()-_t0:.1f}s", flush=True)
    for key in ["es_list", "vs1_list", "vs1w_list", "vs0_list", "vs0w_list"]:
        if key not in score_env:
            score_env[key] = {}

    score_env["es_list"][method] = tmp["es"]
    score_env["vs1_list"][method] = tmp["vs1"]
    score_env["vs1w_list"][method] = tmp["vs1w"]
    score_env["vs0_list"][method] = tmp["vs0"]
    score_env["vs0w_list"][method] = tmp["vs0w"]

    if "mvpp_list" not in score_env:
        score_env["mvpp_list"] = {}
    score_env["mvpp_list"][method] = res["mvppout"]

    if "chosenCopula" in res and res["chosenCopula"] is not None:
        if "chosenCopula" not in score_env:
            score_env["chosenCopula"] = {}
        score_env["chosenCopula"][method] = res["chosenCopula"]
        if "params" not in score_env:
            score_env["params"] = {}
        score_env["params"][method] = res["params"]

    # Timing
    if "timing_list" not in score_env:
        score_env["timing_list"] = {}
    score_env["timing_list"][method] = time.time() - start_time


def eval_all_mult(mvpp_out, obs):
    """Compute ES and all VS variants."""
    esout = es_wrapper(mvpp_out, obs)
    vs1out = vs_wrapper(mvpp_out, obs, weight=False, p=1)
    vs1wout = vs_wrapper(mvpp_out, obs, weight=True, p=1)
    vs0out = vs_wrapper(mvpp_out, obs, weight=False, p=0.5)
    vs0wout = vs_wrapper(mvpp_out, obs, weight=True, p=0.5)
    return {"es": esout, "vs1": vs1out, "vs1w": vs1wout, "vs0": vs0out, "vs0w": vs0wout}
