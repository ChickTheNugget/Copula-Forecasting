import time
import warnings

import numpy as np
from scipy import stats

# Suppress copulae warnings about negative tau (expected for Gumbel with uncorrelated data)
warnings.filterwarnings("ignore", message=".*tau must be >= 0.*")

from Postprocessing.Utilities.scores_util import get_method_name, add_scores


def rank_random(x):
    """Equivalent to R's rank(x, ties.method='random').

    Returns 1-based ranks. Ties are broken randomly.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=int)

    # Group ties and shuffle within groups
    i = 0
    while i < n:
        j = i + 1  # Always advance at least one position
        val = x[order[i]]
        # NaN == NaN is False, so use np.isnan check for NaN grouping
        if np.isnan(val):
            while j < n and np.isnan(x[order[j]]):
                j += 1
        else:
            while j < n and x[order[j]] == val:
                j += 1
        # Indices i..j-1 are tied
        tie_indices = order[i:j].copy()
        np.random.shuffle(tie_indices)
        for k, idx in enumerate(tie_indices):
            ranks[idx] = i + k + 1  # 1-based
        i = j
    return ranks


# -------------------------------------------------------------------
# Main dispatcher
# -------------------------------------------------------------------

def mvpp(method, transformed_data, score_env, trainingWindow=None, variant=None,
         EMOS_sample=None, MVPP_sample=None, ECC_out=None, saveScores=True,
         shuffle=False, mvsample_fallback=None, output_dim=None, sim_matrix=None,
         boostRVM=None, parallelization=False, addTrainingDays=False):
    """Main MVPP dispatcher matching R's mvpp() function."""

    method_name = get_method_name(method, variant, shuffle)
    if addTrainingDays:
        method_name = f"{method_name}-{trainingWindow}"

    print(f"In Postprocessing/Utilities/mvpp_methods.py: Starting {method_name} ...", flush=True)

    start_time = time.time()
    np.random.seed(2025)

    # Extract data
    ensfc = transformed_data["ensfc"]
    ensfc_init = transformed_data["ensfc_init"]
    obs = transformed_data["obs"]
    obs_init = transformed_data["obs_init"]
    postproc_out = transformed_data["pp_out"]
    postproc_out_init = transformed_data["pp_out_init"]

    n, m, d = ensfc.shape

    if output_dim is None:
        output_dim = m

    if not shuffle:
        dispatch = {
            "EMOS": lambda: mvpp_emos(variant, n, m, d, ensfc, postproc_out, output_dim),
            "ECC": lambda: mvpp_ecc(n, m, d, ensfc, EMOS_sample),
            "SSh-H": lambda: mvpp_ssh(n, m, d, obs_init, obs, EMOS_sample, output_dim),
            "SimSchaake": lambda: mvpp_sim_ssh(n, m, d, obs_init, obs, EMOS_sample, sim_matrix, output_dim),
            "SSh-I14": lambda: mvpp_ssh_interval14(n, m, d, obs_init, obs, EMOS_sample, output_dim),
            "GCA": lambda: mvpp_gca(n, m, d, obs_init, obs, postproc_out_init, postproc_out, EMOS_sample, trainingWindow, output_dim),
            "CopGCA": lambda: mvpp_cop_gca(n, m, d, obs_init, obs, postproc_out_init, postproc_out, EMOS_sample, trainingWindow, output_dim),
            "Clayton": lambda: mvpp_arch(method, n, m, d, obs_init, obs, postproc_out_init, postproc_out, EMOS_sample, trainingWindow, output_dim),
            "Frank": lambda: mvpp_arch(method, n, m, d, obs_init, obs, postproc_out_init, postproc_out, EMOS_sample, trainingWindow, output_dim),
            "Gumbel": lambda: mvpp_arch(method, n, m, d, obs_init, obs, postproc_out_init, postproc_out, EMOS_sample, trainingWindow, output_dim),
        }
        res = dispatch[method]()
    else:
        res = mvpp_shuffle(n, m, d, EMOS_sample, MVPP_sample)

    elapsed = time.time() - start_time
    print(f"  {method_name} method completed in {elapsed:.1f}s", flush=True)

    score_env["lastResult"] = res

    if saveScores:
        add_scores(score_env, res, method_name, start_time)
        print(f"In Postprocessing/Utilities/mvpp_methods.py: Saving {method_name} ...", flush=True)

    return res


# -------------------------------------------------------------------
# EMOS variants
# -------------------------------------------------------------------

def mvpp_emos(variant, n, m, d, ensfc, postproc_out, output_dim):
    mvppout = np.full((n, output_dim, d), np.nan)

    if variant == "R":
        for nn in range(n):
            for dd in range(d):
                par = postproc_out[nn, dd, :]
                mvppout[nn, :, dd] = np.random.normal(par[0], par[1], size=output_dim)

    elif variant == "Q":
        qlevels = np.arange(1, output_dim + 1) / (output_dim + 1)
        for nn in range(n):
            for dd in range(d):
                par = postproc_out[nn, dd, :]
                mvppout[nn, :, dd] = stats.norm.ppf(qlevels, loc=par[0], scale=par[1])

    elif variant == "QO":
        qlevels = (np.arange(1, output_dim + 1) - 0.5) / output_dim
        for nn in range(n):
            for dd in range(d):
                par = postproc_out[nn, dd, :]
                mvppout[nn, :, dd] = stats.norm.ppf(qlevels, loc=par[0], scale=par[1])

    elif variant == "S":
        breakpoints = np.arange(0, output_dim + 1) / output_dim
        qlevels = np.random.uniform(breakpoints[:output_dim], breakpoints[1:])
        for nn in range(n):
            for dd in range(d):
                par = postproc_out[nn, dd, :]
                mvppout[nn, :, dd] = stats.norm.ppf(qlevels, loc=par[0], scale=par[1])

    elif variant == "T":
        for nn in range(n):
            for dd in range(d):
                ensfc_tmp = ensfc[nn, :, dd]
                ens_par = [np.mean(ensfc_tmp), np.std(ensfc_tmp, ddof=1)]
                qlevels = stats.norm.cdf(ensfc_tmp, loc=ens_par[0], scale=ens_par[1])
                postproc_par = postproc_out[nn, dd, :]
                mvppout[nn, :, dd] = stats.norm.ppf(qlevels, loc=postproc_par[0], scale=postproc_par[1])

    return {"mvppout": mvppout}


# -------------------------------------------------------------------
# ECC
# -------------------------------------------------------------------

def mvpp_ecc(n, m, d, ensfc, EMOS_sample):
    mvppout = np.full((n, m, d), np.nan)

    for nn in range(n):
        for dd in range(d):
            ensfc_tmp = ensfc[nn, :, dd]
            ranks = rank_random(ensfc_tmp)
            # Reorder EMOS_sample by ranks (1-based to 0-based)
            mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]

    return {"mvppout": mvppout}


# -------------------------------------------------------------------
# Schaake Shuffle
# -------------------------------------------------------------------

def mvpp_ssh(n, m, d, obs_init, obs, EMOS_sample, output_dim):
    mvppout = np.full((n, output_dim, d), np.nan)
    obs_all = np.concatenate([obs_init, obs], axis=0)

    for nn in range(n):
        # Sample from available past forecast cases (0-based: indices 0..obs_init.shape[0]+nn-1)
        pool_size = obs_init.shape[0] + nn
        obs_IDs = np.random.choice(pool_size, size=output_dim, replace=False)

        for dd in range(d):
            obs_tmp = obs_all[obs_IDs, dd]
            ranks = rank_random(obs_tmp)
            mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]

    return {"mvppout": mvppout}


# -------------------------------------------------------------------
# Similarity-based Schaake Shuffle
# -------------------------------------------------------------------

def mvpp_sim_ssh(n, m, d, obs_init, obs, EMOS_sample, sim_matrix, output_dim):
    mvppout = np.full((n, output_dim, d), np.nan)
    obs_all = np.concatenate([obs_init, obs], axis=0)

    for nn in range(n):
        # Index in sim_matrix (0-based: obs_init rows + nn)
        t = nn + obs_init.shape[0]

        sim_values = sim_matrix[t, :]

        # Sort by similarity descending
        sorted_indices = np.argsort(-sim_values)
        # Remove self
        sorted_indices = sorted_indices[sorted_indices != t]
        # Remove first 30 (UVPP training window NAs) - 0-based: indices < 30
        sorted_indices = sorted_indices[sorted_indices >= 30]

        obs_IDs = sorted_indices[:output_dim]

        for dd in range(d):
            obs_tmp = obs_all[obs_IDs, dd]
            ranks = rank_random(obs_tmp)
            mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]

    return {"mvppout": mvppout}


# -------------------------------------------------------------------
# SSh-I14 (14-day interval Schaake Shuffle)
# -------------------------------------------------------------------

def getCentralDays(value, minRange, maxRange):
    """Find central days separated by 365, starting from smallest."""
    DAYS_PER_YEAR = 365
    smallest_value = int(value - DAYS_PER_YEAR * ((value - minRange) // DAYS_PER_YEAR))
    largest_value = int(value + DAYS_PER_YEAR * ((maxRange - value) // DAYS_PER_YEAR))
    return list(range(smallest_value, largest_value + 1, DAYS_PER_YEAR))


def getIntervals(day, minRange, maxRange, interval_length):
    """Get all day indices within interval_length of central days."""
    central_days = getCentralDays(day, minRange, maxRange)
    intervals = []
    for x in central_days:
        lo = max(minRange, x - interval_length)
        hi = min(maxRange, x + interval_length)
        intervals.extend(range(lo, hi + 1))
    return intervals


def mvpp_ssh_interval14(n, m, d, obs_init, obs, EMOS_sample, output_dim):
    mvppout = np.full((n, output_dim, d), np.nan)
    obs_all = np.concatenate([obs_init, obs], axis=0)

    for nn in range(n):
        # R uses 1-based day=nn (1..n), minRange=1, maxRange=dim(obs_all)[1]
        # In Python: day=nn+1, minRange=1, maxRange=obs_all.shape[0]
        # But the interval indices are then 1-based, so we convert to 0-based
        pool = getIntervals(day=nn + 1, minRange=1, maxRange=obs_all.shape[0], interval_length=14)
        # Convert 1-based to 0-based
        pool_0based = [p - 1 for p in pool]
        obs_IDs = np.random.choice(pool_0based, size=output_dim, replace=False)

        for dd in range(d):
            obs_tmp = obs_all[obs_IDs, dd]
            ranks = rank_random(obs_tmp)
            mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]

    return {"mvppout": mvppout}


# -------------------------------------------------------------------
# Random clip helper
# -------------------------------------------------------------------

def random_clip(x, delta):
    """Clip values to (delta/2, 1-delta/2) with random values in extremes."""
    x = np.asarray(x, dtype=float)
    lower_extreme = np.random.uniform(delta / 2, delta, size=len(x))
    upper_extreme = np.random.uniform(1 - delta, 1 - delta / 2, size=len(x))

    x_new = np.where(x < delta, lower_extreme, np.where(x > 1 - delta, upper_extreme, x))
    return x_new


# -------------------------------------------------------------------
# Latent observation engine (for copula methods)
# -------------------------------------------------------------------

def mvpp_latent_obs(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
                    function_on_latent_obs, trainingWindow, output_dim, sim_matrix=None):
    """Core engine for copula-based methods. Computes latent Gaussian observations
    and passes them to function_on_latent_obs."""
    import time as _time
    print(f"  mvpp_latent_obs: n={n} days, d={d} dims", flush=True)
    latent_start = _time.time()

    mvppout = np.full((n, output_dim, d), np.nan)
    chosenCopula = np.full(n, np.nan, dtype=object)
    params = np.full(n, np.nan, dtype=object)

    obs_all = np.concatenate([obs_init, obs], axis=0)
    pp_all = np.concatenate([postproc_out_init, postproc_out], axis=0)

    for nn in range(n):
        if nn % 50 == 0 or nn == n - 1:
            print(f"    Copula fitting day {nn+1}/{n} ({_time.time()-latent_start:.1f}s)", flush=True)
        # Retrieve training IDs
        if sim_matrix is None:
            # Past trainingWindow days (0-based)
            start = obs_init.shape[0] + nn - trainingWindow
            end = obs_init.shape[0] + nn
            train_IDs = list(range(start, end))
        else:
            t = nn + obs_init.shape[0]
            sim_values = sim_matrix[t, :]
            sorted_indices = np.argsort(-sim_values)
            sorted_indices = sorted_indices[sorted_indices >= trainingWindow]
            train_IDs = sorted_indices[:output_dim]

        obs_train = obs_all[train_IDs, :]
        pp_train = pp_all[train_IDs, :, :]
        pp_test = postproc_out[nn, :, :]

        # Latent Gaussian observations
        obs_latent_gaussian = (obs_train - pp_train[:, :, 0]) / pp_train[:, :, 1]
        obs_train_CDF = stats.norm.cdf(obs_latent_gaussian)

        out = function_on_latent_obs(
            obs_latent_gaussian=obs_latent_gaussian,
            obs_train_CDF=obs_train_CDF,
            mean_values=pp_test[:, 0],
            sd_values=pp_test[:, 1],
            pp_train=pp_train,
            pp_test=pp_test,
            nn=nn,
        )

        mvppout[nn, :, :] = out["mvppout"]
        if out.get("chosenCopula") is not None:
            chosenCopula[nn] = out["chosenCopula"]
        if out.get("params") is not None:
            params[nn] = out["params"]

    print(f"  mvpp_latent_obs completed in {_time.time()-latent_start:.1f}s", flush=True)
    return {"mvppout": mvppout, "chosenCopula": chosenCopula, "params": params}


# -------------------------------------------------------------------
# Shuffle (COBASE)
# -------------------------------------------------------------------

def mvpp_shuffle(n, m, d, EMOS_sample, MVPP_sample):
    mvppout = np.full(EMOS_sample.shape, np.nan)

    for nn in range(n):
        for dd in range(d):
            obs_tmp = MVPP_sample[nn, :, dd]
            ranks = rank_random(obs_tmp)
            mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]

    return {"mvppout": mvppout}


# -------------------------------------------------------------------
# GCA (Gaussian Copula Approximation via sample covariance)
# -------------------------------------------------------------------

def mvpp_gca(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
             EMOS_sample, trainingWindow, output_dim, sim_matrix=None):

    def function_on_latent_obs(obs_latent_gaussian, obs_train_CDF, mean_values,
                               sd_values, pp_train, pp_test, nn):
        cov_obs = np.cov(obs_latent_gaussian, rowvar=False)
        mvsample = np.random.multivariate_normal(np.zeros(d), cov_obs, size=output_dim)
        return {"mvppout": mvsample, "chosenCopula": None, "params": None}

    res = mvpp_latent_obs(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
                          function_on_latent_obs, trainingWindow, output_dim, sim_matrix)
    return {"mvppout": res["mvppout"]}


# -------------------------------------------------------------------
# CopGCA (Gaussian copula via itau fitting)
# -------------------------------------------------------------------

def mvpp_cop_gca(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
                 EMOS_sample, trainingWindow, output_dim, sim_matrix=None):
    import pyvinecopulib as pv

    def function_on_latent_obs(obs_latent_gaussian, obs_train_CDF, mean_values,
                               sd_values, pp_train, pp_test, nn):
        try:
            cop = pv.Vinecop(d=d)
            controls = pv.FitControlsVinecop(family_set=[pv.BicopFamily.gaussian])
            cop.select(obs_train_CDF, controls=controls)
            u_sample = cop.simulate(output_dim)
            mvsample = np.empty((output_dim, d))
            for i in range(d):
                mvsample[:, i] = stats.norm.ppf(u_sample[:, i], loc=mean_values[i], scale=sd_values[i])
        except Exception as e:
            # Fall back to independent marginals
            mvsample = np.empty((output_dim, d))
            for i in range(d):
                mvsample[:, i] = np.random.normal(mean_values[i], sd_values[i], size=output_dim)

        return {"mvppout": mvsample, "chosenCopula": None, "params": None}

    res = mvpp_latent_obs(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
                          function_on_latent_obs, trainingWindow, output_dim, sim_matrix)
    return {"mvppout": res["mvppout"]}


# -------------------------------------------------------------------
# Archimedean copulas (Clayton, Frank, Gumbel)
# -------------------------------------------------------------------

def mvpp_arch(method, n, m, d, obs_init, obs, postproc_out_init, postproc_out,
              EMOS_sample, trainingWindow, output_dim, sim_matrix=None):
    import pyvinecopulib as pv

    family_map = {
        "Clayton": pv.BicopFamily.clayton,
        "Frank": pv.BicopFamily.frank,
        "Gumbel": pv.BicopFamily.gumbel,
    }

    def function_on_latent_obs(obs_latent_gaussian, obs_train_CDF, mean_values,
                               sd_values, pp_train, pp_test, nn):
        import time as _time
        _fit_start = _time.time()

        family = family_map[method]
        is_indep = False
        chosenCopula = method
        fitted_params = None

        try:
            cop = pv.Vinecop(d=d)
            controls = pv.FitControlsVinecop(family_set=[family])
            cop.select(obs_train_CDF, controls=controls)
            u_sample = cop.simulate(output_dim)

            mvsample = np.empty((output_dim, d))
            for i in range(d):
                mvsample[:, i] = stats.norm.ppf(u_sample[:, i], loc=mean_values[i], scale=sd_values[i])

            # Extract parameter from the first pair copula
            pair_cop = cop.get_pair_copula(0, 0)
            if pair_cop.family != pv.BicopFamily.indep:
                fitted_params = float(pair_cop.parameters[0, 0]) if pair_cop.parameters.size > 0 else None
            else:
                chosenCopula = "indep"
        except Exception:
            is_indep = True

        if is_indep:
            chosenCopula = "indep"
            fitted_params = None
            mvsample = np.empty((output_dim, d))
            for i in range(d):
                mvsample[:, i] = np.random.normal(mean_values[i], sd_values[i], size=output_dim)

        _fit_elapsed = _time.time() - _fit_start
        if _fit_elapsed > 5:
            print(f"    WARNING: Day {nn} copula fit took {_fit_elapsed:.1f}s (slow!)", flush=True)

        return {"mvppout": mvsample, "chosenCopula": chosenCopula, "params": fitted_params}

    return mvpp_latent_obs(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
                           function_on_latent_obs, trainingWindow, output_dim, sim_matrix)
