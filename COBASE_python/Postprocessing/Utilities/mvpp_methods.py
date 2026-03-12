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
         boostRVM=None, parallelization=False, addTrainingDays=False,
         ens_window=None, blend_ratio=None):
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
            "EnsWin": lambda: mvpp_ens_window(n, m, d, ensfc_init, ensfc, postproc_out, ens_window, output_dim, EMOS_sample=EMOS_sample),
            "Blend": lambda: mvpp_blend(n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, trainingWindow, output_dim, EMOS_sample=EMOS_sample),
            "BlendClayton": lambda: mvpp_blend_arch("Clayton", n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, trainingWindow, output_dim, EMOS_sample=EMOS_sample),
            "BlendFrank": lambda: mvpp_blend_arch("Frank", n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, trainingWindow, output_dim, EMOS_sample=EMOS_sample),
            "BlendGumbel": lambda: mvpp_blend_arch("Gumbel", n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, trainingWindow, output_dim, EMOS_sample=EMOS_sample),
            "BlendBalanced": lambda: mvpp_blend(n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, ens_window, output_dim, EMOS_sample=EMOS_sample),
            "BlendBalancedClayton": lambda: mvpp_blend_arch("Clayton", n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, ens_window, output_dim, EMOS_sample=EMOS_sample),
            "BlendBalancedFrank": lambda: mvpp_blend_arch("Frank", n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, ens_window, output_dim, EMOS_sample=EMOS_sample),
            "BlendBalancedGumbel": lambda: mvpp_blend_arch("Gumbel", n, m, d, ensfc_init, ensfc, obs_init, obs, postproc_out_init, postproc_out, ens_window, blend_ratio, ens_window, output_dim, EMOS_sample=EMOS_sample),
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
# Plain copula helpers (matching R's copula package)
# -------------------------------------------------------------------

def _itau_gaussian_corr(uniform_data, d):
    """Fit a Gaussian copula via Kendall's tau inversion (method='itau').

    Matches R's fitCopula(normalCopula(dim=d, dispstr="un"), method="itau"):
    compute pairwise Kendall's tau, convert to rho via sin(pi/2 * tau),
    and ensure the resulting matrix is positive-definite.
    """
    corr = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            tau, _ = stats.kendalltau(uniform_data[:, i], uniform_data[:, j])
            if np.isnan(tau):
                tau = 0.0
            rho = np.sin(np.pi / 2 * tau)
            corr[i, j] = rho
            corr[j, i] = rho

    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() <= 0:
        corr = _nearest_pd(corr)

    return corr


def _sample_gaussian_copula(corr, output_dim, mean_values, sd_values, d):
    """Sample from a Gaussian copula with normal margins.

    Matches R's mvdc(normalCopula(...), margins="norm") + rMvdc().
    """
    z_sample = np.random.multivariate_normal(np.zeros(d), corr, size=output_dim)
    u_sample = stats.norm.cdf(z_sample)
    mvsample = np.empty((output_dim, d))
    for i in range(d):
        mvsample[:, i] = stats.norm.ppf(u_sample[:, i],
                                         loc=mean_values[i], scale=sd_values[i])
    return mvsample


def _itau_archimedean_theta(uniform_data, d, method):
    """Estimate the single Archimedean copula parameter via average Kendall's tau.

    Matches R's fitCopula(claytonCopula(dim=d), method="itau"):
    compute average pairwise tau, then invert the tau-theta relationship.
    """
    # Average pairwise Kendall's tau
    tau_sum = 0.0
    count = 0
    for i in range(d):
        for j in range(i + 1, d):
            tau, _ = stats.kendalltau(uniform_data[:, i], uniform_data[:, j])
            if not np.isnan(tau):
                tau_sum += tau
                count += 1
    if count == 0:
        return None
    tau_avg = tau_sum / count

    # Invert tau-theta relationship
    if method == "Clayton":
        # tau = theta / (theta + 2), so theta = 2*tau / (1 - tau)
        if tau_avg <= 0 or tau_avg >= 1:
            return None
        theta = 2 * tau_avg / (1 - tau_avg)
        if theta <= 0:
            return None
    elif method == "Gumbel":
        # tau = 1 - 1/theta, so theta = 1 / (1 - tau)
        if tau_avg >= 1 or tau_avg <= 0:
            return None
        theta = 1.0 / (1 - tau_avg)
        if theta < 1:
            return None
    elif method == "Frank":
        # tau = 1 - 4/theta * (1 - D1(theta)), numerical inversion
        theta = _frank_tau_to_theta(tau_avg)
        if theta is None or theta == 0:
            return None
    else:
        return None

    return theta


def _debye1(theta):
    """First Debye function D_1(theta) = (1/theta) * integral_0^theta t/(e^t - 1) dt."""
    from scipy.integrate import quad
    if abs(theta) < 1e-10:
        return 1.0
    def integrand(t):
        if t == 0:
            return 1.0
        return t / (np.exp(t) - 1)
    result, _ = quad(integrand, 0, abs(theta))
    return result / abs(theta)


def _frank_tau_to_theta(tau):
    """Numerically invert the Frank copula tau-theta relationship.

    tau = 1 - 4/theta * (1 - D1(theta))  where D1 is the first Debye function.
    """
    from scipy.optimize import brentq

    def objective(theta):
        if abs(theta) < 1e-10:
            return -tau  # tau(0) = 0
        return 1 - 4.0 / theta * (1 - _debye1(theta)) - tau

    try:
        # Search in a wide range; Frank theta can be any real number except 0
        if tau > 0:
            return brentq(objective, 1e-6, 100, xtol=1e-8)
        elif tau < 0:
            return brentq(objective, -100, -1e-6, xtol=1e-8)
        else:
            return None
    except (ValueError, RuntimeError):
        return None


def _sample_archimedean_copula(method, theta, d, output_dim):
    """Sample from a d-dimensional Archimedean copula via Marshall-Olkin algorithm.

    Returns uniform samples of shape (output_dim, d).
    """
    if method == "Clayton":
        # V ~ Gamma(1/theta, 1), X_i ~ Exp(1)
        # U_i = (1 + X_i / V)^(-1/theta)
        V = np.random.gamma(1.0 / theta, 1.0, size=output_dim)
        X = np.random.exponential(1.0, size=(output_dim, d))
        U = (1.0 + X / V[:, None]) ** (-1.0 / theta)

    elif method == "Gumbel":
        # V ~ Stable(1/theta, 1, (cos(pi/(2*theta)))^theta, 0)
        # U_i = exp(-(X_i / V)^(1/theta))
        from scipy.stats import levy_stable
        alpha = 1.0 / theta
        beta = 1.0
        gamma_param = (np.cos(np.pi / (2.0 * theta))) ** theta
        V = levy_stable.rvs(alpha, beta, loc=0, scale=gamma_param, size=output_dim)
        V = np.maximum(V, 1e-10)  # ensure positive
        X = np.random.exponential(1.0, size=(output_dim, d))
        U = np.exp(-(X / V[:, None]) ** (1.0 / theta))

    elif method == "Frank":
        # V ~ Logarithmic(1 - exp(-theta)), X_i ~ Exp(1)
        # U_i = -1/theta * log(1 + exp(-X_i/V) * (exp(-theta) - 1))
        p = 1.0 - np.exp(-theta)
        V = _sample_logarithmic(p, output_dim)
        X = np.random.exponential(1.0, size=(output_dim, d))
        U = -1.0 / theta * np.log(1.0 + np.exp(-X / V[:, None]) * (np.exp(-theta) - 1.0))

    else:
        raise ValueError(f"Unknown Archimedean method: {method}")

    return np.clip(U, 1e-10, 1 - 1e-10)


def _sample_logarithmic(p, n):
    """Sample from the Logarithmic distribution with parameter p in (0, 1).

    P(V=k) = -p^k / (k * log(1-p))  for k = 1, 2, 3, ...
    Uses the inverse CDF method.
    """
    samples = np.empty(n)
    log1mp = np.log(1 - p)
    for i in range(n):
        u = np.random.uniform()
        # Kemp's algorithm for logarithmic distribution
        if u <= -p / log1mp:
            samples[i] = 1
        else:
            v = np.random.uniform()
            q = 1 - np.exp(v * log1mp)
            if u <= q * q:
                samples[i] = int(1 + np.log(u) / np.log(q)) if q > 0 else 1
            elif u <= q:
                samples[i] = 2
            else:
                samples[i] = 1
    return samples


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
#
# Matches R: fitCopula(normalCopula(dim=d, dispstr="un"), method="itau")
# -------------------------------------------------------------------

def mvpp_cop_gca(n, m, d, obs_init, obs, postproc_out_init, postproc_out,
                 EMOS_sample, trainingWindow, output_dim, sim_matrix=None):

    def function_on_latent_obs(obs_latent_gaussian, obs_train_CDF, mean_values,
                               sd_values, pp_train, pp_test, nn):
        try:
            corr = _itau_gaussian_corr(obs_train_CDF, d)
            mvsample = _sample_gaussian_copula(corr, output_dim, mean_values, sd_values, d)
        except Exception:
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
#
# Matches R: fitCopula(claytonCopula(dim=d), method="itau")
# Single theta parameter for ALL pairs (not per-pair like vine copulas).
# -------------------------------------------------------------------

def mvpp_arch(method, n, m, d, obs_init, obs, postproc_out_init, postproc_out,
              EMOS_sample, trainingWindow, output_dim, sim_matrix=None):

    def function_on_latent_obs(obs_latent_gaussian, obs_train_CDF, mean_values,
                               sd_values, pp_train, pp_test, nn):
        import time as _time
        _fit_start = _time.time()

        is_indep = False
        chosenCopula = method
        fitted_params = None

        try:
            theta = _itau_archimedean_theta(obs_train_CDF, d, method)

            if theta is None:
                is_indep = True
            else:
                fitted_params = theta
                u_sample = _sample_archimedean_copula(method, theta, d, output_dim)
                mvsample = np.empty((output_dim, d))
                for i in range(d):
                    mvsample[:, i] = stats.norm.ppf(u_sample[:, i],
                                                     loc=mean_values[i], scale=sd_values[i])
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


# ===================================================================
# Phase 1: Ensemble-Window Copula (EnsWin)
#
# Fits a Gaussian copula on the raw ensemble members from the past
# `ens_window` days. Tests different window sizes i to find the
# optimal amount of ensemble history for stable copula estimation.
# ===================================================================

def _ens_to_uniform(ens_pooled, d):
    """Convert pooled ensemble members to pseudo-uniform via empirical CDF."""
    n_pooled = ens_pooled.shape[0]
    ens_uniform = np.empty_like(ens_pooled)
    for dd in range(d):
        ranks = np.argsort(np.argsort(ens_pooled[:, dd])) + 1
        ens_uniform[:, dd] = ranks / (n_pooled + 1)
    return ens_uniform


def mvpp_ens_window(n, m, d, ensfc_init, ensfc, postproc_out,
                    ens_window, output_dim, EMOS_sample=None):
    """Phase 1: Fit a plain Gaussian copula on `ens_window` days of raw ensemble.

    Always uses the COBASE approach: fit copula -> sample -> rank -> reorder EMOS-Q.

    Parameters
    ----------
    ens_window : int
        Number of past days of ensemble to use (i in the formulation).
    EMOS_sample : array (n, output_dim, d)
        EMOS-Q samples to reorder by copula ranks.
    """
    import time as _time

    print(f"  mvpp_ens_window: n={n}, d={d}, m={m}, ens_window={ens_window}", flush=True)
    start = _time.time()

    mvppout = np.full((n, output_dim, d), np.nan)
    ensfc_all = np.concatenate([ensfc_init, ensfc], axis=0)

    for nn in range(n):
        if nn % 50 == 0 or nn == n - 1:
            print(f"    EnsWin day {nn+1}/{n} ({_time.time()-start:.1f}s)", flush=True)

        # Collect past ens_window days of ensemble (including current test day's ensemble)
        t = ensfc_init.shape[0] + nn  # index of current test day in ensfc_all
        win_start = max(0, t - ens_window + 1)
        win_end = t + 1  # inclusive of current day
        ens_train = ensfc_all[win_start:win_end, :, :]  # (actual_window, m, d)
        ens_pooled = ens_train.reshape(-1, d)            # (actual_window * m, d)

        ens_uniform = _ens_to_uniform(ens_pooled, d)
        pp_test = postproc_out[nn, :, :]

        try:
            # Fit copula and sample
            corr = _itau_gaussian_corr(ens_uniform, d)
            mean_values = pp_test[:, 0]
            sd_values = pp_test[:, 1]
            copula_sample = _sample_gaussian_copula(corr, output_dim, mean_values, sd_values, d)

            # COBASE approach: rank copula samples, reorder EMOS-Q
            for dd in range(d):
                ranks = rank_random(copula_sample[:, dd])
                mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]
        except Exception:
            # Fallback: use EMOS-Q directly (no reordering)
            mvppout[nn, :, :] = EMOS_sample[nn, :, :]

    print(f"  mvpp_ens_window completed in {_time.time()-start:.1f}s", flush=True)
    return {"mvppout": mvppout}


# ===================================================================
# Phase 2: Blended Copula (Blend)
#
# Blends the correlation matrices of two Gaussian copulas:
#   Sigma_blend = r * Sigma_hist + (1 - r) * Sigma_ens
#
# Sigma_hist: fitted on 30-day observation window (standard COBASE)
# Sigma_ens:  fitted on ens_window days of raw ensemble
# r: blend ratio (0 = pure ensemble, 1 = pure history)
# ===================================================================

def _fit_gaussian_corr(uniform_data, d):
    """Fit a plain Gaussian copula via Kendall's tau inversion.

    Matches R's fitCopula(normalCopula(dim=d, dispstr="un"), method="itau").
    Returns the d x d correlation matrix, or the identity matrix on failure.
    """
    try:
        return _itau_gaussian_corr(uniform_data, d)
    except Exception:
        return np.eye(d)


def _nearest_pd(A):
    """Find the nearest positive-definite matrix to A (Higham, 1988)."""
    B = (A + A.T) / 2
    _, s, V = np.linalg.svd(B)
    H = V.T @ np.diag(s) @ V
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2

    if _is_pd(A3):
        # Normalize diagonal to 1 (correlation matrix)
        D = np.sqrt(np.diag(A3))
        A3 = A3 / np.outer(D, D)
        return A3

    spacing = np.spacing(np.linalg.norm(A))
    I = np.eye(A.shape[0])
    k = 1
    while not _is_pd(A3):
        mineig = np.min(np.real(np.linalg.eigvalsh(A3)))
        A3 += I * (-mineig * k**2 + spacing)
        k += 1

    D = np.sqrt(np.diag(A3))
    A3 = A3 / np.outer(D, D)
    return A3


def _is_pd(B):
    """Check if matrix is positive definite."""
    try:
        np.linalg.cholesky(B)
        return True
    except np.linalg.LinAlgError:
        return False


def mvpp_blend(n, m, d, ensfc_init, ensfc, obs_init, obs,
               postproc_out_init, postproc_out,
               ens_window, blend_ratio, obs_training_window, output_dim,
               EMOS_sample=None):
    """Phase 2: Blend observation-fitted and ensemble-fitted Gaussian copula
    correlation matrices.

    Always uses the COBASE approach: fit copula -> sample -> rank -> reorder EMOS-Q.

    Parameters
    ----------
    ens_window : int
        Number of past days of ensemble to use for Sigma_ens.
    blend_ratio : float
        r in [0, 1]. Weight for the observation (history) copula.
        r=1.0 is pure observation-based (standard COBASE).
        r=0.0 is pure ensemble-based.
    obs_training_window : int
        Number of past days of observations for Sigma_hist (typically 30).
    EMOS_sample : array (n, output_dim, d)
        EMOS-Q samples to reorder by copula ranks.
    """
    import time as _time

    print(f"  mvpp_blend: n={n}, d={d}, ens_window={ens_window}, "
          f"blend_ratio={blend_ratio}", flush=True)
    start = _time.time()

    mvppout = np.full((n, output_dim, d), np.nan)

    ensfc_all = np.concatenate([ensfc_init, ensfc], axis=0)
    obs_all = np.concatenate([obs_init, obs], axis=0)
    pp_all = np.concatenate([postproc_out_init, postproc_out], axis=0)

    for nn in range(n):
        if nn % 50 == 0 or nn == n - 1:
            print(f"    Blend day {nn+1}/{n} ({_time.time()-start:.1f}s)", flush=True)

        t = ensfc_init.shape[0] + nn  # absolute index

        pp_test = postproc_out[nn, :, :]

        # --- Sigma_hist: from observations ---
        obs_start = t - obs_training_window
        obs_end = t
        obs_train = obs_all[obs_start:obs_end, :]
        pp_train = pp_all[obs_start:obs_end, :, :]
        obs_latent = (obs_train - pp_train[:, :, 0]) / pp_train[:, :, 1]
        obs_uniform = stats.norm.cdf(obs_latent)
        sigma_hist = _fit_gaussian_corr(obs_uniform, d)

        # --- Sigma_ens: from ensemble ---
        ens_start = max(0, t - ens_window + 1)
        ens_end = t + 1
        ens_train = ensfc_all[ens_start:ens_end, :, :]
        ens_pooled = ens_train.reshape(-1, d)
        ens_uniform = _ens_to_uniform(ens_pooled, d)
        sigma_ens = _fit_gaussian_corr(ens_uniform, d)

        # --- Blend ---
        r = blend_ratio
        sigma_blend = r * sigma_hist + (1 - r) * sigma_ens

        # Ensure positive definite after blending
        if not _is_pd(sigma_blend):
            sigma_blend = _nearest_pd(sigma_blend)

        # --- Sample from blended Gaussian copula, then COBASE reorder ---
        try:
            z_sample = np.random.multivariate_normal(np.zeros(d), sigma_blend,
                                                     size=output_dim)
            u_sample = stats.norm.cdf(z_sample)
            copula_sample = np.empty((output_dim, d))
            for i in range(d):
                copula_sample[:, i] = stats.norm.ppf(u_sample[:, i],
                                                      loc=pp_test[i, 0],
                                                      scale=pp_test[i, 1])

            # COBASE approach: rank copula samples, reorder EMOS-Q
            for dd in range(d):
                ranks = rank_random(copula_sample[:, dd])
                mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]
        except Exception:
            # Fallback: use EMOS-Q directly (no reordering)
            mvppout[nn, :, :] = EMOS_sample[nn, :, :]

    print(f"  mvpp_blend completed in {_time.time()-start:.1f}s", flush=True)
    return {"mvppout": mvppout}


# ===================================================================
# Phase 3: Blended Archimedean Copula (BlendClayton, BlendFrank, BlendGumbel)
#
# Blends the Kendall's tau from two sources:
#   tau_blend = r * tau_hist + (1 - r) * tau_ens
#
# tau_hist: average pairwise tau from 30-day observation window
# tau_ens:  average pairwise tau from ens_window days of raw ensemble
# r: blend ratio (0 = pure ensemble, 1 = pure history)
#
# The blended tau is then converted to theta via the family-specific
# tau-theta relationship and sampled using the Marshall-Olkin algorithm.
# ===================================================================

def _avg_kendall_tau(uniform_data, d):
    """Compute the average pairwise Kendall's tau across all dimension pairs."""
    tau_sum = 0.0
    count = 0
    for i in range(d):
        for j in range(i + 1, d):
            tau, _ = stats.kendalltau(uniform_data[:, i], uniform_data[:, j])
            if not np.isnan(tau):
                tau_sum += tau
                count += 1
    if count == 0:
        return 0.0
    return tau_sum / count


def mvpp_blend_arch(arch_method, n, m, d, ensfc_init, ensfc, obs_init, obs,
                    postproc_out_init, postproc_out,
                    ens_window, blend_ratio, obs_training_window, output_dim,
                    EMOS_sample=None):
    """Blended Archimedean copula: blend Kendall's tau from observations and
    ensemble, convert to theta, sample via Marshall-Olkin, then COBASE reorder.

    Parameters
    ----------
    arch_method : str
        One of "Clayton", "Frank", "Gumbel".
    ens_window : int
        Number of past days of ensemble to use for tau_ens.
    blend_ratio : float
        r in [0, 1]. Weight for the observation (history) tau.
        r=1.0 is pure observation-based.
        r=0.0 is pure ensemble-based.
    obs_training_window : int
        Number of past days of observations for tau_hist (typically 30).
    EMOS_sample : array (n, output_dim, d)
        EMOS-Q samples to reorder by copula ranks.
    """
    import time as _time

    print(f"  mvpp_blend_arch ({arch_method}): n={n}, d={d}, ens_window={ens_window}, "
          f"blend_ratio={blend_ratio}", flush=True)
    start = _time.time()

    mvppout = np.full((n, output_dim, d), np.nan)

    ensfc_all = np.concatenate([ensfc_init, ensfc], axis=0)
    obs_all = np.concatenate([obs_init, obs], axis=0)
    pp_all = np.concatenate([postproc_out_init, postproc_out], axis=0)

    for nn in range(n):
        if nn % 50 == 0 or nn == n - 1:
            print(f"    Blend-{arch_method} day {nn+1}/{n} ({_time.time()-start:.1f}s)", flush=True)

        t = ensfc_init.shape[0] + nn  # absolute index

        pp_test = postproc_out[nn, :, :]

        # --- tau_hist: from observations ---
        obs_start = t - obs_training_window
        obs_end = t
        obs_train = obs_all[obs_start:obs_end, :]
        pp_train = pp_all[obs_start:obs_end, :, :]
        obs_latent = (obs_train - pp_train[:, :, 0]) / pp_train[:, :, 1]
        obs_uniform = stats.norm.cdf(obs_latent)
        tau_hist = _avg_kendall_tau(obs_uniform, d)

        # --- tau_ens: from ensemble ---
        ens_start = max(0, t - ens_window + 1)
        ens_end = t + 1
        ens_train = ensfc_all[ens_start:ens_end, :, :]
        ens_pooled = ens_train.reshape(-1, d)
        ens_uniform = _ens_to_uniform(ens_pooled, d)
        tau_ens = _avg_kendall_tau(ens_uniform, d)

        # --- Blend tau ---
        r = blend_ratio
        tau_blend = r * tau_hist + (1 - r) * tau_ens

        # --- Convert blended tau to theta and sample ---
        try:
            theta = _itau_archimedean_theta_from_tau(tau_blend, arch_method)
            if theta is None:
                raise ValueError("Invalid theta")

            u_sample = _sample_archimedean_copula(arch_method, theta, d, output_dim)
            copula_sample = np.empty((output_dim, d))
            for i in range(d):
                copula_sample[:, i] = stats.norm.ppf(u_sample[:, i],
                                                      loc=pp_test[i, 0],
                                                      scale=pp_test[i, 1])

            # COBASE approach: rank copula samples, reorder EMOS-Q
            for dd in range(d):
                ranks = rank_random(copula_sample[:, dd])
                mvppout[nn, :, dd] = EMOS_sample[nn, :, dd][ranks - 1]
        except Exception:
            # Fallback: use EMOS-Q directly (no reordering)
            mvppout[nn, :, :] = EMOS_sample[nn, :, :]

    print(f"  mvpp_blend_arch ({arch_method}) completed in {_time.time()-start:.1f}s", flush=True)
    return {"mvppout": mvppout}


def _itau_archimedean_theta_from_tau(tau, method):
    """Convert a single Kendall's tau value to an Archimedean copula theta.

    Same inversion as _itau_archimedean_theta but takes tau directly
    instead of computing it from data.
    """
    if method == "Clayton":
        if tau <= 0 or tau >= 1:
            return None
        theta = 2 * tau / (1 - tau)
        if theta <= 0:
            return None
    elif method == "Gumbel":
        if tau >= 1 or tau <= 0:
            return None
        theta = 1.0 / (1 - tau)
        if theta < 1:
            return None
    elif method == "Frank":
        theta = _frank_tau_to_theta(tau)
        if theta is None or theta == 0:
            return None
    else:
        return None

    return theta
