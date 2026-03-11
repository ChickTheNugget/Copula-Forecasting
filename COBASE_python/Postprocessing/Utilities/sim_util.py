import os
import pickle
from datetime import datetime
from itertools import combinations

import numpy as np

from Postprocessing.Utilities.load_data_util import load_transformed_data


def Sim(t, td, ensfc_statistics):
    """Similarity criterion (Schefzik 2016, Formula 4).

    Parameters
    ----------
    t, td : int
        0-based row indices into ensfc_statistics.
    ensfc_statistics : ndarray of shape (n, d, 2)
        [:, :, 0] = mean, [:, :, 1] = sd.

    Returns
    -------
    float : similarity in (0, 1].
    """
    d = ensfc_statistics.shape[1]
    Mean = 0.0
    Sd = 0.0

    for dd in range(d):
        xbar_t = ensfc_statistics[t, dd, 0]
        s_t = ensfc_statistics[t, dd, 1]
        xbar_td = ensfc_statistics[td, dd, 0]
        s_td = ensfc_statistics[td, dd, 1]

        Mean += (xbar_t - xbar_td) ** 2
        Sd += (s_t - s_td) ** 2

    z = np.sqrt((1.0 / d) * Mean + (1.0 / d) * Sd)
    return np.exp(-z)


def compute_sim_matrix(config, data, file_name):
    """Compute pairwise similarity matrix and save."""
    transformed_data = load_transformed_data(config, file_name)
    ensfc = transformed_data["ensfc"]
    ensfc_init = transformed_data["ensfc_init"]
    ensfc_all = np.concatenate([ensfc_init, ensfc], axis=0)

    n = ensfc_all.shape[0]
    d = ensfc_all.shape[2]

    # Compute ensemble statistics
    ensfc_statistics = np.zeros((n, d, 2))
    for nn in range(n):
        for dd in range(d):
            ensfc_statistics[nn, dd, 0] = np.mean(ensfc_all[nn, :, dd])
            ensfc_statistics[nn, dd, 1] = np.std(ensfc_all[nn, :, dd], ddof=1)

    # Generate index pairs (upper triangle) and compute
    sim_matrix = np.zeros((n, n))

    import time as _time
    n_pairs = n * (n - 1) // 2
    print(f"  Sim matrix: computing {n_pairs} pairwise similarities (n={n})...", flush=True)
    sim_start = _time.time()

    for idx, (i, j) in enumerate(combinations(range(n), 2)):
        val = Sim(i, j, ensfc_statistics)
        sim_matrix[i, j] = val
        sim_matrix[j, i] = val
        if idx % 10000 == 0 and idx > 0:
            print(f"    Sim pair {idx}/{n_pairs} ({_time.time()-sim_start:.1f}s)", flush=True)

    print(f"  Sim matrix computed in {_time.time()-sim_start:.1f}s", flush=True)

    np.fill_diagonal(sim_matrix, 1.0)

    # Save
    savename = os.path.join(config["cobase_dir"], "Results", "SimilarityMatrix", f"simMatrix_{file_name}.pkl")
    os.makedirs(os.path.dirname(savename), exist_ok=True)

    ts = datetime.now().strftime("%H:%M:%S")
    print(f"{ts} | In Postprocessing/sim_util.py: saving sim_matrix to {savename}")

    with open(savename, "wb") as f:
        pickle.dump(sim_matrix, f)
