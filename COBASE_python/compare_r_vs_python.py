"""
Compare COBASE results: R (COBASE_github) vs Python (COBASE_python).

The R results are exported to CSV via export_r_scores.R.
The Python results live in a pickle file.

Only methods present in BOTH implementations are compared.
"""

import os
import pickle

import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
R_DIR = os.path.join(BASE, "r_exported")
PY_SCORE = os.path.join(BASE, "Results", "Scores", "score_env_Mock_data_mout_10.pkl")

# ── Load Python scores ──────────────────────────────────────────────────────
with open(PY_SCORE, "rb") as f:
    py_env = pickle.load(f)

# ── Score types to compare ──────────────────────────────────────────────────
SCORE_FILES = {
    "es_list":         "es_list.csv",
    "vs0_list":        "vs0_list.csv",
    "vs0w_list":       "vs0w_list.csv",
    "vs1_list":        "vs1_list.csv",
    "vs1w_list":       "vs1w_list.csv",
    "crps_list_mean":  "crps_list_mean.csv",   # mean CRPS across dimensions
}


def compare_score(score_key, csv_name):
    """Compare one score type between R and Python."""
    csv_path = os.path.join(R_DIR, csv_name)
    if not os.path.exists(csv_path):
        return None

    r_df = pd.read_csv(csv_path)
    r_methods = list(r_df.columns)

    # Determine the matching Python dict key
    if score_key == "crps_list_mean":
        py_dict = py_env.get("crps_list", {})
        use_crps_mean = True
    else:
        py_dict = py_env.get(score_key, {})
        use_crps_mean = False

    # Find common methods
    common = [m for m in r_methods if m in py_dict]
    if not common:
        return None

    rows = []
    for method in common:
        r_vals = r_df[method].values

        py_vals = py_dict[method]
        if use_crps_mean:
            # Python crps_list stores (nout, d) arrays; average over dims
            if py_vals.ndim > 1:
                py_vals = np.mean(py_vals, axis=1)

        n = min(len(r_vals), len(py_vals))
        r_v = r_vals[:n]
        py_v = py_vals[:n]

        # Metrics
        r_mean = np.mean(r_v)
        py_mean = np.mean(py_v)
        abs_diff = np.abs(r_v - py_v)
        mean_abs_err = np.mean(abs_diff)
        max_abs_err = np.max(abs_diff)

        # Percentage error relative to R mean
        if r_mean != 0:
            pct_mean_err = 100 * abs(r_mean - py_mean) / abs(r_mean)
            pct_mae = 100 * mean_abs_err / abs(r_mean)
        else:
            pct_mean_err = 0.0
            pct_mae = 0.0

        # Correlation
        if np.std(r_v) > 0 and np.std(py_v) > 0:
            corr = np.corrcoef(r_v, py_v)[0, 1]
        else:
            corr = np.nan

        rows.append({
            "method":       method,
            "R_mean":       r_mean,
            "Py_mean":      py_mean,
            "mean_abs_err": mean_abs_err,
            "max_abs_err":  max_abs_err,
            "pct_mean_err": pct_mean_err,
            "pct_mae":      pct_mae,
            "correlation":  corr,
            "n":            n,
        })

    return pd.DataFrame(rows)


def main():
    print("=" * 80)
    print("COBASE Results Comparison: R (github) vs Python")
    print("=" * 80)

    # Compare observations first
    obs_csv = os.path.join(R_DIR, "obs.csv")
    if os.path.exists(obs_csv):
        r_obs = pd.read_csv(obs_csv).values
        py_obs = py_env["obs"]
        n = min(len(r_obs), len(py_obs))
        obs_err = np.max(np.abs(r_obs[:n] - py_obs[:n]))
        print(f"\nObservation data max abs error: {obs_err:.2e}")
        if obs_err < 1e-10:
            print("  -> Observations match perfectly.")
        else:
            print(f"  -> WARNING: observations differ!")

    all_summaries = []

    for score_key, csv_name in SCORE_FILES.items():
        df = compare_score(score_key, csv_name)
        if df is None:
            print(f"\n--- {score_key}: SKIPPED (no data or no common methods) ---")
            continue

        print(f"\n{'-' * 80}")
        print(f"  {score_key}  ({len(df)} common methods)")
        print(f"{'-' * 80}")
        print(f"  {'Method':<22} {'R mean':>10} {'Py mean':>10} "
              f"{'%D mean':>8} {'MAE':>10} {'%MAE':>8} {'MaxErr':>10} {'Corr':>7}")
        print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*10} {'-'*7}")

        for _, row in df.iterrows():
            print(f"  {row['method']:<22} {row['R_mean']:>10.4f} {row['Py_mean']:>10.4f} "
                  f"{row['pct_mean_err']:>7.3f}% {row['mean_abs_err']:>10.6f} "
                  f"{row['pct_mae']:>7.3f}% {row['max_abs_err']:>10.6f} "
                  f"{row['correlation']:>7.5f}")

        # Aggregate summary for this score
        avg_pct = df["pct_mean_err"].mean()
        max_pct = df["pct_mean_err"].max()
        avg_mae_pct = df["pct_mae"].mean()
        avg_corr = df["correlation"].mean()
        all_summaries.append({
            "score": score_key,
            "n_methods": len(df),
            "avg_pct_mean_err": avg_pct,
            "max_pct_mean_err": max_pct,
            "avg_pct_mae": avg_mae_pct,
            "avg_corr": avg_corr,
        })

    # ── Overall summary ─────────────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print(f"{'=' * 80}")
    print(f"  {'Score':<20} {'#Methods':>8} {'Avg %D mean':>12} {'Max %D mean':>12} "
          f"{'Avg %MAE':>10} {'Avg Corr':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*12} {'-'*12} {'-'*10} {'-'*10}")
    for s in all_summaries:
        print(f"  {s['score']:<20} {s['n_methods']:>8} {s['avg_pct_mean_err']:>11.4f}% "
              f"{s['max_pct_mean_err']:>11.4f}% {s['avg_pct_mae']:>9.4f}% "
              f"{s['avg_corr']:>10.6f}")

    overall_pct = np.mean([s["avg_pct_mean_err"] for s in all_summaries])
    overall_corr = np.mean([s["avg_corr"] for s in all_summaries])
    print(f"\n  Overall avg % error in means: {overall_pct:.4f}%")
    print(f"  Overall avg correlation:      {overall_corr:.6f}")

    if overall_pct < 0.1:
        print("\n  VERDICT: Excellent agreement — differences are negligible (<0.1%).")
    elif overall_pct < 1.0:
        print("\n  VERDICT: Good agreement — small numerical differences (<1%).")
    elif overall_pct < 5.0:
        print("\n  VERDICT: Moderate agreement — some methods differ notably (<5%).")
    else:
        print("\n  VERDICT: Significant differences — investigate further.")


if __name__ == "__main__":
    main()
