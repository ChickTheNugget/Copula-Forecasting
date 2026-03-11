"""
DM test plots comparing the best Blend configurations against
ECC-Q and COBASE-CopGCA-Q benchmarks.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

from Postprocessing.Utilities.DM_util import dm_test


ALPHA = 0.25


def _compute_dm_bootstrap(score_env, model, benchmark, score_key, n_boot=100):
    """Compute bootstrapped DM statistics for a single (model, benchmark, score) triple."""
    nout = score_env["nout"]

    if score_key == "crps_list":
        e1_full = score_env["crps_list"][model]
        e2_full = score_env["crps_list"][benchmark]
        if e1_full.ndim > 1:
            e1_full = np.mean(e1_full, axis=1)
        if e2_full.ndim > 1:
            e2_full = np.mean(e2_full, axis=1)
    else:
        e1_full = score_env[score_key][model]
        e2_full = score_env[score_key][benchmark]

    dm_values = []
    for b in range(n_boot):
        np.random.seed(b + 1)
        idx = np.random.choice(nout, size=nout, replace=True)
        e1 = e1_full[idx]
        e2 = e2_full[idx]
        if np.sum(np.abs(e1 - e2)) != 0:
            dm_values.append(dm_test(e1, e2, h=1, power=1, varestimator="bartlett"))
        else:
            dm_values.append(0.0)

    return np.array(dm_values)


def create_dm_blend_plots(config, score_env):
    """Create DM boxplots: best blend methods vs ECC-Q and COBASE-CopGCA-Q."""

    figures_dir = os.path.join(config["cobase_dir"], config["results_folder"], "Figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Our best blend configurations
    blend_models = [
        "Blend-i5_r80",
        "Blend-i1_r60",
        "Blend-i10_r80",
        "Blend-i3_r40",
        "EnsWin-i1",
        "EnsWin-i3",
    ]
    # Only keep models that exist in the score env
    blend_models = [m for m in blend_models if m in score_env.get("es_list", {})]

    # Benchmarks to test against
    benchmarks = ["ECC-Q", "COBASE-CopGCA-Q"]

    # Scores to test
    score_keys = [
        ("es_list", "Energy Score"),
        ("vs0_list", "Variogram Score (p=0.5)"),
    ]

    n_boot = 100

    for benchmark in benchmarks:
        print(f"  Computing DM vs {benchmark}...", flush=True)

        fig, axes = plt.subplots(1, len(score_keys), figsize=(7 * len(score_keys), 7))
        if len(score_keys) == 1:
            axes = [axes]

        for ax, (score_key, score_name) in zip(axes, score_keys):
            data_groups = []
            labels = []

            for model in blend_models:
                dm_vals = _compute_dm_bootstrap(score_env, model, benchmark, score_key, n_boot)
                # Negate so that negative = model is better (convention: positive = model beats benchmark)
                data_groups.append(-dm_vals)
                labels.append(model.replace("Blend-", "B-").replace("EnsWin-", "EW-"))

            # Plot
            qnorm_lo = sp_stats.norm.ppf(ALPHA)
            qnorm_hi = sp_stats.norm.ppf(1 - ALPHA)

            ax.axhspan(qnorm_lo, qnorm_hi, color="#BFBFBF", alpha=ALPHA, zorder=0,
                        label="Non-significant region")
            ax.axhline(0, linestyle="--", color="#404040", linewidth=0.8, zorder=1)
            ax.axhline(1.96, linestyle=":", color="#cc0000", linewidth=0.8, alpha=0.5)
            ax.axhline(-1.96, linestyle=":", color="#cc0000", linewidth=0.8, alpha=0.5)

            positions = list(range(1, len(data_groups) + 1))
            bp = ax.boxplot(data_groups, positions=positions, widths=0.65,
                            showfliers=False, patch_artist=True, zorder=2)

            for patch in bp["boxes"]:
                patch.set_facecolor("#A0A0A0")
                patch.set_alpha(0.5)

            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=10)
            ax.set_ylabel("DM test statistic", fontsize=13)
            ax.set_title(f"{score_name}", fontsize=14)
            ax.grid(True, alpha=0.2, axis="y")


        fig.suptitle(f"DM Test vs {benchmark.replace('CopGCA', 'GCA')}\n(positive = blend beats benchmark)",
                     fontsize=15, y=1.02)
        fig.tight_layout()

        fname = f"dm_blend_vs_{benchmark.replace('-', '_').lower()}.pdf"
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}", flush=True)

    # === Combined comparison: best blend vs ALL original COBASE + ECC-Q ===
    best_model = "Blend-i5_r80"
    if best_model not in score_env.get("es_list", {}):
        return

    print(f"  Computing combined DM plot for {best_model} vs all COBASE...", flush=True)

    cobase_benchmarks = [
        "COBASE-CopGCA-Q",
        "COBASE-Clayton-Q",
        "COBASE-Frank-Q",
        "COBASE-Gumbel-Q",
        "ECC-Q",
    ]
    # Only keep those that exist
    cobase_benchmarks = [b for b in cobase_benchmarks if b in score_env.get("es_list", {})]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, (score_key, score_name) in zip(axes, score_keys):
        data_groups = []
        labels = []

        for benchmark in cobase_benchmarks:
            dm_vals = _compute_dm_bootstrap(score_env, best_model, benchmark, score_key, n_boot)
            data_groups.append(-dm_vals)  # positive = blend is better
            labels.append(f"vs {benchmark.replace('CopGCA', 'GCA')}")

        qnorm_lo = sp_stats.norm.ppf(ALPHA)
        qnorm_hi = sp_stats.norm.ppf(1 - ALPHA)
        ax.axhspan(qnorm_lo, qnorm_hi, color="#BFBFBF", alpha=ALPHA, zorder=0)
        ax.axhline(0, linestyle="--", color="#404040", linewidth=0.8, zorder=1)
        ax.axhline(1.96, linestyle=":", color="#cc0000", linewidth=0.8, alpha=0.5)
        ax.axhline(-1.96, linestyle=":", color="#cc0000", linewidth=0.8, alpha=0.5)

        positions = list(range(1, len(data_groups) + 1))
        bp = ax.boxplot(data_groups, positions=positions, widths=0.6,
                        showfliers=False, patch_artist=True, zorder=2)

        for patch in bp["boxes"]:
            patch.set_facecolor("#A0A0A0")
            patch.set_alpha(0.5)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=11)
        ax.set_ylabel("DM test statistic", fontsize=13)
        ax.set_title(score_name, fontsize=14)
        ax.grid(True, alpha=0.2, axis="y")

    fig.suptitle(f"DM Test: {best_model} vs all original COBASE methods & ECC-Q\n"
                 f"(positive = blend beats benchmark, red dashed = 95% significance)",
                 fontsize=14, y=1.03)
    fig.tight_layout()
    path = os.path.join(figures_dir, "dm_blend_vs_all_cobase.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved dm_blend_vs_all_cobase.pdf", flush=True)
