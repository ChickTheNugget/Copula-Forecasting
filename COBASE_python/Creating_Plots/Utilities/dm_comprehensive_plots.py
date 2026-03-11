"""
Comprehensive DM comparison plots:
  1. Best Blend vs every individual COBASE method (ES + VS)
  2. Best Blend vs every non-COBASE method (ECC, SimSchaake, SSh, etc.)
  3. Best EnsWin vs every COBASE method
  4. Best Blend vs best EnsWin (head-to-head)
  5. Summary table: all methods ranked by ES and VS
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

from Postprocessing.Utilities.DM_util import dm_test


ALPHA = 0.25
N_BOOT = 100


def _dm_bootstrap(score_env, model, benchmark, score_key, n_boot=N_BOOT):
    """Bootstrapped DM statistics for (model, benchmark) pair."""
    nout = score_env["nout"]
    e1 = score_env[score_key][model]
    e2 = score_env[score_key][benchmark]
    if score_key == "crps_list":
        if e1.ndim > 1:
            e1 = np.mean(e1, axis=1)
        if e2.ndim > 1:
            e2 = np.mean(e2, axis=1)

    dm_vals = []
    for b in range(n_boot):
        np.random.seed(b + 1)
        idx = np.random.choice(nout, size=nout, replace=True)
        d1, d2 = e1[idx], e2[idx]
        if np.sum(np.abs(d1 - d2)) != 0:
            dm_vals.append(dm_test(d1, d2, h=1, power=1, varestimator="bartlett"))
        else:
            dm_vals.append(0.0)
    return np.array(dm_vals)


def _dm_boxplot(ax, data_groups, labels, title, ylabel="DM test statistic"):
    """Draw a DM boxplot panel."""
    qnorm_lo = sp_stats.norm.ppf(ALPHA)
    qnorm_hi = sp_stats.norm.ppf(1 - ALPHA)

    ax.axhspan(qnorm_lo, qnorm_hi, color="#BFBFBF", alpha=ALPHA, zorder=0,
               label="Non-significant")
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
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, alpha=0.2, axis="y")


def _make_dm_figure(score_env, model, benchmarks, score_keys, suptitle, fname, figures_dir):
    """Create a multi-panel DM figure: model vs each benchmark."""
    # Filter to existing benchmarks
    existing = [b for b in benchmarks if b in score_env.get("es_list", {})]
    if not existing or model not in score_env.get("es_list", {}):
        print(f"  skipping {fname} (missing methods)", flush=True)
        return

    fig, axes = plt.subplots(1, len(score_keys), figsize=(7 * len(score_keys), 7))
    if len(score_keys) == 1:
        axes = [axes]

    for ax, (sk, sname) in zip(axes, score_keys):
        data_groups = []
        labels = []
        for bm in existing:
            dm = _dm_bootstrap(score_env, model, bm, sk)
            data_groups.append(-dm)  # positive = model beats benchmark
            labels.append(f"vs {bm}")
        _dm_boxplot(ax, data_groups, labels, sname)

    fig.suptitle(suptitle, fontsize=14, y=1.02)
    fig.tight_layout()
    path = os.path.join(figures_dir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}", flush=True)


def create_comprehensive_dm_plots(config, score_env):
    """Generate all comprehensive DM comparison plots."""

    figures_dir = os.path.join(config["cobase_dir"], config["results_folder"], "Figures")
    os.makedirs(figures_dir, exist_ok=True)

    score_keys = [
        ("es_list", "Energy Score"),
        ("vs0_list", "Variogram Score (p=0.5)"),
    ]

    best_blend = "Blend-i5_r80"
    best_enswin = "EnsWin-i7"   # best ES among EnsWin

    # Find actual best EnsWin by ES
    ew_es = {k: np.mean(v) for k, v in score_env["es_list"].items() if k.startswith("EnsWin-")}
    if ew_es:
        best_enswin = min(ew_es, key=ew_es.get)
        print(f"  Best EnsWin by ES: {best_enswin} ({ew_es[best_enswin]:.4f})", flush=True)

    # Find actual best Blend by ES
    bl_es = {k: np.mean(v) for k, v in score_env["es_list"].items() if k.startswith("Blend-")}
    if bl_es:
        best_blend = min(bl_es, key=bl_es.get)
        print(f"  Best Blend by ES: {best_blend} ({bl_es[best_blend]:.4f})", flush=True)

    # ---------------------------------------------------------------
    # 1. Best Blend vs all COBASE methods
    # ---------------------------------------------------------------
    cobase_methods = ["COBASE-CopGCA-Q", "COBASE-Clayton-Q", "COBASE-Frank-Q", "COBASE-Gumbel-Q"]
    _make_dm_figure(
        score_env, best_blend, cobase_methods, score_keys,
        f"DM Test: {best_blend} vs all COBASE methods\n(positive = Blend beats benchmark)",
        "dm_blend_vs_all_cobase_methods.pdf", figures_dir,
    )

    # ---------------------------------------------------------------
    # 2. Best Blend vs all non-COBASE methods
    # ---------------------------------------------------------------
    noncobase = ["ECC-Q", "ECC-R", "SimSchaake-Q", "SimSchaake-R", "SSh-I14-Q",
                 "CopGCA", "Clayton", "Frank", "Gumbel", "EMOS-Q", "EMOS-R", "ens"]
    _make_dm_figure(
        score_env, best_blend, noncobase, score_keys,
        f"DM Test: {best_blend} vs all standard methods\n(positive = Blend beats benchmark)",
        "dm_blend_vs_all_standard.pdf", figures_dir,
    )

    # ---------------------------------------------------------------
    # 3. Best EnsWin vs all COBASE methods + ECC-Q
    # ---------------------------------------------------------------
    ew_benchmarks = cobase_methods + ["ECC-Q", "SimSchaake-Q", "ens"]
    _make_dm_figure(
        score_env, best_enswin, ew_benchmarks, score_keys,
        f"DM Test: {best_enswin} vs COBASE & key benchmarks\n(positive = EnsWin beats benchmark)",
        "dm_enswin_vs_cobase.pdf", figures_dir,
    )

    # ---------------------------------------------------------------
    # 4. Head-to-head: Best Blend vs Best EnsWin vs COBASE-GCA vs ECC
    # ---------------------------------------------------------------
    head2head_models = [best_blend, best_enswin, "COBASE-CopGCA-Q", "ECC-Q"]
    head2head_models = [m for m in head2head_models if m in score_env.get("es_list", {})]

    if len(head2head_models) >= 2:
        n_models = len(head2head_models)
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        for ax, (sk, sname) in zip(axes, score_keys):
            data_groups = []
            labels = []
            for i in range(n_models):
                for j in range(i + 1, n_models):
                    m1, m2 = head2head_models[i], head2head_models[j]
                    dm = _dm_bootstrap(score_env, m1, m2, sk)
                    data_groups.append(-dm)  # positive = m1 beats m2
                    l1 = m1.replace("COBASE-CopGCA-Q", "GCA-Q").replace("Blend-", "B-").replace("EnsWin-", "EW-")
                    l2 = m2.replace("COBASE-CopGCA-Q", "GCA-Q").replace("Blend-", "B-").replace("EnsWin-", "EW-")
                    labels.append(f"{l1}\nvs {l2}")
            _dm_boxplot(ax, data_groups, labels, sname)

        fig.suptitle("Head-to-head DM comparisons\n(positive = first model beats second)",
                     fontsize=14, y=1.02)
        fig.tight_layout()
        path = os.path.join(figures_dir, "dm_head_to_head.pdf")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved dm_head_to_head.pdf", flush=True)

    # ---------------------------------------------------------------
    # 5. Summary bar chart: all methods ranked by mean ES and VS
    # ---------------------------------------------------------------
    # Select key methods to compare
    key_methods = [
        "ens", "ECC-Q", "SimSchaake-Q", "SSh-I14-Q",
        "CopGCA", "COBASE-CopGCA-Q",
        "Clayton", "COBASE-Clayton-Q",
        "Frank", "COBASE-Frank-Q",
        "Gumbel", "COBASE-Gumbel-Q",
        best_enswin, best_blend,
    ]
    key_methods = [m for m in key_methods if m in score_env.get("es_list", {})]

    if key_methods:
        es_means = [np.mean(score_env["es_list"][m]) for m in key_methods]
        vs_means = [np.mean(score_env["vs0_list"][m]) for m in key_methods]

        # Sort by ES
        sort_idx = np.argsort(es_means)
        key_methods_sorted = [key_methods[i] for i in sort_idx]
        es_sorted = [es_means[i] for i in sort_idx]
        vs_sorted = [vs_means[i] for i in sort_idx]

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        # ES bar chart
        y_pos = range(len(key_methods_sorted))
        axes[0].barh(y_pos, es_sorted, color="#A0A0A0", alpha=0.7, edgecolor="black", linewidth=0.5)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(key_methods_sorted, fontsize=10)
        axes[0].set_xlabel("Mean Energy Score (lower = better)", fontsize=12)
        axes[0].set_title("Energy Score Ranking", fontsize=14)
        axes[0].invert_yaxis()
        # Add value labels
        for i, v in enumerate(es_sorted):
            axes[0].text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9)

        # VS bar chart (sort by VS)
        sort_idx_vs = np.argsort(vs_sorted)
        key_methods_vs = [key_methods_sorted[i] for i in sort_idx_vs]
        vs_resorted = [vs_sorted[i] for i in sort_idx_vs]

        axes[1].barh(range(len(key_methods_vs)), vs_resorted, color="#A0A0A0", alpha=0.7,
                     edgecolor="black", linewidth=0.5)
        axes[1].set_yticks(range(len(key_methods_vs)))
        axes[1].set_yticklabels(key_methods_vs, fontsize=10)
        axes[1].set_xlabel("Mean Variogram Score (lower = better)", fontsize=12)
        axes[1].set_title("Variogram Score Ranking", fontsize=14)
        axes[1].invert_yaxis()
        for i, v in enumerate(vs_resorted):
            axes[1].text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9)

        fig.suptitle("Method Ranking by Multivariate Scores", fontsize=15, y=1.01)
        fig.tight_layout()
        path = os.path.join(figures_dir, "method_ranking_bars.pdf")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved method_ranking_bars.pdf", flush=True)

    # ---------------------------------------------------------------
    # 6. Pure copula (r=1.0) vs best blend vs COBASE for each copula
    # ---------------------------------------------------------------
    pure_blend = "Blend-i5_r100"  # r=1.0 = pure observation = same as COBASE-GCA
    if pure_blend in score_env.get("es_list", {}) and best_blend in score_env.get("es_list", {}):
        compare_models = [best_blend, pure_blend]
        compare_models = [m for m in compare_models if m in score_env["es_list"]]
        benchmarks_pure = cobase_methods + ["ECC-Q"]

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        for ax, (sk, sname) in zip(axes, score_keys):
            data_groups = []
            labels = []
            for model in compare_models:
                for bm in benchmarks_pure:
                    if bm in score_env[sk]:
                        dm = _dm_bootstrap(score_env, model, bm, sk)
                        data_groups.append(-dm)
                        ml = model.replace("Blend-", "B-")
                        bl = bm.replace("COBASE-", "C-").replace("CopGCA", "GCA")
                        labels.append(f"{ml}\nvs {bl}")
            _dm_boxplot(ax, data_groups, labels, sname)

        fig.suptitle(f"DM Test: Blended (r=0.8) vs Pure (r=1.0) against COBASE benchmarks\n"
                     f"(positive = model beats benchmark)",
                     fontsize=13, y=1.03)
        fig.tight_layout()
        path = os.path.join(figures_dir, "dm_blend_vs_pure.pdf")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved dm_blend_vs_pure.pdf", flush=True)
