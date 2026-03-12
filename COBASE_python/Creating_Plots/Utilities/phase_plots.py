"""
Plots for Phase 1 (Ensemble Window search), Phase 2 (Blend ratio x window grid),
and Phase 3 (Blended Archimedean copulas: Clayton, Frank, Gumbel).

Generates:
  - Phase 1 line plot: ES and VS vs ensemble window size i
  - Phase 2 heatmaps: ES and VS over (ens_window, blend_ratio) grid
  - Phase 2 line plots: ES and VS vs blend ratio r, one line per window size
  - Phase 3 heatmaps: ES and VS over (ens_window, blend_ratio) grid per Archimedean family
  - Phase 3 line plots: ES and VS vs blend ratio r per Archimedean family
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def create_phase_plots(config, score_env):
    """Create all Phase 1 and Phase 2 plots from a loaded score_env dict."""

    figures_dir = os.path.join(config["cobase_dir"], config["results_folder"], "Figures")
    os.makedirs(figures_dir, exist_ok=True)

    crps = score_env["crps_list"]
    es = score_env["es_list"]
    vs = score_env["vs0_list"]

    # --- Detect available Phase 1 and Phase 2 models ---
    import re

    ens_windows_p1 = []
    for key in crps:
        m = re.match(r"^EnsWin-i(\d+)$", key)
        if m:
            ens_windows_p1.append(int(m.group(1)))
    ens_windows_p1 = sorted(set(ens_windows_p1))

    blend_windows = []
    blend_ratios = []
    for key in crps:
        m = re.match(r"^Blend-i(\d+)_r(\d+)$", key)
        if m:
            blend_windows.append(int(m.group(1)))
            blend_ratios.append(int(m.group(2)) / 100.0)
    blend_windows = sorted(set(blend_windows))
    blend_ratios = sorted(set(blend_ratios))

    # Reference values
    ref_models = {
        "ECC-Q": ("#1f77b4", "--", "s"),
        "COBASE-CopGCA-Q": ("#2ca02c", "--", "^"),
        "ens": ("#7f7f7f", ":", "d"),
    }

    # =================================================================
    # Phase 1: Line plots — ES and VS vs window size i
    # =================================================================
    if ens_windows_p1:
        _plot_phase1(ens_windows_p1, crps, es, vs, ref_models, figures_dir)

    # =================================================================
    # Phase 2: Heatmaps and line plots
    # =================================================================
    if blend_windows and blend_ratios:
        _plot_phase2_heatmaps(blend_windows, blend_ratios, es, vs, ref_models, figures_dir)
        _plot_phase2_lines(blend_windows, blend_ratios, es, vs, ref_models, figures_dir)

    # =================================================================
    # Phase 3: Blended Archimedean copulas (Clayton, Frank, Gumbel)
    # =================================================================
    arch_families = ["BlendClayton", "BlendFrank", "BlendGumbel"]
    for family in arch_families:
        arch_windows = []
        arch_ratios = []
        for key in crps:
            m = re.match(rf"^{family}-i(\d+)_r(\d+)$", key)
            if m:
                arch_windows.append(int(m.group(1)))
                arch_ratios.append(int(m.group(2)) / 100.0)
        arch_windows = sorted(set(arch_windows))
        arch_ratios = sorted(set(arch_ratios))

        if arch_windows and arch_ratios:
            _plot_phase3_heatmaps(family, arch_windows, arch_ratios, es, vs, ref_models, figures_dir)
            _plot_phase3_lines(family, arch_windows, arch_ratios, es, vs, ref_models, figures_dir)

    # =================================================================
    # Phase 4: Balanced Blend (i hist x i ens) — all copula families
    # =================================================================
    balanced_families = ["BlendBalanced", "BlendBalancedClayton", "BlendBalancedFrank", "BlendBalancedGumbel"]
    for family in balanced_families:
        bal_windows = []
        bal_ratios = []
        for key in crps:
            m = re.match(rf"^{family}-i(\d+)_r(\d+)$", key)
            if m:
                bal_windows.append(int(m.group(1)))
                bal_ratios.append(int(m.group(2)) / 100.0)
        bal_windows = sorted(set(bal_windows))
        bal_ratios = sorted(set(bal_ratios))

        if bal_windows and bal_ratios:
            _plot_phase3_lines(family, bal_windows, bal_ratios, es, vs, ref_models, figures_dir)


def _plot_phase1(ens_windows, crps, es, vs, ref_models, figures_dir):
    """Phase 1: ES and VS vs ensemble window size."""

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    score_data = [
        ("CRPS", crps, axes[0]),
        ("Energy Score", es, axes[1]),
        ("Variogram Score (p=0.5)", vs, axes[2]),
    ]

    for score_name, score_dict, ax in score_data:
        vals = [np.mean(score_dict[f"EnsWin-i{i}"]) for i in ens_windows]
        ax.plot(ens_windows, vals, "s-", color="#e377c2", linewidth=2,
                markersize=6, label="EnsWin")

        # Reference lines
        for ref_name, (color, ls, marker) in ref_models.items():
            if ref_name in score_dict:
                ref_val = np.mean(score_dict[ref_name])
                display_name = ref_name.replace("CopGCA", "GCA")
                ax.axhline(ref_val, color=color, linestyle=ls, linewidth=1.5,
                           label=display_name, alpha=0.8)

        ax.set_xlabel("Ensemble window size (i)", fontsize=13)
        ax.set_ylabel(score_name, fontsize=13)
        ax.set_title(f"Phase 1: {score_name}", fontsize=14)
        ax.set_xticks(ens_windows)
        ax.legend(fontsize=9, loc="best")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(figures_dir, "phase1_enswin_scores.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved phase1_enswin_scores.pdf", flush=True)


def _plot_phase2_heatmaps(blend_windows, blend_ratios, es, vs, ref_models, figures_dir):
    """Phase 2: Heatmaps of ES and VS over (window, ratio) grid."""

    score_pairs = [
        ("Energy Score", es, "phase2_heatmap_es.pdf"),
        ("Variogram Score (p=0.5)", vs, "phase2_heatmap_vs.pdf"),
    ]

    for score_name, score_dict, fname in score_pairs:
        # Build matrix: rows = windows (top to bottom = small to large)
        # cols = ratios (left to right = 0 to 1)
        mat = np.full((len(blend_windows), len(blend_ratios)), np.nan)
        for ri, r in enumerate(blend_ratios):
            for wi, bw in enumerate(blend_windows):
                key = f"Blend-i{bw}_r{int(r*100)}"
                if key in score_dict:
                    mat[wi, ri] = np.mean(score_dict[key])

        # Reference values for annotation
        ref_vals = {}
        for ref_name in ref_models:
            if ref_name in score_dict:
                ref_vals[ref_name] = np.mean(score_dict[ref_name])

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn_r", origin="upper")

        # Annotate cells
        for wi in range(len(blend_windows)):
            for ri in range(len(blend_ratios)):
                val = mat[wi, ri]
                if not np.isnan(val):
                    ax.text(ri, wi, f"{val:.4f}", ha="center", va="center",
                            fontsize=8, fontweight="bold" if val == np.nanmin(mat) else "normal",
                            color="white" if val > np.nanmedian(mat) else "black")

        ax.set_xticks(range(len(blend_ratios)))
        ax.set_xticklabels([f"r={r:.1f}" for r in blend_ratios], fontsize=11)
        ax.set_yticks(range(len(blend_windows)))
        ax.set_yticklabels([f"i={bw}" for bw in blend_windows], fontsize=11)
        ax.set_xlabel("Blend ratio r  (0=pure ensemble, 1=pure observation)", fontsize=13)
        ax.set_ylabel("Ensemble window size i", fontsize=13)

        # Add reference lines as text
        ref_text = "  |  ".join([f"{n}: {v:.4f}" for n, v in ref_vals.items()])
        ax.set_title(f"Blend: {score_name}\nRef: {ref_text}", fontsize=13)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(score_name, fontsize=12)

        # Highlight minimum cell
        min_idx = np.unravel_index(np.nanargmin(mat), mat.shape)
        ax.add_patch(plt.Rectangle((min_idx[1] - 0.5, min_idx[0] - 0.5), 1, 1,
                                   fill=False, edgecolor="blue", linewidth=3))

        fig.tight_layout()
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}", flush=True)


def _plot_phase2_lines(blend_windows, blend_ratios, es, vs, ref_models, figures_dir):
    """Phase 2: Line plots — score vs blend ratio, one line per window size."""

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(blend_windows)))

    score_pairs = [
        ("Energy Score", es),
        ("Variogram Score (p=0.5)", vs),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, (score_name, score_dict) in zip(axes, score_pairs):
        for wi, bw in enumerate(blend_windows):
            vals = []
            for r in blend_ratios:
                key = f"Blend-i{bw}_r{int(r*100)}"
                if key in score_dict:
                    vals.append(np.mean(score_dict[key]))
                else:
                    vals.append(np.nan)
            ax.plot(blend_ratios, vals, "o-", color=colors[wi], linewidth=2,
                    markersize=5, label=f"i={bw}")

        # Reference lines
        for ref_name, (color, ls, marker) in ref_models.items():
            if ref_name in score_dict:
                ref_val = np.mean(score_dict[ref_name])
                display_name = ref_name.replace("CopGCA", "GCA")
                ax.axhline(ref_val, color=color, linestyle=ls, linewidth=1.5,
                           label=display_name, alpha=0.8)

        ax.set_xlabel("Blend ratio r  (0=pure ens, 1=pure obs)", fontsize=13)
        ax.set_ylabel(score_name, fontsize=13)
        ax.set_title(f"Blend: {score_name}", fontsize=14)
        ax.set_xticks(blend_ratios)
        ax.legend(fontsize=9, loc="best", ncol=2)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(figures_dir, "phase2_blend_lines.pdf")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved phase2_blend_lines.pdf", flush=True)


def _plot_phase3_heatmaps(family, blend_windows, blend_ratios, es, vs, ref_models, figures_dir):
    """Phase 3: Heatmaps of ES and VS over (window, ratio) grid for an Archimedean family."""

    pretty_name = family.replace("Blend", "Blend-")

    score_pairs = [
        ("Energy Score", es, f"phase3_heatmap_es_{family.lower()}.pdf"),
        ("Variogram Score (p=0.5)", vs, f"phase3_heatmap_vs_{family.lower()}.pdf"),
    ]

    for score_name, score_dict, fname in score_pairs:
        mat = np.full((len(blend_windows), len(blend_ratios)), np.nan)
        for ri, r in enumerate(blend_ratios):
            for wi, bw in enumerate(blend_windows):
                key = f"{family}-i{bw}_r{int(r*100)}"
                if key in score_dict:
                    mat[wi, ri] = np.mean(score_dict[key])

        ref_vals = {}
        for ref_name in ref_models:
            if ref_name in score_dict:
                ref_vals[ref_name] = np.mean(score_dict[ref_name])

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn_r", origin="upper")

        for wi in range(len(blend_windows)):
            for ri in range(len(blend_ratios)):
                val = mat[wi, ri]
                if not np.isnan(val):
                    ax.text(ri, wi, f"{val:.4f}", ha="center", va="center",
                            fontsize=8, fontweight="bold" if val == np.nanmin(mat) else "normal",
                            color="white" if val > np.nanmedian(mat) else "black")

        ax.set_xticks(range(len(blend_ratios)))
        ax.set_xticklabels([f"r={r:.1f}" for r in blend_ratios], fontsize=11)
        ax.set_yticks(range(len(blend_windows)))
        ax.set_yticklabels([f"i={bw}" for bw in blend_windows], fontsize=11)
        ax.set_xlabel("Blend ratio r  (0=pure ensemble, 1=pure observation)", fontsize=13)
        ax.set_ylabel("Ensemble window size i", fontsize=13)

        ref_text = "  |  ".join([f"{n}: {v:.4f}" for n, v in ref_vals.items()])
        ax.set_title(f"{pretty_name}: {score_name}\nRef: {ref_text}", fontsize=13)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(score_name, fontsize=12)

        min_idx = np.unravel_index(np.nanargmin(mat), mat.shape)
        ax.add_patch(plt.Rectangle((min_idx[1] - 0.5, min_idx[0] - 0.5), 1, 1,
                                   fill=False, edgecolor="blue", linewidth=3))

        fig.tight_layout()
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        fig.savefig(path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}", flush=True)


def _plot_phase3_lines(family, blend_windows, blend_ratios, es, vs, ref_models, figures_dir):
    """Phase 3: Line plots — score vs blend ratio for an Archimedean family."""

    pretty_name = family.replace("Blend", "Blend-")
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(blend_windows)))

    score_pairs = [
        ("Energy Score", es),
        ("Variogram Score (p=0.5)", vs),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, (score_name, score_dict) in zip(axes, score_pairs):
        for wi, bw in enumerate(blend_windows):
            vals = []
            for r in blend_ratios:
                key = f"{family}-i{bw}_r{int(r*100)}"
                if key in score_dict:
                    vals.append(np.mean(score_dict[key]))
                else:
                    vals.append(np.nan)
            ax.plot(blend_ratios, vals, "o-", color=colors[wi], linewidth=2,
                    markersize=5, label=f"i={bw}")

        for ref_name, (color, ls, marker) in ref_models.items():
            if ref_name in score_dict:
                ref_val = np.mean(score_dict[ref_name])
                display_name = ref_name.replace("CopGCA", "GCA")
                ax.axhline(ref_val, color=color, linestyle=ls, linewidth=1.5,
                           label=display_name, alpha=0.8)

        ax.set_xlabel("Blend ratio r  (0=pure ens, 1=pure obs)", fontsize=13)
        ax.set_ylabel(score_name, fontsize=13)
        ax.set_title(f"{pretty_name}: {score_name}", fontsize=14)
        ax.set_xticks(blend_ratios)
        ax.legend(fontsize=9, loc="best", ncol=2)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = f"phase3_blend_lines_{family.lower()}.pdf"
    path = os.path.join(figures_dir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}", flush=True)
