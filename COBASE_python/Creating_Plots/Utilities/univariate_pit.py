import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from Postprocessing.Utilities.load_data_util import (
    load_score_env, pretty_model_name,
)


def compute_bin_number(values, obs):
    """Compute the rank position of obs among values (1-based)."""
    sorted_vals = np.sort(values)
    equal_bins = np.where(sorted_vals == obs)[0]  # 0-based indices
    last_bin = np.sum(sorted_vals <= obs)

    if len(equal_bins) > 0:
        return int(np.random.choice(equal_bins)) + 1  # 1-based
    else:
        return int(last_bin) + 1


def compute_all_bin_assignments(res, models):
    """Compute bin assignments for each model, day, and dimension."""
    n = res["mvpp_list"][models[0]].shape[0]
    d = res["mvpp_list"][models[0]].shape[2]
    bin_list = {}

    for model in models:
        bin_list[model] = np.full((n, d), np.nan)
        for day in range(n):
            for i_d in range(d):
                mvpp_vals = res["mvpp_list"][model][day, :, i_d]
                # Skip NaN days for Clayton/Frank/Gumbel
                if model in ["Clayton", "Frank", "Gumbel"] and np.any(np.isnan(mvpp_vals)):
                    continue
                bin_list[model][day, i_d] = compute_bin_number(mvpp_vals, res["obs"][day, i_d])

    return bin_list


def construct_df_long(bin_array, num_bins, n):
    """Convert bin assignments to relative frequencies per bin."""
    d = bin_array.shape[1]
    max_rank = int(np.nanmax(bin_array))

    # Count occurrences of each rank for each dimension
    rank_counts = np.zeros((max_rank, d))
    for i_d in range(d):
        col = bin_array[:, i_d]
        col = col[~np.isnan(col)].astype(int)
        for r in col:
            if 1 <= r <= max_rank:
                rank_counts[r - 1, i_d] += 1

    # Redistribute into numBins equal-width bins
    new_bins = np.zeros((num_bins, d))
    for rank_bin in range(num_bins):
        a = max_rank / num_bins * rank_bin
        b = max_rank / num_bins * (rank_bin + 1)
        a_ceil = math.ceil(a)
        b_floor = math.floor(b)

        for i_d in range(d):
            count = 0.0
            if a_ceil >= 1:
                count += rank_counts[a_ceil - 1, i_d] * (a_ceil - a)
            if a_ceil < b_floor:
                for r in range(a_ceil + 1, b_floor + 1):
                    count += rank_counts[r - 1, i_d]
            if b_floor + 1 <= max_rank:
                count += rank_counts[b_floor, i_d] * (b - b_floor)
            new_bins[rank_bin, i_d] = count

    # Normalize by n
    new_bins = new_bins / n

    # Convert to long format: list of (bin_idx, dim_idx, value)
    rows = []
    for rank_bin in range(num_bins):
        for i_d in range(d):
            rows.append({
                "row": rank_bin + 1,
                "column": i_d + 1,
                "value": new_bins[rank_bin, i_d],
            })
    return rows


def create_boxplot_pit(model, bin_list, obs, num_bins, max_height, ax):
    """Create a single PIT boxplot on the given axes."""
    n = obs.shape[0]
    df_long = construct_df_long(bin_list[model], num_bins, n)

    bin_edges = np.linspace(0, 1, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = (1.0 / num_bins) * 0.9

    # Group values by bin
    bin_data = {i + 1: [] for i in range(num_bins)}
    for row in df_long:
        bin_data[row["row"]].append(row["value"])

    data_list = [bin_data[i + 1] for i in range(num_bins)]

    bp = ax.boxplot(data_list, positions=bin_centers, widths=bin_width,
                    showfliers=False, patch_artist=False)

    ax.axhline(1.0 / num_bins, color="steelblue", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max_height)
    ax.set_xticks(np.arange(0, 1 + 1e-9, 1.0 / num_bins))
    ax.set_xticklabels([f"{x:.1f}" for x in np.arange(0, 1 + 1e-9, 1.0 / num_bins)],
                       fontsize=7, rotation=0)

    vertical_breaks = 5
    yticks = np.linspace(0, max_height, vertical_breaks + 1)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.3f}" for y in yticks], fontsize=7)

    ax.set_ylabel("Relative Frequency", fontsize=9)
    ax.set_xlabel("PIT value", fontsize=9)
    ax.set_title(pretty_model_name(model), fontsize=10, ha="center")


def univariate_pit(config, file_name, num_bins=10, model_names=None,
                   save_folder=None, save_name=None):
    """Create PIT histograms/boxplots for forecast calibration assessment."""
    res = load_score_env(config, file_name)

    if save_folder is None:
        save_folder = os.path.join("Results", "Figures", "MVPP", file_name)
    os.makedirs(save_folder, exist_ok=True)

    mvpp_approaches = model_names

    # Compute bin assignments
    bin_list = compute_all_bin_assignments(res, mvpp_approaches)

    # Compute max height across all models
    n = res["obs"].shape[0]
    max_height = 0
    for model in mvpp_approaches:
        df_long = construct_df_long(bin_list[model], num_bins, n)
        vals = [r["value"] for r in df_long]
        if vals:
            max_height = max(max_height, max(vals))

    # Create grid layout
    n_models = len(mvpp_approaches)
    cols = math.ceil(math.sqrt(n_models))
    rows = math.ceil(n_models / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    for i, model in enumerate(mvpp_approaches):
        r, c = divmod(i, cols)
        create_boxplot_pit(model, bin_list, res["obs"], num_bins, max_height, axes[r, c])

    # Hide unused axes
    for i in range(n_models, rows * cols):
        r, c = divmod(i, cols)
        axes[r, c].set_visible(False)

    plt.tight_layout()

    if save_name is None:
        save_name = f"Boxplot_PIT_{file_name}.png"

    fig.savefig(os.path.join(save_folder, save_name), dpi=400, bbox_inches="tight")
    plt.close(fig)
