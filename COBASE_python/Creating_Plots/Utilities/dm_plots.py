import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats as sp_stats

from Postprocessing.Utilities.load_data_util import (
    load_score_env, load_dm_statistics, pretty_model_name, pretty_score_name,
)


# --------------------- Helper Functions ---------------------

def load_and_prepare_data(config, file_name, benchmark_name):
    """Load score env and DM statistics for a single benchmark, flip bootstrap signs."""
    res = load_score_env(config, file_name)
    dfmc = load_dm_statistics(config, file_name)

    df = dfmc[dfmc["benchmark"] == benchmark_name].copy()
    bootstrap_cols = [c for c in df.columns if c.startswith("bootstrap_")]
    df[bootstrap_cols] = -1 * df[bootstrap_cols]

    return {"df": df, "res": res}


def load_and_prepare_data_comparisons(config, file_name, benchmarks, models):
    """Load DM statistics for multiple (benchmark, model) pairs, flip bootstrap signs."""
    if len(benchmarks) != len(models):
        raise ValueError("Length of 'benchmarks' must match length of 'models'")

    res = load_score_env(config, file_name)
    dfmc = load_dm_statistics(config, file_name)

    filter_pairs = pd.DataFrame({"benchmark": benchmarks, "model": models})
    df = dfmc.merge(filter_pairs, on=["benchmark", "model"], how="inner").copy()

    bootstrap_cols = [c for c in df.columns if c.startswith("bootstrap_")]
    df[bootstrap_cols] = -1 * df[bootstrap_cols]

    return {"df": df, "res": res}


def filter_models(df, model_names, input_scores):
    """Filter dataframe to keep specific models and scores."""
    if model_names is not None:
        df = df[df["model"].isin(model_names)].copy()
    else:
        model_names = df["model"].unique().tolist()

    return {"df": df, "model_names": model_names, "input_scores": input_scores}


def define_palette(model_names):
    """Create color scheme: darkred if 'sh' in name, else steelblue."""
    return {m: "darkred" if "sh" in m else "steelblue" for m in model_names}


def plot_scores(dfplot, score, palette, model_names, benchmarks,
                display_method_type, single_plot, ax=None):
    """Create a boxplot of DM test statistics matching the R version."""
    alpha = 0.25
    qnorm_lo = sp_stats.norm.ppf(alpha)
    qnorm_hi = sp_stats.norm.ppf(1 - alpha)

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    # Gray confidence band
    ax.axhspan(qnorm_lo, qnorm_hi, color="#BFBFBF", alpha=alpha, zorder=0)
    # Horizontal dashed line at 0
    ax.axhline(0, linestyle="--", color="#404040", linewidth=0.8, zorder=1)

    pretty_names = [pretty_model_name(m) for m in model_names]
    pretty_bm_names = [pretty_model_name(b) for b in benchmarks]

    # Map model -> pretty name in dfplot
    name_map = {m: pretty_model_name(m) for m in dfplot["model"].unique()}
    dfplot = dfplot.copy()
    dfplot["model"] = dfplot["model"].map(name_map).fillna(dfplot["model"])

    if single_plot:
        # Group by score (station), plot each as a separate box
        groups = dfplot.groupby("score", sort=False)
        positions = list(range(1, len(groups) + 1))
        data_list = []
        tick_labels = []
        for i, (sc_name, grp) in enumerate(groups):
            data_list.append(grp["value"].dropna().values)
            tick_labels.append(sc_name.replace("crps", "station"))
    else:
        # Group by model
        data_list = []
        tick_labels = []
        for m in pretty_names:
            vals = dfplot[dfplot["model"] == m]["value"].dropna().values
            data_list.append(vals)
            tick_labels.append(m)
        positions = list(range(1, len(tick_labels) + 1))

    bp = ax.boxplot(data_list, positions=positions, widths=0.7,
                    showfliers=False, patch_artist=True, zorder=2)

    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel("DM test statistic", fontsize=16)

    # Vertical dividers + benchmark labels for multiple benchmarks
    if len(benchmarks) > 1:
        for i in range(1, len(model_names)):
            ax.axvline(i + 0.5, color="#999999", linestyle="--", linewidth=0.8)
        for i, pn in enumerate(pretty_names):
            bm_label = pretty_bm_names[i] if i < len(pretty_bm_names) else pretty_bm_names[0]
            ax.text(i + 1, 0.05, bm_label, ha="center", va="bottom", fontsize=8, color="black")

    return ax


def save_plot(plot_folder, file_name, fig, width=12, height=6, dpi=100):
    """Save figure to file."""
    os.makedirs(plot_folder, exist_ok=True)
    fig.savefig(os.path.join(plot_folder, file_name),
                width=width, height=height, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def create_and_save_plot(score_name, df2, model_names, palette, plot_folder,
                         file_name_prefix, benchmarks, save_name,
                         plot_width=None, plot_height=None,
                         method_type=False, single_plot=True):
    """Filter for a specific score, pivot bootstrap columns, plot, and save."""
    if isinstance(score_name, list):
        dfplot = df2[df2["score"].isin(score_name)].copy()
    else:
        dfplot = df2[df2["score"] == score_name].copy()

    bootstrap_cols = [c for c in dfplot.columns if c.startswith("bootstrap_")]
    id_cols = [c for c in dfplot.columns if not c.startswith("bootstrap_")]
    dfplot = dfplot.melt(id_vars=id_cols, value_vars=bootstrap_cols,
                         var_name="bootstrap", value_name="value")

    if plot_width is None:
        plot_width = 2.5 + 0.75 * len(dfplot["model"].unique())
    if plot_height is None:
        plot_height = 4.5

    fig, ax = plt.subplots(figsize=(plot_width, plot_height))
    plot_scores(dfplot, score_name, palette, model_names, benchmarks,
                method_type, single_plot, ax=ax)

    if len(benchmarks) > 1:
        title = pretty_score_name(score_name) if isinstance(score_name, str) else pretty_score_name(score_name[0])
    else:
        bm_label = pretty_model_name(benchmarks[0])
        if isinstance(score_name, str):
            title = f"{pretty_score_name(score_name)} vs {bm_label}"
        else:
            title = f"{pretty_score_name(score_name[0]).split('-')[0]} vs {bm_label}"
    ax.set_title(title, fontsize=16)

    if save_name is None:
        sn = score_name if isinstance(score_name, str) else "_".join(score_name)
        if len(benchmarks) == 1:
            save_name = f"{benchmarks[0]}_benchmark_{sn}_{file_name_prefix}.png"
        else:
            save_name = f"multiple_benchmark_{sn}_{file_name_prefix}.png"

    save_plot(plot_folder, save_name, fig, plot_width, plot_height)


# --------------------- Main Functions ---------------------

def create_dm_plots(file_name, data_env, model_names=None, input_scores=None,
                    benchmarks=None, save_folder=None, save_name=None,
                    plot_width=None, plot_height=None, method_type=False,
                    single_plot=True):
    """Create DM plots for all scores."""
    df = data_env["df"]
    res = data_env["res"]

    if input_scores is None:
        input_scores = df["score"].unique().tolist()

    filt = filter_models(df, model_names, input_scores)
    df2 = filt["df"]
    model_names = filt["model_names"]
    input_scores = filt["input_scores"]

    if save_folder is None:
        save_folder = f"Results/Figures/MVPP/{file_name}/"

    palette = define_palette(model_names)

    if not single_plot:
        for score in input_scores:
            create_and_save_plot(score, df2, model_names, palette, save_folder,
                                file_name, benchmarks, save_name,
                                plot_width, plot_height, method_type)
    else:
        create_and_save_plot(input_scores, df2, model_names, palette, save_folder,
                             file_name, benchmarks, save_name,
                             plot_width, plot_height, method_type, single_plot)


def create_dm_plots_single_benchmark(config, file_name, benchmark_name,
                                     model_names=None, input_scores=None,
                                     save_folder=None, save_name=None,
                                     plot_width=None, plot_height=None,
                                     method_type=False, single_plot=True):
    """Load single benchmark data and create DM plots."""
    data_env = load_and_prepare_data(config, file_name, benchmark_name)
    create_dm_plots(file_name, data_env, model_names, input_scores,
                    [benchmark_name], save_folder, save_name,
                    plot_width, plot_height, method_type, single_plot)


def create_dm_plots_mult_benchmarks(config, file_name, benchmarks, model_names,
                                    input_scores=None, save_folder=None,
                                    save_name=None, plot_width=None,
                                    plot_height=None, method_type=False):
    """Load multiple (benchmark, model) pairs and create DM plots."""
    data_env = load_and_prepare_data_comparisons(config, file_name, benchmarks, model_names)
    create_dm_plots(file_name, data_env, model_names, input_scores,
                    benchmarks, save_folder, save_name,
                    plot_width, plot_height, method_type)
