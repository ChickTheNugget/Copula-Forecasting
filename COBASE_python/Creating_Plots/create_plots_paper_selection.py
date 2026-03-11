"""
Python equivalent of COBASE_github/Creating Plots/create_plots_paper_selection.R

Creates all publication-ready figures and tables:
  - Figure 1: CRPS DM test (EMOS-Q vs EMOS-R) per station
  - Figure 2: SimSSh vs SimSSh-R (ES + VS)
  - Figure 3: MVPP methods vs COBASE-GCA (ES + VS)
  - Figure 4: COBASE parametric copulas vs model (ES + VS)
  - Table B.3: CRPS scores per station (LaTeX)
  - Table B.4: ES + VS scores (LaTeX)
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats as sp_stats

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from Postprocessing.Utilities.load_data_util import (
    load_score_env, load_dm_statistics, pretty_score_name,
)
from Creating_Plots.Utilities.phase_plots import create_phase_plots
from Creating_Plots.Utilities.dm_blend_plots import create_dm_blend_plots
from Creating_Plots.Utilities.dm_comprehensive_plots import create_comprehensive_dm_plots

def change_names(model_name):
    mapping = {
        "ens": "Raw Ensemble",
        "CopGCA": "GCA",
        "SimSchaake-Q": "SimSSh",
        "SimSchaake-R": "SimSSh-R",
        "ECC-Q": "ECC",
        "SSh-I14-Q": "SSh",
        "COBASE-CopGCA-Q": "COBASE-GCA",
        "COBASE-Clayton-Q": "COBASE-Clayton",
        "COBASE-Frank-Q": "COBASE-Frank",
        "COBASE-Gumbel-Q": "COBASE-Gumbel",
    }
    return mapping.get(model_name, model_name)


station_info = pd.DataFrame({
    "st_num": ["1", "2", "3"],
    "st_name": ["St1", "St2", "St3"],
    "group": ["Mock_data", "Mock_data", "Mock_data"],
})

all_groups_info = pd.DataFrame({
    "group_names": ["Mock_data"],
    "group_names_pretty": ["Mock Data"],
    "output_dim_standard": [10],
})

ALPHA = 0.25


def load_and_prepare_data(config, file_name, benchmark_name):
    """Load DM statistics for a single benchmark, flip bootstrap signs."""
    dfmc = load_dm_statistics(config, file_name)
    df = dfmc[dfmc["benchmark"] == benchmark_name].copy()
    bootstrap_cols = [c for c in df.columns if c.startswith("bootstrap_")]
    df[bootstrap_cols] = -1 * df[bootstrap_cols]
    return df


def filter_models_scores(df, model_names, keep_scores):
    """Filter df to specific models and scores."""
    df = df[df["model"].isin(model_names)].copy()
    df = df[df["score"].isin(keep_scores)].copy()
    return df


def pivot_bootstrap(df):
    """Pivot bootstrap columns to long format."""
    bootstrap_cols = [c for c in df.columns if c.startswith("bootstrap_")]
    id_cols = [c for c in df.columns if not c.startswith("bootstrap_")]
    return df.melt(id_vars=id_cols, value_vars=bootstrap_cols,
                   var_name="bootstrap", value_name="value")


def dm_boxplot(ax, data_groups, labels, title, xlabel, ylabel="DM test statistic",
               vlines=None, show_xlabel=True):
    """Create a DM test boxplot matching the R ggplot style."""
    qnorm_lo = sp_stats.norm.ppf(ALPHA)
    qnorm_hi = sp_stats.norm.ppf(1 - ALPHA)

    ax.axhspan(qnorm_lo, qnorm_hi, color="#BFBFBF", alpha=ALPHA, zorder=0)
    ax.axhline(0, linestyle="--", color="#404040", linewidth=0.8, zorder=1)

    positions = list(range(1, len(data_groups) + 1))
    bp = ax.boxplot(data_groups, positions=positions, widths=0.7,
                    showfliers=False, patch_artist=True, zorder=2)
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(0.6)

    ax.set_xticks(positions)
    if show_xlabel:
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=12)
        ax.set_xlabel(xlabel, fontsize=16)
    else:
        ax.set_xticklabels([])
        ax.set_xlabel("")
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_title(title, fontsize=14)

    if vlines:
        for x in vlines:
            ax.axvline(x, color="#BFBFBF", linestyle="--", linewidth=0.8)



def create_all_plots(config):
    """Create all plots and tables matching the R version."""

    figures_dir = os.path.join(config["cobase_dir"], config["results_folder"], "Figures")
    os.makedirs(figures_dir, exist_ok=True)

    print("working on: dmcrps_t2m", flush=True)

    dmcrps_benchmark = config["dmcrps_bm"][0]  # "EMOS-R"
    dmcrps_models = config["dmcrps_models"]     # ["EMOS-Q"]

    all_dfplot = []
    for gn in range(len(all_groups_info)):
        file_name = f"{all_groups_info['group_names'].iloc[gn]}_mout_{all_groups_info['output_dim_standard'].iloc[gn]}"

        # Load score env to get station/obs column info
        res = load_score_env(config, file_name)
        obs_cols = res["observation_columns"]
        stations = res["stations"]
        crps_scores = [f"crps_{o}-{s}" for o in obs_cols for s in stations]

        # Load DM data
        df = load_and_prepare_data(config, file_name, dmcrps_benchmark)
        dfplot = filter_models_scores(df, dmcrps_models, crps_scores)
        dfplot = pivot_bootstrap(dfplot)

        # Parse station from score name
        dfplot["station_full"] = dfplot["score"].str.replace("crps_", "", regex=False)
        dfplot[["var", "station"]] = dfplot["station_full"].str.split("-", n=1, expand=True)
        dfplot["var"] = dfplot["var"].map(lambda v: "T2m" if v in ["obs", "T_DRYB_10"] else "DPT")
        dfplot["group"] = all_groups_info["group_names"].iloc[gn]
        all_dfplot.append(dfplot)

    dmcrps_scores = pd.concat(all_dfplot, ignore_index=True)
    dmcrps_scores = dmcrps_scores.merge(station_info, left_on="station", right_on="st_num", how="left")
    dmcrps_scores["st_name"] = pd.Categorical(dmcrps_scores["st_name"],
                                               categories=station_info["st_name"].tolist(),
                                               ordered=True)

    # Plot T2m only
    t2m_data = dmcrps_scores[dmcrps_scores["var"] == "T2m"]
    station_order = station_info["st_name"].tolist()
    data_groups = []
    labels = []
    for st in station_order:
        vals = t2m_data[t2m_data["st_name"] == st]["value"].dropna().values
        if len(vals) > 0:
            data_groups.append(vals)
            labels.append(st)

    fig, ax = plt.subplots(figsize=(12, 6))
    dm_boxplot(ax, data_groups, labels,
               title="CRPS: EMOS v EMOS-R", xlabel="Station")
    fig.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.15)
    fig.savefig(os.path.join(figures_dir, "flos_dmcrps_t2m.pdf"), dpi=100)
    plt.close(fig)
    print("  saved flos_dmcrps_t2m.pdf", flush=True)

    print("working on: dmmvsimssh", flush=True)

    dmmvsimssh_models = config["dmmvsimssh_models"]      # ["SimSchaake-Q"]
    dmmvsimssh_benchmark = config["dmmvsimssh_bm"][0]    # "SimSchaake-R"
    dmmvsimssh_scores_list = ["es_list", "vs1_list"]

    all_dfplot = []
    for gn in range(len(all_groups_info)):
        file_name = f"{all_groups_info['group_names'].iloc[gn]}_mout_{all_groups_info['output_dim_standard'].iloc[gn]}"

        for sc_idx, keep_score in enumerate(dmmvsimssh_scores_list):
            df = load_and_prepare_data(config, file_name, dmmvsimssh_benchmark)
            dfplot = filter_models_scores(df, dmmvsimssh_models, [keep_score])
            dfplot = pivot_bootstrap(dfplot)
            dfplot["group_name"] = file_name
            dfplot["group_names_pretty"] = all_groups_info["group_names_pretty"].iloc[gn]
            dfplot["score"] = "Energy Score" if keep_score == "es_list" else "Variogram Score"
            dfplot["model"] = dfplot["model"].map(change_names)
            dfplot["benchmark"] = dfplot["benchmark"].map(change_names)
            all_dfplot.append(dfplot)

    dmmvsimssh_scores = pd.concat(all_dfplot, ignore_index=True)

    # 2-panel plot: ES and VS side by side
    score_types = ["Energy Score", "Variogram Score"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for i, sc in enumerate(score_types):
        sc_data = dmmvsimssh_scores[dmmvsimssh_scores["score"] == sc]
        groups = sc_data["group_names_pretty"].unique()
        data_groups = [sc_data[sc_data["group_names_pretty"] == g]["value"].dropna().values for g in groups]
        dm_boxplot(axes[i], data_groups, list(groups),
                   title=sc, xlabel="Data group")

    fig.suptitle("SimSSh v SimSSh-R", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.15, wspace=0.3)
    fig.savefig(os.path.join(figures_dir, "flos_dmesvs_simssh.pdf"), dpi=100)
    plt.close(fig)
    print("  saved flos_dmesvs_simssh.pdf", flush=True)

    print("working on: dmesvs_mvpp", flush=True)

    dmesvs_mvpp_models = config["dmesvs_mvpp_models"]
    dmesvs_mvpp_benchmark = config["dmesvs_mvpp_bm"][1]  # "COBASE-CopGCA-Q"
    dmesvs_mvpp_scores_list = ["es_list", "vs1_list"]

    all_dfplot = []
    for gn in range(len(all_groups_info)):
        file_name = f"{all_groups_info['group_names'].iloc[gn]}_mout_{all_groups_info['output_dim_standard'].iloc[gn]}"

        for sc_idx, keep_score in enumerate(dmesvs_mvpp_scores_list):
            df = load_and_prepare_data(config, file_name, dmesvs_mvpp_benchmark)
            dfplot = filter_models_scores(df, dmesvs_mvpp_models, [keep_score])
            dfplot = pivot_bootstrap(dfplot)
            dfplot["group_name"] = file_name
            dfplot["group_names_pretty"] = all_groups_info["group_names_pretty"].iloc[gn]
            dfplot["score"] = "Energy Score" if keep_score == "es_list" else "Variogram Score"
            dfplot["model"] = dfplot["model"].map(change_names)
            dfplot["benchmark"] = dfplot["benchmark"].map(change_names)
            all_dfplot.append(dfplot)

    dmesvs_mvpp_scores = pd.concat(all_dfplot, ignore_index=True)

    # Order models as in R: SSh, SimSSh, ECC, GCA
    model_order = ["SSh", "SimSSh", "ECC", "GCA"]
    dmesvs_mvpp_scores["model"] = pd.Categorical(dmesvs_mvpp_scores["model"],
                                                   categories=model_order, ordered=True)
    dmesvs_mvpp_scores = dmesvs_mvpp_scores.dropna(subset=["model"])

    # 2-row plot: ES top, VS bottom (facet by score + group)
    score_types = ["Energy Score", "Variogram Score"]
    groups = all_groups_info["group_names_pretty"].tolist()
    n_cols = len(groups)
    fig, axes = plt.subplots(len(score_types), n_cols,
                             figsize=(12, 8), squeeze=False)
    for row, sc in enumerate(score_types):
        for col, grp in enumerate(groups):
            mask = (dmesvs_mvpp_scores["score"] == sc) & (dmesvs_mvpp_scores["group_names_pretty"] == grp)
            sc_data = dmesvs_mvpp_scores[mask]
            data_groups = []
            labels = []
            for m in model_order:
                vals = sc_data[sc_data["model"] == m]["value"].dropna().values
                if len(vals) > 0:
                    data_groups.append(vals)
                    labels.append(m)
            is_bottom_row = (row == len(score_types) - 1)
            dm_boxplot(axes[row, col], data_groups, labels,
                       title=f"{sc}, {grp}", xlabel="Reshuffling method",
                       show_xlabel=is_bottom_row)

    fig.suptitle("MVPP method v COBASE-GCA", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.90, bottom=0.12, hspace=0.35, wspace=0.3)
    fig.savefig(os.path.join(figures_dir, "flos_dmesvs_mvpp.pdf"), dpi=100)
    plt.close(fig)
    print("  saved flos_dmesvs_mvpp.pdf", flush=True)

    print("working on: dmesvs_parcop", flush=True)

    dmesvs_parcop_models = config["dmesvs_parcop_models"]
    dmesvs_parcop_benchmarks = config["dmesvs_parcop_bm"]
    dmesvs_parcop_scores_list = ["es_list", "vs1_list"]

    all_dfplot = []
    for gn in range(len(all_groups_info)):
        file_name = f"{all_groups_info['group_names'].iloc[gn]}_mout_{all_groups_info['output_dim_standard'].iloc[gn]}"

        for sc_idx, keep_score in enumerate(dmesvs_parcop_scores_list):
            # Each model has its own benchmark
            dfs_bb = []
            for bb in range(len(dmesvs_parcop_benchmarks)):
                df = load_and_prepare_data(config, file_name, dmesvs_parcop_benchmarks[bb])
                df_filt = filter_models_scores(df, [dmesvs_parcop_models[bb]], [keep_score])
                dfs_bb.append(df_filt)
            df2 = pd.concat(dfs_bb, ignore_index=True)

            dfplot = pivot_bootstrap(df2)
            dfplot["group_name"] = file_name
            dfplot["group_names_pretty"] = all_groups_info["group_names_pretty"].iloc[gn]
            dfplot["score"] = "Energy Score" if keep_score == "es_list" else "Variogram Score"
            dfplot["model"] = dfplot["model"].map(change_names)
            dfplot["benchmark"] = dfplot["benchmark"].map(change_names)
            all_dfplot.append(dfplot)

    dmesvs_parcop_scores = pd.concat(all_dfplot, ignore_index=True)

    # Order models
    parcop_model_order = [change_names(m) for m in dmesvs_parcop_models]
    dmesvs_parcop_scores["model"] = pd.Categorical(dmesvs_parcop_scores["model"],
                                                     categories=parcop_model_order, ordered=True)

    # 2-row plot with vertical dividers
    score_types = ["Energy Score", "Variogram Score"]
    groups = all_groups_info["group_names_pretty"].tolist()
    n_cols = len(groups)
    fig, axes = plt.subplots(len(score_types), n_cols,
                             figsize=(12, 8), squeeze=False)
    for row, sc in enumerate(score_types):
        for col, grp in enumerate(groups):
            mask = (dmesvs_parcop_scores["score"] == sc) & (dmesvs_parcop_scores["group_names_pretty"] == grp)
            sc_data = dmesvs_parcop_scores[mask]
            data_groups = []
            labels = []
            for m in parcop_model_order:
                vals = sc_data[sc_data["model"] == m]["value"].dropna().values
                if len(vals) > 0:
                    data_groups.append(vals)
                    labels.append(m)
            vlines = [i + 0.5 for i in range(1, len(labels))]
            is_bottom_row = (row == len(score_types) - 1)
            dm_boxplot(axes[row, col], data_groups, labels,
                       title=f"{sc}, {grp}", xlabel="Parametric copula method",
                       vlines=vlines, show_xlabel=is_bottom_row)

    fig.suptitle("COBASE-model v model", fontsize=16, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.90, bottom=0.12, hspace=0.35, wspace=0.3)
    fig.savefig(os.path.join(figures_dir, "flos_dmesvs_parcop.pdf"), dpi=100)
    plt.close(fig)
    print("  saved flos_dmesvs_parcop.pdf", flush=True)

    print("working on: crps table (Table B.3)", flush=True)

    crps_model_names_list = ["ens"] + config["crps_scores_models"]

    all_crps = []
    for gn in range(len(all_groups_info)):
        file_name = f"{all_groups_info['group_names'].iloc[gn]}_mout_{all_groups_info['output_dim_standard'].iloc[gn]}"
        res = load_score_env(config, file_name)

        obs_cols = res["observation_columns"]
        stations = res["stations"]
        col_names = [f"{o}-{s}" for o in obs_cols for s in stations]

        for mm in crps_model_names_list:
            crps_data = res["crps_list"][mm]
            col_means = np.mean(crps_data, axis=0)
            for idx, cn in enumerate(col_names):
                var_name, st_num = cn.split("-", 1)
                all_crps.append({
                    "crps": col_means[idx],
                    "var": var_name,
                    "st_num": st_num,
                    "model": change_names(mm),
                    "score": "crps_list",
                })

    out_crps = pd.DataFrame(all_crps)

    # Filter for T2m (obs or T_DRYB_10)
    out_crps_df = out_crps[out_crps["var"].isin(["obs", "T_DRYB_10"])].copy()
    out_crps_df = out_crps_df.merge(station_info, on="st_num", how="left")
    out_crps_df = out_crps_df.rename(columns={"st_name": "Station"})
    out_crps_df = out_crps_df[["Station", "model", "crps"]].drop_duplicates(subset=["Station", "model"])

    # Pivot to wide format
    out_crps_wide = out_crps_df.pivot(index="Station", columns="model", values="crps")

    # Reorder columns (skip "ens"/Raw Ensemble - use crps_scores_models only)
    col_order = [change_names(m) for m in crps_model_names_list[1:]]
    col_order = [c for c in col_order if c in out_crps_wide.columns]
    out_crps_wide = out_crps_wide[col_order]

    # Reorder rows by station order
    out_crps_wide = out_crps_wide.reindex(station_info["st_name"])

    # Write LaTeX table
    out_crps_wide.index.name = None
    out_crps_wide.columns.name = None
    latex_str = out_crps_wide.to_latex(float_format="%.4f", na_rep="")
    crps_path = os.path.join(figures_dir, "crps_table.tex")
    with open(crps_path, "w") as f:
        f.write(latex_str)
    print(f"  saved crps_table.tex", flush=True)

    print("working on: esvs table (Table B.4)", flush=True)

    esvs_model_names_list = ["ens"] + config["mvpp_scores_models"]
    esvs_model_order = ["SimSSh-R", "SimSSh", "SSh", "ECC", "GCA", "Clayton", "Frank",
                        "Gumbel", "COBASE-GCA", "COBASE-Clayton", "COBASE-Frank", "COBASE-Gumbel"]
    mvscores_list = ["es_list", "vs1_list"]

    all_esvs = []
    for gn in range(len(all_groups_info)):
        file_name = f"{all_groups_info['group_names'].iloc[gn]}_mout_{all_groups_info['output_dim_standard'].iloc[gn]}"
        res = load_score_env(config, file_name)

        for mm in esvs_model_names_list:
            for s in mvscores_list:
                val = np.mean(res[s][mm])
                all_esvs.append({
                    "value": val,
                    "group": all_groups_info["group_names"].iloc[gn],
                    "group_pretty": all_groups_info["group_names_pretty"].iloc[gn],
                    "model": change_names(mm),
                    "score": "Energy Score" if s == "es_list" else "Variogram Score",
                })

    out_esvs = pd.DataFrame(all_esvs).drop_duplicates()

    # Add abbreviations and pivot
    out_esvs["score_abbrev"] = out_esvs["score"].map(
        {"Energy Score": "ESS", "Variogram Score": "VSS"})
    out_esvs["group_score"] = out_esvs["group_pretty"] + "_" + out_esvs["score_abbrev"]

    out_esvs_wide = out_esvs.pivot(index="model", columns="group_score", values="value")

    # Reorder rows (R excludes "Raw Ensemble" from the ordered list)
    ordered_models = [m for m in esvs_model_order if m in out_esvs_wide.index]
    out_esvs_wide = out_esvs_wide.reindex(ordered_models)
    out_esvs_wide.index.name = None
    out_esvs_wide.columns.name = None

    latex_str = out_esvs_wide.to_latex(float_format="%.4f", na_rep="")
    esvs_path = os.path.join(figures_dir, "esvs_table.tex")
    with open(esvs_path, "w") as f:
        f.write(latex_str)
    print(f"  saved esvs_table.tex", flush=True)

    # --- Phase 1 & Phase 2 plots ---
    print("working on: Phase 1 & Phase 2 plots", flush=True)
    file_name = f"{all_groups_info['group_names'].iloc[0]}_mout_{all_groups_info['output_dim_standard'].iloc[0]}"
    score_env = load_score_env(config, file_name)
    create_phase_plots(config, score_env)

    # --- DM test: Blend vs benchmarks ---
    print("working on: DM Blend vs benchmarks", flush=True)
    create_dm_blend_plots(config, score_env)

    # --- Comprehensive DM comparisons ---
    print("working on: Comprehensive DM comparisons", flush=True)
    create_comprehensive_dm_plots(config, score_env)


if __name__ == "__main__":
    import yaml

    # When run directly, load config and execute
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    os.chdir(project_dir)
    sys.path.insert(0, project_dir)

    config_path = os.path.join(project_dir, "config.yml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)["default"]

    create_all_plots(config)
