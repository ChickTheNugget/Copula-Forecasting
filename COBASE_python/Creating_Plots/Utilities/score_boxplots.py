import os
import re
import numpy as np
import matplotlib.pyplot as plt
import colorsys

from Postprocessing.Utilities.load_data_util import (
    load_score_env, load_scores, pretty_score_name,
)


def rainbow_hcl(n):
    """Generate n rainbow colors similar to R's colorspace::rainbow_hcl."""
    colors = []
    for i in range(n):
        hue = (i / n) * 360
        rgb = colorsys.hls_to_rgb(hue / 360, 0.55, 0.7)
        colors.append(rgb)
    return colors


def create_boxplots(config, file_name, model_names=None, input_scores=None):
    """Create boxplot distributions of scores by model, matching R version."""
    res = load_score_env(config, file_name)

    plot_folder = os.path.join("Results", "Figures", "MVPP", file_name)
    os.makedirs(plot_folder, exist_ok=True)

    if model_names is None:
        model_names = list(res["es_list"].keys())

    mypal = rainbow_hcl(len(model_names))
    mypal_use = {m: mypal[i] for i, m in enumerate(model_names)}

    input_models = model_names

    if input_scores is None:
        input_scores = load_scores(res)

    def boxplot_score(this_score):
        data_list = []
        labels = []

        for input_name in input_models:
            if re.search(r"\d+$", this_score) and this_score.startswith("crps_"):
                # Per-station CRPS: extract column index
                # Score name like "crps_obs-1" -> need to find matching column
                vals = res["crps_list"][input_name]
                # Find the column that matches
                obs_cols = res["observation_columns"]
                stations = res["stations"]
                col_names = [f"{o}-{s}" for o in obs_cols for s in stations]
                score_suffix = this_score.replace("crps_", "")
                if score_suffix in col_names:
                    col_idx = col_names.index(score_suffix)
                    val = vals[:, col_idx]
                else:
                    # Try numeric index (R-style crps_1, crps_2)
                    n_idx = int(re.sub(r"[^0-9]", "", this_score)) - 1
                    val = vals[:, n_idx]
            else:
                val = np.asarray(res[this_score][input_name]).ravel()

            data_list.append(val)
            labels.append(input_name)

        fig, ax = plt.subplots(figsize=(12, 6))

        # Compute y-limits from 5-95 percentile
        all_vals = np.concatenate([d for d in data_list if len(d) > 0])
        q05, q95 = np.nanpercentile(all_vals, [5, 95])

        bp = ax.boxplot(data_list, showfliers=False, patch_artist=True, widths=0.7)
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("white")
            patch.set_edgecolor(mypal_use[labels[i]])
        for i, med in enumerate(bp["medians"]):
            med.set_color(mypal_use[labels[i]])
        for element in ["whiskers", "caps"]:
            for i, item in enumerate(bp[element]):
                item.set_color(mypal_use[labels[i // 2]])

        ax.axhline(0, linestyle="--", color="#404040", linewidth=0.8)
        ax.set_ylim(q05, q95)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("Score value", fontsize=12)
        ax.set_xlabel("Model", fontsize=12)
        ax.set_title(pretty_score_name(this_score), fontsize=14)

        # Legend
        patches = [plt.Line2D([0], [0], color=mypal_use[m], lw=2, label=m) for m in labels]
        ax.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.35),
                  ncol=min(6, len(labels)), fontsize=8)

        plt.tight_layout()
        fname = f"boxplot_{this_score}_{file_name}.png"
        fig.savefig(os.path.join(plot_folder, fname), dpi=400, bbox_inches="tight")
        plt.close(fig)

    for this_score in input_scores:
        boxplot_score(this_score)
