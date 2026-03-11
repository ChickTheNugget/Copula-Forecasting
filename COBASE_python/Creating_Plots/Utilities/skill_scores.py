import os
import re
import numpy as np
import matplotlib.pyplot as plt
import colorsys

from Postprocessing.Utilities.load_data_util import (
    load_score_env, load_scores, pretty_score_name, pretty_model_name,
)


def rainbow_hcl(n):
    """Generate n rainbow colors similar to R's colorspace::rainbow_hcl."""
    colors = []
    for i in range(n):
        hue = (i / n) * 360
        rgb = colorsys.hls_to_rgb(hue / 360, 0.55, 0.7)
        colors.append(rgb)
    return colors


def compute_skill_score(val, refval):
    """Skill score: 1 - val/refval."""
    if refval == 0:
        return 0.0
    return 1.0 - val / refval


def create_skill_plots(config, file_name, plot_folder, plot_width=12,
                       plot_height=6, model_names=None, input_scores=None,
                       benchmark="SSh-I14"):
    """Create skill score plots relative to a benchmark model."""
    res = load_score_env(config, file_name)

    os.makedirs(plot_folder, exist_ok=True)

    if model_names is None:
        model_names = list(res["es_list"].keys())

    mypal = rainbow_hcl(len(model_names))
    mypal_use = {m: mypal[i] for i, m in enumerate(model_names)}

    input_models = model_names

    if input_scores is None:
        input_scores = load_scores(res)

    def skill_score_plot(this_score):
        ref_values = np.asarray(res[this_score][benchmark]).ravel()

        data_list = []
        labels = []

        for input_name in input_models:
            vals = np.asarray(res[this_score][input_name]).ravel()
            skill_vals = np.array([compute_skill_score(v, r) for v, r in zip(vals, ref_values)])
            data_list.append(skill_vals)
            labels.append(pretty_model_name(input_name))

        fig, ax = plt.subplots(figsize=(plot_width, plot_height))

        bp = ax.boxplot(data_list, showfliers=False, patch_artist=True, widths=0.7)
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("white")
            patch.set_edgecolor(mypal_use[input_models[i]])
        for i, med in enumerate(bp["medians"]):
            med.set_color(mypal_use[input_models[i]])
        for element in ["whiskers", "caps"]:
            for i, item in enumerate(bp[element]):
                item.set_color(mypal_use[input_models[i // 2]])

        ax.axhline(0, linestyle="--", color="#404040", linewidth=0.8)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("Score value", fontsize=12)
        ax.set_xlabel("Model", fontsize=12)
        ax.set_title(pretty_score_name(this_score), fontsize=14)

        patches = [plt.Line2D([0], [0], color=mypal_use[m], lw=2, label=pretty_model_name(m))
                   for m in input_models]
        ax.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.35),
                  ncol=min(6, len(labels)), fontsize=8)

        plt.tight_layout()
        fname = f"skillScores_{this_score}_{file_name}.png"
        fig.savefig(os.path.join(plot_folder, fname), dpi=400, bbox_inches="tight")
        plt.close(fig)

    for this_score in input_scores:
        skill_score_plot(this_score)
