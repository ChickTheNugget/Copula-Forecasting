import os
import numpy as np

from Postprocessing.Utilities.load_data_util import (
    load_score_env, pretty_score_name,
)


def save_table_full(config, file_name, model_names, scores, save_folder, show_sd=True):
    """Generate a LaTeX table from score data with mean +/- SD format.

    Matches R's save_table_full() from create_score_tables.R.
    """
    res = load_score_env(config, file_name)
    os.makedirs(save_folder, exist_ok=True)

    # Header
    col_spec = "|ll" + "|l" * len(model_names) + "|"
    model_headers = " ".join(f"& \\textbf{{{m}}}" for m in model_names)
    table = f"""
    \\begin{{table}}[!ht]
    \\centering
    \\makebox[\\textwidth]{{
    \\begin{{tabular}}{{{col_spec}}}
    \\hline
    \\multicolumn{{2}}{{|l|}}{{}}  {model_headers}\\\\\\hline
"""

    score_names = [pretty_score_name(s) for s in scores]

    for i, score in enumerate(scores):
        score_name = score_names[i]
        scores_per_model = res[score]

        ref_model = model_names[1] if len(model_names) > 1 else model_names[0]
        ref_data = scores_per_model[ref_model]

        if ref_data.ndim == 2:
            d = ref_data.shape[1]
            table += f"\\multicolumn{{1}}{{|c|}}{{\\multirow{{{d}}}{{*}}{{{score_name}}}}}\n"

            for dd in range(d):
                if dd != 0:
                    table += "\\multicolumn{1}{|l|}{} \n"
                table += f" & {dd + 1}"

                for model in model_names:
                    val = np.mean(scores_per_model[model][:, dd])
                    sd_val = np.std(scores_per_model[model][:, dd], ddof=1)

                    if show_sd:
                        sd_str = f"\\pm {sd_val:.2f}$"
                    else:
                        sd_str = "$"
                    table += f"& ${val:.2f}{sd_str}"

                if dd != d - 1:
                    table += f"\\\\ \\cline{{2-{len(model_names) + 2}}}\n"
                else:
                    table += "\\\\ \\hline\n"

        else:
            table += f"\\multicolumn{{2}}{{|c|}}{{{score_name}}}\n"

            for model in model_names:
                val = np.mean(scores_per_model[model])
                sd_val = np.std(scores_per_model[model], ddof=1)

                if show_sd:
                    sd_str = f"\\pm {sd_val:.2f}$"
                else:
                    sd_str = "$"
                table += f" & ${val:.2f}{sd_str}"

            table += "\\\\\\hline \n"

    table += """    \\end{tabular}
    }
    \\end{table}"""

    save_path = os.path.join(save_folder, f"table_{file_name}.txt")
    with open(save_path, "w") as f:
        f.write(table)
