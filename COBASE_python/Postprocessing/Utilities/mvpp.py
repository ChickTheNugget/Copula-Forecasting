import os
import pickle
import re

import numpy as np

from Postprocessing.Utilities.load_data_util import (
    load_data,
    load_dimension_transform,
    load_sim_matrix,
    load_transformed_data,
)
from Postprocessing.Utilities.scores_util import add_scores
from Postprocessing.Utilities.mvpp_methods import mvpp
from Postprocessing.Utilities.DM_util import compute_DM_scores


def postprocess_all(config, file_name, observation_columns, ensemble_regex, output_dim_standard):
    """Orchestrate the full multivariate post-processing pipeline."""

    # Fixed settings
    trainingDays = config["UVPP_Training_Window"] + config["MVPP_Training_Window"]
    trainingWindow = config["MVPP_Training_Window"]

    # Set random seed
    np.random.seed(1)

    # Stations and days from the data
    data = load_data(config, file_name)
    stations = data["station"].unique()
    days = sorted(data["td"].unique())
    nout = len(days) - trainingDays
    d = len(stations) * len(observation_columns)
    get_dimension = load_dimension_transform(stations, observation_columns)

    # Ensemble members
    ens_cols = [c for c in data.columns if re.match(ensemble_regex[0], c)]
    m = len(ens_cols)

    # Dict to store scores (replaces R environment)
    score_env = {}
    score_env["file_name"] = file_name
    score_env["d"] = d
    score_env["stations"] = [str(s) for s in stations]
    score_env["nout"] = nout
    score_env["trainingDays"] = trainingDays
    score_env["trainingWindow"] = trainingWindow
    score_env["observation_columns"] = list(observation_columns)
    score_env["ensemble_regex"] = list(ensemble_regex)

    # Load transformed data
    transformed_data = load_transformed_data(config, file_name)
    score_env["obs"] = transformed_data["obs"]
    score_env["obs_init"] = transformed_data["obs"]
    score_env["ensfc"] = transformed_data["ensfc"]
    score_env["ensfc_init"] = transformed_data["ensfc_init"]

    if "mvpp_list" not in score_env:
        score_env["mvpp_list"] = {}
    score_env["mvpp_list"]["ens"] = transformed_data["ensfc"]

    # Load precomputed similarity matrix
    sim_matrix = load_sim_matrix(config, file_name)
    score_env["sim_matrix"] = sim_matrix

    # Add the ensemble scores
    add_scores(
        score_env=score_env,
        res={"mvppout": transformed_data["ensfc"]},
        method="ens",
        start_time=0,
    )

    # Helper: wraps mvpp() with common arguments
    def mvpp_adjusted(**kwargs):
        has_output_dim = "output_dim" in kwargs
        has_training_window = "trainingWindow" in kwargs

        if has_output_dim:
            return mvpp(
                transformed_data=transformed_data,
                score_env=score_env,
                **kwargs,
            )

        if has_training_window:
            return mvpp(
                transformed_data=transformed_data,
                score_env=score_env,
                output_dim=output_dim_standard,
                addTrainingDays=True,
                **kwargs,
            )

        return mvpp(
            transformed_data=transformed_data,
            score_env=score_env,
            trainingWindow=trainingWindow,
            output_dim=output_dim_standard,
            **kwargs,
        )

    ##################
    ## EMOS for ECC ##
    ##################
    print("In Postprocessing/Utilities/mvpp.py: doing the post-processing...")

    emos_q = mvpp_adjusted(method="EMOS", variant="Q", output_dim=m, saveScores=False)
    emos_r = mvpp_adjusted(method="EMOS", variant="R", output_dim=m, saveScores=False)

    #########
    ## ECC ##
    #########
    ecc_q = mvpp_adjusted(method="ECC", variant="Q", EMOS_sample=emos_q["mvppout"])
    ecc_r = mvpp_adjusted(method="ECC", variant="R", EMOS_sample=emos_r["mvppout"])

    ##########
    ## EMOS ##
    ##########
    emos_q = mvpp_adjusted(method="EMOS", variant="Q")
    emos_r = mvpp_adjusted(method="EMOS", variant="R")

    #########
    ## SSH ##
    #########
    # SSh-I14
    ssh_i = mvpp_adjusted(method="SSh-I14", EMOS_sample=emos_q["mvppout"], variant="Q")

    # SimSchaake-Q
    ssh_sim = mvpp_adjusted(method="SimSchaake", EMOS_sample=emos_q["mvppout"],
                            sim_matrix=sim_matrix, variant="Q")

    # SimSchaake-R
    ssh_sim = mvpp_adjusted(method="SimSchaake", EMOS_sample=emos_r["mvppout"],
                            sim_matrix=sim_matrix, variant="R")

    #########
    ## GCA ##
    #########
    print(f"\n--- Starting Copula methods (CopGCA, Clayton, Frank, Gumbel) ---", flush=True)
    gca_cop = mvpp_adjusted(method="CopGCA")

    # COBASE-CopGCA-Q
    gca_cop_sh = mvpp_adjusted(method="CopGCA", EMOS_sample=emos_q["mvppout"],
                               shuffle=True, MVPP_sample=gca_cop["mvppout"], variant="Q")

    #########################
    ## Archimedean Copulas ##
    #########################
    clayton = mvpp_adjusted(method="Clayton")
    gumbel = mvpp_adjusted(method="Gumbel")
    frank = mvpp_adjusted(method="Frank")

    # COBASE shuffled versions
    clayton_sh = mvpp_adjusted(method="Clayton", EMOS_sample=emos_q["mvppout"],
                               shuffle=True, MVPP_sample=clayton["mvppout"], variant="Q")
    gumbel_sh = mvpp_adjusted(method="Gumbel", EMOS_sample=emos_q["mvppout"],
                              shuffle=True, MVPP_sample=gumbel["mvppout"], variant="Q")
    frank_sh = mvpp_adjusted(method="Frank", EMOS_sample=emos_q["mvppout"],
                             shuffle=True, MVPP_sample=frank["mvppout"], variant="Q")

    ##############################################################
    ## Phase 1: Ensemble-Window Copula (find optimal window i) ##
    ##############################################################
    print(f"\n--- Phase 1: Ensemble-Window Copula (testing window sizes) ---", flush=True)
    ens_windows = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]

    for i in ens_windows:
        mvpp_adjusted(method="EnsWin", ens_window=i, variant=f"i{i}",
                      EMOS_sample=emos_q["mvppout"])

    ##############################################################
    ## Phase 2: Blended Copula (find optimal blend ratio r)     ##
    ##   Test all combinations of ens_window x blend_ratio      ##
    ##############################################################
    print(f"\n--- Phase 2: Blended Copula (testing window x ratio grid) ---", flush=True)
    blend_ens_windows = [1, 3, 5, 10, 15, 20, 30]
    blend_ratios = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]

    for bw in blend_ens_windows:
        for r in blend_ratios:
            label = f"i{bw}_r{int(r*100)}"
            mvpp_adjusted(method="Blend", ens_window=bw,
                          blend_ratio=r, variant=label,
                          EMOS_sample=emos_q["mvppout"])

    ###################################################################
    ## Phase 3: Blended Archimedean Copulas (Clayton, Frank, Gumbel) ##
    ##   Test all combinations of ens_window x blend_ratio           ##
    ###################################################################
    print(f"\n--- Phase 3: Blended Archimedean Copulas (testing window x ratio grid) ---", flush=True)
    blend_arch_methods = ["BlendClayton", "BlendFrank", "BlendGumbel"]

    for arch_method in blend_arch_methods:
        for bw in blend_ens_windows:
            for r in blend_ratios:
                label = f"i{bw}_r{int(r*100)}"
                mvpp_adjusted(method=arch_method, ens_window=bw,
                              blend_ratio=r, variant=label,
                              EMOS_sample=emos_q["mvppout"])

    ########################################################################
    ## Phase 4: Balanced Blend (i days historical, i days ensemble)      ##
    ##   Both observation and ensemble windows use the same size i       ##
    ########################################################################
    print(f"\n--- Phase 4: Balanced Blend (i hist x i ens x ratio grid) ---", flush=True)
    balanced_methods = ["BlendBalanced", "BlendBalancedClayton", "BlendBalancedFrank", "BlendBalancedGumbel"]
    balanced_windows = [3, 5, 7, 10, 15, 20, 30]
    balanced_ratios = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]

    for bal_method in balanced_methods:
        for bw in balanced_windows:
            for r in balanced_ratios:
                label = f"i{bw}_r{int(r*100)}"
                mvpp_adjusted(method=bal_method, ens_window=bw,
                              blend_ratio=r, variant=label,
                              EMOS_sample=emos_q["mvppout"])

    #####################
    ## Save the scores ##
    #####################
    score_dir = os.path.join(config["cobase_dir"], config["results_folder"], "Scores")
    os.makedirs(score_dir, exist_ok=True)

    savename = f"{file_name}_mout_{output_dim_standard}"

    score_path = os.path.join(score_dir, f"score_env_{savename}.pkl")
    print(f"In Postprocessing/Utilities/mvpp.py: saving scores to {score_path} ...", flush=True)
    with open(score_path, "wb") as f:
        pickle.dump(score_env, f)
    print("In Postprocessing/Utilities/mvpp.py: scores saved.", flush=True)

    ###########################
    ## Compute DM statistics ##
    ###########################
    print("In Postprocessing/Utilities/mvpp.py: computing DM scores...", flush=True)
    benchmarks = (
        config.get("dmcrps_bm", [])
        + config.get("dmmvsimssh_bm", [])
        + config.get("dmesvs_mvpp_bm", [])
        + config.get("dmesvs_parcop_bm", [])
    )
    compute_DM_scores(config, file_name=savename, benchmarks=benchmarks)
