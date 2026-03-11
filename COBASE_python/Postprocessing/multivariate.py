from Postprocessing.Utilities.mvpp import postprocess_all


def run_multivariate(config):
    """Run multivariate post-processing on Mock data."""
    postprocess_all(
        config=config,
        file_name="Mock_data",
        observation_columns=["obs"],
        ensemble_regex=["^M_"],
        output_dim_standard=10,
    )
