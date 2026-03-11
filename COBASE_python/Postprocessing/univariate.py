from Postprocessing.Utilities.load_data_util import load_data
from Postprocessing.Utilities.uvpp_util import compute_uvpp
from Postprocessing.Utilities.ensfc_util import transform_data
from Postprocessing.Utilities.sim_util import compute_sim_matrix


def preprocess_all(config, file_name, observation_columns, ensemble_regex):
    """Tie together: load data, UVPP, transform, similarity matrix."""
    # Load the csv data
    data = load_data(config, file_name)

    # Apply UVPP and save
    uvpp = compute_uvpp(
        config=config,
        data=data,
        group_name=file_name,
        observation_columns=observation_columns,
        ensemble_regex=ensemble_regex,
    )

    # Transform the data and save
    transformed_data = transform_data(config, data, file_name, observation_columns, ensemble_regex)

    # Compute similarity matrix
    compute_sim_matrix(config, data, file_name)
