import os
import sys
import warnings
import time as _time
import yaml
from Postprocessing.univariate import preprocess_all
from Postprocessing.multivariate import run_multivariate

def main():
    

    # Load config
    config_path = os.path.join(os.path.dirname(__file__), "config.yml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)["default"]

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    pipeline_start = _time.time()
    print(f"COBASE started", flush=True)

    # Univariate Postprocessing
    print(f"\nUnivariate Post-Processing", flush=True)
    t0 = _time.time()
    
    preprocess_all(
        config=config,
        file_name="Mock_data",
        observation_columns=["obs"],
        ensemble_regex=["^M_"],
    )
    print(f"UVPP completed in {_time.time()-t0:.1f}s", flush=True)

    # 3. Multivariate PostProcessing + DM statistics
    print(f"\nMultivariate Post-Processing", flush=True)
    t0 = _time.time()
    
    run_multivariate(config)
    print(f"MVPP completed in {_time.time()-t0:.1f}s", flush=True)

    # 4. Creating plots
    print(f"\nCreating Plots", flush=True)
    t0 = _time.time()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from importlib import import_module
    plots_mod = import_module("Creating Plots.create_plots_paper_selection")
    plots_mod.create_all_plots(config)
    print(f"Plots completed in {_time.time()-t0:.1f}s", flush=True)

    print(f"\nCOBASE finished in {(_time.time()-pipeline_start)/60:.1f} minutes ===", flush=True)


if __name__ == "__main__":
    main()
