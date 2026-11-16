"""FermiNet baseline entry point.

Edit N_VALUES and OVERRIDES, then run:

    python baselines/experiments/run_ferminet.py

Results go to results/{subdir}/{system_tag}/{model_tag}/, the same layout the
flow runs use.
"""

import jax
jax.config.update("jax_enable_x64", True)

from baselines.experiments.configs import config_ferminet
from baselines.experiments.runner_ferminet import run_ferminet_experiment

N_VALUES = [4]

OVERRIDES = {}

if __name__ == "__main__":
    for n in N_VALUES:
        config = config_ferminet.get_config(n, **OVERRIDES)
        config["num_gpus"] = 1  # local runs are single-device, not multi-GPU
        run_ferminet_experiment(config)
