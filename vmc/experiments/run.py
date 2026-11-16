"""Experiment runner entry point.

Edit EXPERIMENTS to select which models and particle numbers to run.
Each entry is (config_module, list_of_n_values, overrides_dict).
"""

import jax
jax.config.update("jax_enable_x64", True)

from vmc.experiments.configs import config_pair_deep_sets, config_deep_sets, config_ferminet_cnf
from vmc.experiments.configs import config_pair_deep_sets_gradient
from vmc.experiments.runner import run_experiment

N_VALUES = [2]  # CPU reproducibility check (REPRODUCING.md)

EXPERIMENTS = [
    # (config_deep_sets,              N_VALUES, {}),
    # (config_pair_deep_sets,         N_VALUES, {}),
    (config_pair_deep_sets_gradient, N_VALUES, {}),
    # (config_ferminet_cnf,           N_VALUES, {}),
]

if __name__ == "__main__":
    for entry in EXPERIMENTS:
        config_module, n_values = entry[0], entry[1]
        overrides = entry[2] if len(entry) > 2 else {}
        for n in n_values:
            config = config_module.get_config(n, **overrides)
            config["num_gpus"] = 1  # local runs are single-device, not multi-GPU
            run_experiment(config)
