"""FermiNet baseline configuration: SHARED plus architecture, pretraining, and sampling keys.

model_name is `ferminet_wf` so a `ferminet*` directory glob does not also match
`ferminet_vf_cnf`.
"""

from vmc.experiments.configs.config_shared import SHARED


def get_config(n, dim=3, **overrides):
    omega = overrides.get("omega", SHARED["omega"])
    cfg = {
        **SHARED,
        "model_type": "ferminet",
        "model_name": "ferminet_wf",
        "use_augmented_dynamics": False,  # not a flow; keeps the checkpoint suffix empty
        "num_iterations": 5000,           # cap; runs stop on the convergence criterion
        "num_particles": n,
        "dim": dim,
        # Published FermiNet sizes.
        "ferminet_num_layers": 4,
        "ferminet_hidden_dim_one": 256,
        "ferminet_hidden_dim_two": 32,
        "ferminet_num_determinants": 16,
        "omega": omega,                   # initial envelope scale
        "convergence_check_energy": True,
        # Pretraining against the Slater determinant.
        "pretrain_iterations": 5000,      # cap; stopped by check_convergence on the loss
        "pretrain_lr": 1e-3,              # Adam
        "pretrain_mcmc_steps": 1,
        # Training MCMC: one persistent walker per batch sample.
        "mcmc_steps": 30,                 # moves between updates
        "mcmc_burn_in": 100,              # moves after the width stabilizes
        "mcmc_move_width": 1.4 / (n * dim) ** 0.5,  # initial; adapted during burn-in
        "mcmc_init_width": 1.0,           # spread of the initial walker positions
        "mcmc_adapt_frequency": 100,      # iterations between width adaptations
        "mcmc_target_acceptance": 0.5,
        # Inference MCMC (vmc/utils/mcmc.py).
        "inference_min_burn_in": 100_000,  # floor; R-hat decides when burn-in ends
        # Bounded by pilot ESS memory: 13 GiB per device at 2048 chains, N = 35.
        "inference_chains_per_device": 32,
    }
    cfg.update(overrides)
    cfg["arch_tag"] = (
        f"hd1_{cfg['ferminet_hidden_dim_one']}_hd2_{cfg['ferminet_hidden_dim_two']}"
        f"_nl{cfg['ferminet_num_layers']}_det{cfg['ferminet_num_determinants']}"
    )
    return cfg
