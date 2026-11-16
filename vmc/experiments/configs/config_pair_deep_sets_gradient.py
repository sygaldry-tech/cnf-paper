from vmc.experiments.configs.config_shared import SHARED, SHARED_FLOW


def get_config(n, dim=3, **overrides):
    cfg = {
        **SHARED,
        **SHARED_FLOW,
        "model_name": "pair_deep_sets_gradient_cnf",
        "network": "pair_deep_sets_gradient",
        "num_particles": n,
        "dim": dim,
        # Network
        "hidden_dim": 32,
        "num_hidden_layers": 3,
        "pair_hidden_dim": 16,
        "pair_num_hidden_layers": 3,
        "output_num_hidden_layers": 1,   # readout depth; 0 = linear readout (no aggregate mixing)
        "final_layer_init_std": 1e-6,
    }
    cfg.update(overrides)
    cfg["arch_tag"] = (
        f"hd{cfg['hidden_dim']}_nl{cfg['num_hidden_layers']}"
        f"_phd{cfg['pair_hidden_dim']}_pnl{cfg['pair_num_hidden_layers']}"
        f"_onl{cfg['output_num_hidden_layers']}"
    )
    return cfg
