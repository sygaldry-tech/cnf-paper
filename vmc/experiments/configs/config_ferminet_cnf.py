from vmc.experiments.configs.config_shared import SHARED, SHARED_FLOW


def get_config(n, dim=3, **overrides):
    cfg = {
        **SHARED,
        **SHARED_FLOW,
        "model_name": "ferminet_vf_cnf",
        "network": "ferminet_vf",
        "num_particles": n,
        "dim": dim,
        # Network
        "num_layers": 4,
        "hidden_dim_one": 32,
        "hidden_dim_two": 16,
        "final_layer_init_std": 1e-6,
    }
    if n >= 20 and cfg["sample_chunk_size"] > 2**7:
        cfg["sample_chunk_size"] = 2**7
    cfg.update(overrides)
    cfg["arch_tag"] = f"hd1_{cfg['hidden_dim_one']}_hd2_{cfg['hidden_dim_two']}_nl{cfg['num_layers']}"
    return cfg
