# Hyperparameters shared across all models
SHARED = {
    # System
    "omega": 1.0,
    "interaction_strength": 1.0,
    # Training
    "num_iterations": 1000,
    "batch_size": 2**12,
    # Inverse-time lr decay: lr(t) = initial_lr / (1 + t / lr_t0).
    "initial_lr": 5e-2,
    "lr_t0": 25,

    "max_update_norm": 1.0,
    # SR if batch_size >= N_params, else MinSR. Both use a soft pseudo-inverse
    # with eigenvalue cutoff = pinv_rcutoff * lambda_max + pinv_acutoff.
    "pinv_rcutoff": 1e-6,
    "pinv_acutoff": 0.0,
    "verbose": False,
    "seed": 42,
    "save_every": 10,
    # MCMC (shared params; flow models also have mcmc_min_burnin in SHARED_FLOW)
    "mcmc_step_size": .5,
    "sample_chunk_size": 2**7,
    "kinetic_chunk_size": None,
    # Multi-GPU
    "num_gpus": 1,
    # Convergence
    "convergence_window": 100,
    "convergence_lower_tol": 0.01,
    "convergence_upper_tol": None,   # None: no upper bound
    "convergence_required_consecutive": 5,
    "convergence_num_subintervals": 1,      # >1: split window into N chunks, all must pass
    "convergence_energy_lower_tol": None,   # if set, overrides lower_tol for energy only
    "convergence_variance_lower_tol": None, # if set, overrides lower_tol for variance only
    "convergence_check_energy": True,       # False: converge on variance alone
    # Inference
    "run_inference": True,
    "inference_num_batches": 100,
    # Seed of the held-out base-sample caches read by inference_heldout.py;
    # must differ from seed.
    "heldout_seed": 99,
}

# Additional hyperparameters shared across all flow models (CNF + pregenerated base samples)
SHARED_FLOW = {
    # Base wavefunction: noninteracting Slater determinant (HO orbitals),
    # optionally wrapped in a Jastrow factor.
    "use_jastrow": True,
    "initial_b": .5,
    "jastrow_normalize": False,
    "jastrow_opt_batch_size": 2**12,
    "jastrow_opt_max_iterations": 10_000,
    "jastrow_convergence_threshold": 1e-3,
    "jastrow_num_norm_samples": 2**14,
    "jastrow_ess_refresh_threshold": 0.25,
    "jastrow_mcmc_refresh_burnin": 100_000,
    "final_layer_init_std": 1e-6,  # vector field ~0 at init, so the flow starts near identity
    # CNF solver
    "cnf_rtol": 1e-7,
    "cnf_atol": 1e-9,
    "cnf_max_steps": 64,
    # Local energy
    "use_augmented_dynamics": True,
    # Pregenerated base samples
    "num_pregenerated": 2**19,
    "mcmc_min_burnin": 100_000,
}
