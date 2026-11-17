# Equivariant Continuous Normalizing Flows with Offline Sampling for Fermionic Ground State Estimation

Code for the paper [Equivariant Continuous Normalizing Flows with Offline Sampling for Fermionic Ground State Estimation](https://arxiv.org/abs/2607.18486).

The data and results from the paper are available on [Zenodo](https://doi.org/10.5281/zenodo.23148849).

## Overview

A continuous normalizing flow (CNF) framework for fermionic variational Monte Carlo (VMC). A fixed antisymmetric base wavefunction is transformed through a permutation-equivariant neural ODE. Markov chain Monte Carlo (MCMC) is run once, offline, on the fixed base; pushing the cached base samples through the flow then gives exact, independent samples from the flow's Born distribution at every training iteration.

The system studied is harmonically trapped spinless electrons in three dimensions with Coulomb interactions, for N = 2 to N = 35 particles, with GPU scaling measured up to N = 48. The code supports four permutation-equivariant vector field architectures: Deep Sets (DS), Pairwise Deep Sets (PDS), Pairwise Deep Sets Gradient (PDSG), and FermiNet Vector Fields (FVF), with optional Jastrow-Slater base wavefunctions. A FermiNet wavefunction is included in `baselines/` for comparison. Kinetic energy is computed via an augmented dynamics formulation that co-evolves all required derivative quantities within the ODE solve, avoiding differentiation through the ODE trajectory. Training uses data-parallel Minimum-Step Stochastic Reconfiguration (MinSR) across multiple GPUs.

## Method

The flow wavefunction ansatz is:

$$
\psi_{\text{flow}}(x) = \psi_{\text{base}}(f^{-1}(x)) \left| \det \left( \frac{d f^{-1}}{dx} \right) \right|^{1/2}
$$

where $f$ is a CNF parameterized by a permutation-equivariant network. Antisymmetry is guaranteed by construction: any antisymmetric base wavefunction combined with a permutation-equivariant vector field yields an antisymmetric flow wavefunction. Training uses MinSR, which computes the natural gradient in sample space rather than parameter space; the runner falls back to standard SR when the batch is at least as large as the parameter count.

## Models

| Model | Description |
|---|---|
| DS | CNF with Deep Sets vector field; permutation-equivariant, $O(N)$ MLP evaluations |
| PDS | CNF with Pairwise Deep Sets vector field; adds a dedicated pairwise stream, $O(N^2)$ MLP evaluations |
| PDSG | CNF with a gradient vector field $v = \nabla \phi$ from a permutation-invariant scalar $\phi$ (with a pairwise term); $\text{div}(v) = \Delta \phi$ computed in one forward-Laplacian pass |
| FVF | CNF with FermiNet Vector Field; multi-layer one- and two-electron streams adapted as a vector field |

All flow models support a Jastrow-Slater base wavefunction (`use_jastrow=True`), which encodes basic pairwise correlations in the base and improves converged accuracy.

The `baselines/` package holds a FermiNet wavefunction for the same system, to compare against. It writes results in the same layout as the flow runs, so the comparison scripts read both.

## Code Organization

```
vmc/                      # Main Python package
    models/               # Neural network architectures (DeepSets, PairwiseDeepSets, PairwiseDeepSetsGradient, FermiNet vector field, CNF)
    wavefunctions/        # Wavefunction classes (Slater, Jastrow-Slater, FlowWavefunction)
    energy/               # Kinetic and potential energy, LocalEnergy (standard and augmented dynamics)
    optimization/         # SR and MinSR (auto-selected); gradient utilities
    pyscf_interface/      # Harmonic-trap HF, CISD, CCSD(T), and FCI reference energies
    utils/                # MCMC sampling, pregenerated sample cache, plotting
    tests/                # Test suite (uv run pytest)
    experiments/
        configs/          # Per-model config dicts (get_config(n, **overrides))
        runner.py         # Shared training loop (run_experiment)
        inference_heldout.py # Final flow energies on held-out base samples
        run.py            # Local entry point
        compare_models.py    # Comparison plots across models (CISD reference line)
        energy_vs_n.py       # Converged energy vs N, relative to CISD
        visualize_flow_1d.py # 1D flow visualization

baselines/                # FermiNet baseline; depends on vmc/
    models/               # FermiNet layers and orbital envelopes
    wavefunctions/        # FermiNetWavefunction
    utils/                # Persistent-walker MCMC sampler
    experiments/          # Config, pretraining, inference, runner, local entry point
    tests/                # Baseline tests

modal/                    # Scripts for remote training via Modal
    modal_generate_sample_cache.py      # Time base sample cache generation on GPUs
    modal_generate_sample_cache_cpu.py  # Generate base sample caches on CPUs
    modal_run.py                        # Remote training dispatch (Modal, A100s)
    modal_run_ferminet.py               # Remote training dispatch for the baseline
    modal_infer_ferminet.py             # Final energy measurement for trained baseline runs
    modal_inference_heldout.py          # Final energy measurement for trained flow runs, on held-out samples
    modal_get_results.py                # Download results from Modal volume
    modal_aug_benchmark.py              # Per-iteration cost benchmark (aug / standard)
    modal_scaling.py                    # GPU weak/strong scaling benchmark
    modal_reference.py                  # HF/CISD/CCSD(T)/FCI reference energy sweep

precomputation/           # Generated locally before training (not tracked in version control)
    pregenerated_samples/     # Cached MCMC samples from base wavefunctions (.dat + .meta);
                              # *_heldout caches are used only for final flow energies
    jastrow_solutions/        # Cached Jastrow factor parameters (.pkl)
    reference/                # Cached reference energies (.pkl)
    ferminet_pretrained/      # Cached pretrained FermiNet orbitals (.eqx + .meta)

results/                  # Training outputs (not tracked in version control)
    {subdir}/{system_tag}/
        {model_tag}/          # Checkpoint (.pkl), model weights (.eqx), convergence plot (.pdf)
                              # Baseline runs also write model_best.eqx, the lowest-variance
                              # wavefunction in the final convergence window
```

## Configuration

Training hyperparameters are defined in `vmc/experiments/configs/`. Shared parameters (system, optimizer, convergence, MCMC, multi-GPU) are in `config_shared.py`. Each model has its own config file with architecture-specific defaults:

- `config_deep_sets.py` - DS
- `config_pair_deep_sets.py` - PDS
- `config_pair_deep_sets_gradient.py` - PDSG
- `config_ferminet_cnf.py` - FVF

The baseline's config is `baselines/experiments/configs/config_ferminet.py`.

Each config file exposes a `get_config(n, **overrides)` function; any key from `config_shared.py` can be overridden by passing it as a keyword argument, as is done in the `EXPERIMENTS` lists of the Modal scripts.

## Dependencies

Managed via `pyproject.toml` / `uv.lock`. Key dependencies: JAX, Equinox, Diffrax, Folx, BlackJAX (MCMC diagnostics), and PySCF (reference energies).

```bash
pip install uv
uv sync
```

For remote runs via Modal, a Modal account and CLI setup is also required:

```bash
modal setup
```

The CUDA-enabled JAX build (`jax[cuda12]==0.9.1`) is installed automatically inside the Modal container image and does not need to be installed locally.

## Workflows

To check the paper's results on a reduced scale (tests, a local N = 2 run, and every model at N = 4 on Modal), see [REPRODUCING.md](REPRODUCING.md).

### Workflow 0: Local Run (small scale)

For testing or small particle counts on a local CPU/GPU, edit `N_VALUES` and `EXPERIMENTS` in `vmc/experiments/run.py`, then:

```bash
python vmc/experiments/run.py
```

This runs training locally with no Modal dependency. It forces `num_gpus=1` regardless of the config, so it is not suitable for multi-GPU experiments or the system sizes used in the paper.

### Workflow 1: Training and Analysis

Runs model training on Modal and produces comparison plots locally.

1. Edit `REFERENCE_ITEMS` in `modal/modal_reference.py`, then compute the reference energies (downloaded to `precomputation/reference/` on completion):
```bash
modal run modal/modal_reference.py
```

2. Edit `EXPERIMENTS` and `N_GPU_PAIRS` in `modal/modal_run.py`, then launch training. The base sample caches are generated locally and uploaded before the jobs start.
```bash
modal run modal/modal_run.py
python modal/modal_get_results.py
```

3. Measure the flows' final energies on held-out base samples. Edit `SYSTEMS` in `modal/modal_inference_heldout.py`, then:
```bash
modal run modal/modal_inference_heldout.py
```

4. Edit the `n_gpu_pairs` list at the top of each analysis script, then generate plots locally:
```bash
python vmc/experiments/compare_models.py
python vmc/experiments/energy_vs_n.py
```

Results are saved to `results/{subdir}/{system_tag}/{model_tag}/` and include a checkpoint (energies, variances, timing), saved model weights (`.eqx`), and a convergence plot.

To train the FermiNet baseline, edit `N_GPU_PAIRS` in `modal/modal_run_ferminet.py` and run it the same way; it needs no sample cache. Its final energies are measured separately, by `modal/modal_infer_ferminet.py`. Its results land in the same tree, so step 4 picks them up.

### Workflow 2: Benchmarking

Runs the augmented dynamics and GPU scaling benchmarks independently of model training.

1. Edit `N_VALUES` in `modal/modal_aug_benchmark.py` to set which particle counts to benchmark for each kinetic energy mode (`aug`, `std_parallel`, `std_seq`), then run:
```bash
modal run modal/modal_aug_benchmark.py
python modal/modal_get_results.py
```

2. Edit `N_GPU_SCALING` in `modal/modal_scaling.py` to set which `(N, num_gpus)` combinations to time (structured as a dict mapping N to a list of GPU counts), then run:
```bash
modal run modal/modal_scaling.py
python modal/modal_get_results.py
```

The strong and weak scaling results in the paper were measured on NERSC Perlmutter with a cluster-specific launch script that is not included here. `modal_scaling.py` runs the same experiment on Modal, up to 32 GPUs.

## Citation

If you use this code, please cite:

```bibtex
@misc{cochran2026equivariant,
  title         = {Equivariant Continuous Normalizing Flows with Offline Sampling for Fermionic Ground State Estimation},
  author        = {Cochran, Sam and Larsen, James B. and Stokes, James and Wray, Andrew and Keiser, Michael J. and Rigetti, Chad and Veerapaneni, Shravan},
  year          = {2026},
  eprint        = {2607.18486},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2607.18486}
}
```

Citation metadata is also in [CITATION.cff](CITATION.cff).

## License

This code is released under the MIT License. See [LICENSE](LICENSE).
The license of every third-party dependency is reproduced in full in
[licenses/](licenses/), indexed by [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).
