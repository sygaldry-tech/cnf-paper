# Reproducing the paper's results

The script defaults run a reduced version of the paper's experiments: the
Jastrow-Slater PDSG flow at N = 2 on a local CPU, and every model at N = 4 on
Modal. The full runs are described at the end.

The data and results from the paper are available on [Zenodo](https://doi.org/10.5281/zenodo.23148849).

## Setup

Use a fresh clone and a dedicated Modal environment, so that no existing sample
caches, Jastrow parameters, or results are reused or overwritten:

```bash
uv sync
modal setup
modal environment create repro
export MODAL_ENVIRONMENT=repro   # keep set in every shell below
```

## Runs

```bash
uv run pytest

# Local CPU: Jastrow-Slater PDSG at N = 2
uv run python vmc/experiments/run.py

# Modal: CISD and HF references, flow models, FermiNet, then download
modal run modal/modal_reference.py
modal run modal/modal_run.py
modal run modal/modal_run_ferminet.py
modal run modal/modal_infer_ferminet.py
uv run python modal/modal_get_results.py

# Modal: flow energies on held-out samples (downloads its own results)
modal run modal/modal_inference_heldout.py

# Figures
uv run python vmc/experiments/compare_models.py
uv run python vmc/experiments/energy_vs_n.py
```

Each run writes its final energy and standard error to its directory under
`results/harmonic_3d/`: `inference_heldout_aug.txt` for flows,
`inference_results.txt` for FermiNet. `energy_vs_n.py` writes the
N = 4 section of Figure 9 to `results/harmonic_3d/energy_comp/`.

The exact N = 2 energy is 4.515077. The paper's N = 4 energies:

| Model | E |
|---|---|
| Jastrow-Slater PDSG | 12.015103 +/- 0.000014 |
| FermiNet | 12.015127 +/- 0.000016 |
| PDSG | 12.015195 +/- 0.000056 |
| FVF | 12.015329 +/- 0.000082 |
| PDS | 12.015474 +/- 0.000114 |
| DS | 12.026072 +/- 0.000414 |

## Full runs

Each script keeps the paper's settings as commented lines next to the default:

- `N_GPU_PAIRS` in `modal/modal_run.py`, `modal/modal_run_ferminet.py`, and
  `modal/modal_infer_ferminet.py`
- `SYSTEMS` in `modal/modal_inference_heldout.py`
- `REFERENCE_ITEMS` in `modal/modal_reference.py`

The figure scripts already cover every system size in the paper. Figures 4 and 6
and the GPU scaling figures depend on hardware; `modal/modal_aug_benchmark.py`
and `modal/modal_scaling.py` run those experiments on Modal (the paper's scaling
results were measured on NERSC Perlmutter, up to 128 GPUs).
