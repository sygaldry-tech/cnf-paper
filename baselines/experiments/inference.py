"""Final energy estimate for a trained FermiNet wavefunction."""

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from vmc.utils.mcmc import metropolis_hastings


def _local_energies(wavefunction, energy_calculator, samples, batch_size):
    """E_loc over samples in fixed-size batches, pmapped over local devices."""
    num_devices = jax.local_device_count()
    if num_devices > 1 and batch_size % num_devices == 0:
        sharded = eqx.filter_pmap(
            lambda wf, x: energy_calculator(wf, x), in_axes=(None, 0)
        )

        def evaluate(batch):
            per_device = batch.shape[0] // num_devices
            out = sharded(
                wavefunction,
                batch.reshape(num_devices, per_device, *batch.shape[1:]),
            )
            return np.asarray(out).reshape(-1)
    else:
        def evaluate(batch):
            return np.asarray(energy_calculator(wavefunction, batch))

    values = []
    for start in range(0, samples.shape[0], batch_size):
        batch = samples[start:start + batch_size]
        if batch.shape[0] < batch_size:
            # Keep the batch shape fixed so XLA does not retrace on the tail.
            break
        values.append(evaluate(batch))
    return np.concatenate(values)


def run_inference_pass(wavefunction, energy_calculator, config, key, verbose=True):
    """Sample |psi|^2 with metropolis_hastings, then estimate the energy.

    Returns a dict with the energy, local energy variance, stderr, and
    sampling diagnostics.
    """
    batch_size = config["batch_size"]
    num_samples = batch_size * config.get("inference_num_batches", 100)
    min_burn_in = config.get("inference_min_burn_in", 100_000)

    n, dim = config["num_particles"], config["dim"]
    key, key_mcmc = jax.random.split(key)
    t_start = time.perf_counter()

    def log_prob(x):
        _, log_abs_psi = wavefunction.log_psi(x)
        return 2.0 * log_abs_psi

    if verbose:
        print(f"Sampling {num_samples:,} configurations with measured thinning")

    # Unset keys fall back to metropolis_hastings defaults.
    optional = {
        "rhat_threshold": config.get("inference_rhat_threshold"),
        "reliability_factor": config.get("inference_reliability_factor"),
        "num_chains_per_device": config.get("inference_chains_per_device"),
    }
    optional_kwargs = {k: v for k, v in optional.items() if v is not None}

    samples, info = metropolis_hastings(
        log_prob_fn=log_prob,
        initial_state=jnp.zeros((n, dim)),
        key=key_mcmc,
        num_samples=num_samples,
        step_size=config["mcmc_move_width"],
        min_burn_in=min_burn_in,
        init_spread=config["mcmc_init_width"],
        verbose=verbose,
        **optional_kwargs,
    )
    t_sampled = time.perf_counter()

    local_energies = _local_energies(
        wavefunction, energy_calculator, samples, batch_size
    )
    energy = float(np.mean(local_energies))
    variance = float(np.var(local_energies))
    # No autocorrelation correction, so a lower bound.
    stderr = float(np.sqrt(variance / local_energies.size))

    # Cross-check: much larger than stderr means the thinning left correlation.
    num_chunks = config.get("inference_num_batches", 100)
    chunk_means = np.asarray([
        c.mean() for c in np.array_split(local_energies, num_chunks)
    ])
    stderr_batch_means = float(
        np.sqrt(np.var(chunk_means, ddof=1) / num_chunks)
    )

    radii = np.linalg.norm(np.asarray(samples), axis=-1)
    result = {
        "inference_energy": energy,
        "inference_variance": variance,
        "inference_stderr": stderr,
        "inference_stderr_batch_means": stderr_batch_means,
        "inference_samples": int(local_energies.size),
        "inference_thinning": int(info.get("thinning", 1)),
        "inference_acceptance": float(info.get("acceptance_rate", float("nan"))),
        "inference_step_size": float(info.get("final_step_size", float("nan"))),
        "inference_min_burn_in": min_burn_in,
        "inference_max_radius": float(np.max(radii)),
        "inference_p99_radius": float(np.percentile(radii, 99)),
        "inference_sampling_time_s": t_sampled - t_start,
        "inference_time_s": time.perf_counter() - t_start,
    }
    if verbose:
        print(
            f"\nE = {energy:.6f} +/- {stderr:.2e}"
            f"   Var[E_loc] = {variance:.6e}   over {local_energies.size:,} samples"
        )
        print(
            f"thinning {result['inference_thinning']}"
            f"   acceptance {result['inference_acceptance']:.3f}"
            f"   step {result['inference_step_size']:.4f}"
            f"   p99 radius {result['inference_p99_radius']:.2f}"
        )
        print(
            f"batch-means stderr {stderr_batch_means:.2e}"
            f"   ratio to sqrt(Var/N) {stderr_batch_means / stderr:.2f}x"
            "   (near 1 means the thinning was sufficient)"
        )
    return result


def write_inference_text(path, result, base_energy=None, base_stderr=None):
    """inference_results.txt, mirroring the flow runner's format."""
    with open(path, "w") as f:
        if base_energy is not None:
            f.write(f"E_base:            {base_energy:.6f} +/- {base_stderr:.6e}\n")
        f.write(f"E_inference:       {result['inference_energy']:.6f}\n")
        f.write(f"E_loc_var:         {result['inference_variance']:.6e}\n")
        f.write(f"E_stderr:          {result['inference_stderr']:.6e}\n")
        f.write(f"E_stderr_batch:    {result['inference_stderr_batch_means']:.6e}\n")
        f.write(f"inference_samples: {result['inference_samples']}\n")
        f.write(f"thinning:          {result['inference_thinning']}\n")
        f.write(f"acceptance:        {result['inference_acceptance']:.4f}\n")
        f.write(f"step_size:         {result['inference_step_size']:.6f}\n")
        if base_energy is not None:
            f.write(
                f"E_base - E_inf:    "
                f"{base_energy - result['inference_energy']:.6f}\n"
            )
