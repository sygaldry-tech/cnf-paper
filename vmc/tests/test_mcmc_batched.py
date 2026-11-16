"""Tests for batched MCMC implementation."""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from vmc.utils import metropolis_hastings


def test_batched_mcmc_gaussian_2d():
    """Batched MCMC samples a 2D standard normal with the right mean and std."""
    def log_prob(x):
        return -0.5 * jnp.sum(x**2)

    initial = jnp.array([5.0, 5.0])  # far from the mode
    key = jax.random.PRNGKey(42)
    num_samples = 50_000

    samples_array = np.zeros((num_samples, 2), dtype='float64')

    _, info = metropolis_hastings(
        log_prob_fn=log_prob,
        initial_state=initial,
        key=key,
        num_samples=num_samples,
        samples_array=samples_array,
        step_size=2.0,
        min_burn_in=0,
        run_pilot=False,
        thinning=1,
    )

    assert 0.2 < info['sampling_acceptance'] < 0.8, \
        f"Acceptance rate {info['sampling_acceptance']:.3f} outside reasonable range"

    mean = np.mean(samples_array, axis=0)
    std = np.std(samples_array, axis=0)

    assert np.allclose(mean, 0.0, atol=0.15), \
        f"Mean {mean} not close to [0, 0]"

    assert np.allclose(std, 1.0, atol=0.15), \
        f"Std {std} not close to [1, 1]"


def test_batched_mcmc_thinning_reduces_autocorrelation():
    """The thinning argument reduces the lag-1 autocorrelation of each chain.

    Consecutive rows of samples_array are different chains at the same step,
    so every total_chains-th row is one chain's trajectory.
    """
    from vmc.utils.mcmc import _NUM_CHAINS

    def log_prob(x):
        return -0.5 * jnp.sum(x**2)

    def _lag1_autocorr(x):
        x = x - np.mean(x)
        return float(np.sum(x[:-1] * x[1:]) / np.sum(x**2))

    total_chains = len(jax.local_devices()) * _NUM_CHAINS

    def chain0(thinning, per_chain_samples):
        samples_array = np.zeros((total_chains * per_chain_samples, 2), dtype='float64')
        metropolis_hastings(
            log_prob_fn=log_prob,
            initial_state=jnp.zeros(2),
            key=jax.random.PRNGKey(0),
            num_samples=samples_array.shape[0],
            samples_array=samples_array,
            step_size=0.3,  # small relative to the target width, so the chain mixes slowly
            min_burn_in=200,
            adapt_step_size=False,
            run_pilot=False,
            thinning=thinning,
        )
        return samples_array[0::total_chains, 0]

    autocorr_raw = abs(_lag1_autocorr(chain0(thinning=1, per_chain_samples=3000)))
    autocorr_thinned = abs(_lag1_autocorr(chain0(thinning=30, per_chain_samples=300)))

    assert autocorr_raw > 0.1, (
        f"Expected the raw per-chain trajectory to show meaningful lag-1 "
        f"autocorrelation as a baseline (got {autocorr_raw:.4f}); the comparison "
        f"below would be meaningless without it"
    )
    assert autocorr_thinned < 0.5 * autocorr_raw, (
        f"thinning=30 should reduce autocorrelation: "
        f"raw={autocorr_raw:.4f}, thinned={autocorr_thinned:.4f}"
    )


def test_batched_mcmc_resume_from_offset():
    """A second run with samples_offset fills the rest of the array with valid samples."""
    def log_prob(x):
        return -0.5 * jnp.sum(x**2)

    initial = jnp.zeros(1)
    key = jax.random.PRNGKey(999)

    total_samples = 2000
    samples_array = np.zeros((total_samples, 1), dtype='float64')

    key1, key2 = jax.random.split(key)
    _, info1 = metropolis_hastings(
        log_prob_fn=log_prob,
        initial_state=initial,
        key=key1,
        num_samples=1000,
        samples_array=samples_array,
        samples_offset=0,
        step_size=1.0,
        min_burn_in=0,
        run_pilot=False,
        thinning=1,
    )

    last_state = jnp.array(samples_array[999])

    _, info2 = metropolis_hastings(
        log_prob_fn=log_prob,
        initial_state=last_state,
        key=key2,
        num_samples=1000,
        samples_array=samples_array,
        samples_offset=1000,
        step_size=1.0,
        min_burn_in=0,
        thinning=1,
    )

    assert not np.allclose(samples_array[1000:], 0.0), \
        "Second half of samples_array was not filled"

    # The resumed half alone must match the target's mean and std.
    mean_second = np.mean(samples_array[1000:])
    std_second = np.std(samples_array[1000:])
    assert abs(mean_second) < 0.3, f"Resumed half mean {mean_second:.4f} too far from 0"
    assert abs(std_second - 1.0) < 0.3, f"Resumed half std {std_second:.4f} too far from 1"

    mean = np.mean(samples_array)
    assert np.abs(mean) < 0.2, f"Mean {mean} too far from 0"
