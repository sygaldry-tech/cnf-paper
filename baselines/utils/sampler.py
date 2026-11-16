"""Persistent-walker Metropolis-Hastings sampling of |psi|^2, following the procedure of FermiNet's mcmc.py.

Walkers persist across training iterations and take mcmc_steps all-electron
Gaussian moves between parameter updates.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


def _mh_sweep_impl(
    wavefunction,
    walkers: Array,
    key: PRNGKeyArray,
    step_size: Array,
    num_steps: int,
) -> tuple[Array, Array]:
    """Advance every walker by num_steps all-electron Metropolis moves.

    Args:
        wavefunction: object exposing log_psi(x) -> (sign, log|psi|) for x [N, D]
        walkers: current positions [B, N, D]
        key: PRNG key
        step_size: Gaussian proposal width
        num_steps: moves per walker

    Returns:
        walkers: updated positions [B, N, D]
        acceptance: mean acceptance rate over all moves and walkers, scalar
    """
    def log_prob(x):
        _, log_abs_psi = wavefunction.log_psi(x)
        return 2.0 * log_abs_psi

    log_prob_batched = jax.vmap(log_prob)

    def body(carry, step_key):
        x, log_p = carry
        key_propose, key_accept = jax.random.split(step_key)

        proposal = x + step_size * jax.random.normal(key_propose, x.shape)
        log_p_proposal = log_prob_batched(proposal)

        log_u = jnp.log(jax.random.uniform(key_accept, log_p.shape))
        accept = log_u < (log_p_proposal - log_p)

        x = jnp.where(accept[:, None, None], proposal, x)
        log_p = jnp.where(accept, log_p_proposal, log_p)
        return (x, log_p), jnp.mean(accept)

    keys = jax.random.split(key, num_steps)
    (walkers, _), acceptances = jax.lax.scan(
        body, (walkers, log_prob_batched(walkers)), keys
    )
    return walkers, jnp.mean(acceptances)


# step_size is passed as an array so that adapting it does not trigger a recompile.
_mh_sweep_jit = eqx.filter_jit(_mh_sweep_impl)
_mh_sweep_pmap = eqx.filter_pmap(_mh_sweep_impl, in_axes=(None, 0, 0, None, None))


def mh_sweep(wavefunction, walkers: Array, key: PRNGKeyArray, step_size,
             num_steps: int) -> tuple[Array, Array]:
    """Advance every walker by num_steps moves, sharded over local devices.

    Returns walkers [B, N, D] and the mean acceptance over all devices.
    """
    step_size = jnp.asarray(step_size)
    num_devices = jax.local_device_count()
    if num_devices == 1:
        return _mh_sweep_jit(wavefunction, walkers, key, step_size, num_steps)

    batch = walkers.shape[0]
    if batch % num_devices != 0:
        raise ValueError(
            f"batch {batch} is not divisible by {num_devices} devices"
        )
    sharded = walkers.reshape(num_devices, batch // num_devices, *walkers.shape[1:])
    keys = jax.random.split(key, num_devices)

    sharded, acceptances = _mh_sweep_pmap(
        wavefunction, sharded, keys, step_size, num_steps
    )
    return sharded.reshape(batch, *walkers.shape[1:]), jnp.mean(acceptances)


def adapt_step_size(step_size: float, acceptance: float,
                    target_acceptance: float) -> float:
    """Multiplicative adaptation toward target_acceptance."""
    return step_size * (1.1 if acceptance > target_acceptance else 0.9)


def initialize_walkers(key: PRNGKeyArray, batch_size: int, num_particles: int,
                       dim: int, init_width: float) -> Array:
    """Draw starting positions [B, N, D] from a Gaussian about the trap center."""
    return init_width * jax.random.normal(key, (batch_size, num_particles, dim))


_ADAPT_CHUNK_SIZE = 100   # moves per adaptation chunk
_ADAPT_MAX_CHUNKS = 100   # safety cap


def burn_in(
    wavefunction,
    walkers: Array,
    key: PRNGKeyArray,
    step_size: float,
    num_steps: int,
    target_acceptance: float,
    adapt_chunk: int = _ADAPT_CHUNK_SIZE,
    max_chunks: int = _ADAPT_MAX_CHUNKS,
    verbose: bool = True,
) -> tuple[Array, float]:
    """Burn walkers in, adapting the step size until it stabilizes.

    Adapts per chunk of adapt_chunk moves until the adaptation direction has
    reversed twice (raising after max_chunks), then runs num_steps further moves.

    Returns the burnt-in walkers and the stabilized step size.
    """
    prev_step = float(step_size)
    prev_direction = None
    direction_changes = 0

    for adapt_idx in range(max_chunks):
        key, subkey = jax.random.split(key)
        walkers, acc = mh_sweep(wavefunction, walkers, subkey, step_size, adapt_chunk)
        acceptance = float(acc)
        step_size = adapt_step_size(step_size, acceptance, target_acceptance)

        new_step = float(step_size)
        direction = 1 if new_step > prev_step else -1
        if prev_direction is not None and direction != prev_direction:
            direction_changes += 1
        prev_direction = direction
        prev_step = new_step

        if verbose:
            print(f"  adapt {adapt_idx+1:2d}: acc={acceptance:.3f}  step={new_step:.4f}")
        if direction_changes >= 2:
            if verbose:
                print("  Step size stabilized.")
            break
    else:
        raise RuntimeError(
            f"Step-size adaptation exceeded {max_chunks} chunks without stabilizing. "
            f"Raise max_chunks or adjust mcmc_move_width."
        )

    key, subkey = jax.random.split(key)
    walkers, acc = mh_sweep(wavefunction, walkers, subkey, step_size, num_steps)
    if verbose:
        print(f"Burn-in done: acceptance {float(acc):.3f}, step size {step_size:.4f}")
    return walkers, step_size
