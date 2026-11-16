"""Metropolis-Hastings sampling with parallel chains across devices.

All-particle isotropic Gaussian proposals, step-size adaptation and R-hat
checks during burn-in, and thinning set from a pilot ESS estimate (diagnostics
from blackjax).
"""

import os
import json
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import blackjax.diagnostics as bj_diag
from tqdm import tqdm
from typing import Callable, Optional, Tuple
from jaxtyping import Array, PRNGKeyArray


# Burn-in
_NUM_CHAINS                = 16 # chains per device; total = _NUM_CHAINS * num_devices
_BURNIN_ADAPT_CHUNK_SIZE   = 1000   # fixed chunk size for step-size adaptation phase
_BURNIN_ADAPT_MAX_CHUNKS   = 100    # safety cap on adaptation chunks
_BURNIN_CHUNK_SIZE         = 10_000 # fixed chunk size for R-hat phase
_BURNIN_SUBSAMPLE          = 1000   # positions per chain kept from each chunk for accumulated R-hat
_RHAT_THRESHOLD            = 1.01
_REQUIRED_CONSECUTIVE      = 1
_MAX_BURNIN_CHUNKS         = 100

# Pilot
_PILOT_CHUNK_SIZE     = 10_000  # must equal _BURNIN_CHUNK_SIZE or pilot will trigger a JIT retrace
_RELIABILITY_FACTOR   = 50
_MAX_PILOT_CHUNKS     = 100     # hard cap; raises RuntimeError if exceeded
_MAX_PILOT_ESS_STEPS  = 4096    # cap FFT size to avoid cuFFT OOM when the autocorrelation time is large


# Core runners

def make_mcmc_runners(log_prob_fn_wf: Callable):
    """Create eqx.filter_pmap runners, reusable across metropolis_hastings calls via `runners` and `wf`.

    Args:
        log_prob_fn_wf: (wf, x) -> scalar

    Returns:
        (run_chunk, run_chunk_adapt, run_init_log_probs)
    """

    def _run_device_chunk(wf, positions, log_probs, chunk_keys, step_size):
        def one_step(carry, key):
            pos, lp = carry
            keys = jax.random.split(key, pos.shape[0])

            def mh_step(p, l, k):
                k_prop, k_acc = jax.random.split(k)
                proposal = p + step_size * jax.random.normal(k_prop, shape=p.shape)
                prop_lp  = log_prob_fn_wf(wf, proposal)
                accept   = jnp.log(jax.random.uniform(k_acc)) < prop_lp - l
                return (jnp.where(accept, proposal, p),
                        jnp.where(accept, prop_lp, l),
                        accept)

            new_pos, new_lp, accepted = jax.vmap(mh_step)(pos, lp, keys)
            return (new_pos, new_lp), (new_pos, accepted)

        (final_pos, final_lp), (all_pos, all_acc) = jax.lax.scan(
            one_step, (positions, log_probs), chunk_keys
        )
        return (final_pos, final_lp), all_pos, all_acc

    def _run_device_chunk_adapt(wf, positions, log_probs, chunk_keys, step_size):
        def one_step(carry, key):
            pos, lp = carry
            keys = jax.random.split(key, pos.shape[0])

            def mh_step(p, l, k):
                k_prop, k_acc = jax.random.split(k)
                proposal = p + step_size * jax.random.normal(k_prop, shape=p.shape)
                prop_lp  = log_prob_fn_wf(wf, proposal)
                accept   = jnp.log(jax.random.uniform(k_acc)) < prop_lp - l
                return (jnp.where(accept, proposal, p),
                        jnp.where(accept, prop_lp, l),
                        accept)

            new_pos, new_lp, accepted = jax.vmap(mh_step)(pos, lp, keys)
            return (new_pos, new_lp), accepted

        (final_pos, final_lp), all_acc = jax.lax.scan(
            one_step, (positions, log_probs), chunk_keys
        )
        return (final_pos, final_lp), all_acc

    def _run_init_log_probs(wf, positions):
        # positions: [num_chains_per_device, *state_shape]
        return jax.vmap(lambda x: log_prob_fn_wf(wf, x))(positions)

    # wf broadcast to all devices (in_axes=None); positions/keys sharded (0); step_size broadcast
    run_chunk       = eqx.filter_pmap(_run_device_chunk,       in_axes=(None, 0, 0, 0, None))
    run_chunk_adapt = eqx.filter_pmap(_run_device_chunk_adapt, in_axes=(None, 0, 0, 0, None))
    run_init_lp     = eqx.filter_pmap(_run_init_log_probs,     in_axes=(None, 0))

    return run_chunk, run_chunk_adapt, run_init_lp


def _split_keys(key: PRNGKeyArray, num_devices: int, chunk_size: int):
    """Split key into per-device chunk keys of shape [num_devices, chunk_size, 2]."""
    key, sk      = jax.random.split(key)
    device_keys  = jax.random.split(sk, num_devices)                              # [num_devices, 2]
    chunk_keys   = jax.vmap(lambda k: jax.random.split(k, chunk_size))(device_keys)  # [num_devices, chunk_size, 2]
    return key, chunk_keys


# Main sampler

def metropolis_hastings(
    log_prob_fn: Callable[[Array], float],
    initial_state: Array,
    key: PRNGKeyArray,
    num_samples: int,
    samples_array: Optional[np.ndarray] = None,
    samples_offset: int = 0,
    step_size: float = 0.5,
    min_burn_in: int = 100_000,
    thinning: int = 1,
    run_pilot: bool = True,
    target_acceptance: float = 0.234,
    adapt_step_size: bool = True,
    on_thinning_determined: Optional[Callable[[int], None]] = None,
    init_spread: float = 1.0,
    wf=None,
    runners=None,
    on_checkpoint: Optional[Callable[[int, np.ndarray, float], None]] = None,
    checkpoint_every: int = 0,
    rhat_threshold: float = _RHAT_THRESHOLD,
    reliability_factor: float = _RELIABILITY_FACTOR,
    num_chains_per_device: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[Optional[Array], dict]:
    """Metropolis-Hastings MCMC sampling with parallel chains across devices.

    Uses eqx.filter_pmap over devices and jax.vmap over num_chains_per_device chains
    per device. Total chains = num_chains_per_device * num_devices (auto-detected via
    jax.local_devices()).

    Three phases:
      1. Burn-in: parallel chains on all devices; adapts step_size each chunk;
                    checks R-hat until below _RHAT_THRESHOLD for _REQUIRED_CONSECUTIVE chunks.
      2. Pilot: parallel chains; estimates the autocorrelation time via ESS across all
                    chains; sets thinning.
      3. Sampling: parallel chains with thinning applied.

    Args:
        log_prob_fn: log p(x) [*shape] -> scalar (used when runners=None)
        initial_state: starting position [*shape]
        key: JAX PRNG key
        num_samples: number of thinned samples to collect
        samples_array: optional pre-allocated array (e.g. memmap); written in-place
        samples_offset: starting index into samples_array (for resuming)
        step_size: initial proposal std
        min_burn_in: minimum total burn-in steps (across all chains) before R-hat is checked
        thinning: thinning factor when run_pilot=False
        run_pilot: if True, estimate the autocorrelation time and set thinning adaptively
        target_acceptance: target MH acceptance rate for step-size adaptation
        adapt_step_size: adapt step size during burn-in
        on_thinning_determined: callback(thinning_value) called when pilot completes
        init_spread: std of Gaussian used to spread initial positions around initial_state
        wf: equinox wavefunction; required when runners is provided
        runners: precompiled (run_chunk, run_chunk_adapt, run_init_log_probs) from
            make_mcmc_runners(); pass this in when calling repeatedly, e.g. across
            training iterations
        on_checkpoint: callback(num_written, final_position, final_step_size) invoked during
            the sampling phase every checkpoint_every thinned samples, so a caller writing
            samples_array in place can persist partial progress (flush + metadata +
            commit). Burn-in/pilot/compilation happen once, before this.
        checkpoint_every: thinned samples between on_checkpoint calls (0 disables checkpointing)
        rhat_threshold: max R-hat for burn-in convergence (default _RHAT_THRESHOLD)
        reliability_factor: pilot length required as a multiple of the measured
            autocorrelation time (default _RELIABILITY_FACTOR)
        num_chains_per_device: chains vmapped on each device (None: _NUM_CHAINS)
        verbose: print burn-in/pilot/sampling progress and show the sampling-phase progress bar

    Returns:
        samples: JAX array [num_samples, *shape] or None if samples_array provided
        info: dict with acceptance_rate, final_step_size, burn_in_acceptance,
            sampling_acceptance, num_steps, thinning, final_position,
            tau_raw (if run_pilot=True)
    """
    if num_chains_per_device is None:
        num_chains_per_device = _NUM_CHAINS
    num_devices  = len(jax.local_devices())
    total_chains = num_devices * num_chains_per_device
    state_shape  = initial_state.shape
    tau_raw      = None
    step_size    = jnp.asarray(step_size)

    return_samples = samples_array is None
    if return_samples:
        samples_array = np.zeros((num_samples, *state_shape), dtype=np.float64)

    # Initialise chains
    key, sk = jax.random.split(key)
    init_positions = (
        jnp.array(initial_state)[None, None]
        + init_spread * jax.random.normal(sk, shape=(num_devices, num_chains_per_device, *state_shape))
    )  # [num_devices, num_chains_per_device, *state_shape]

    # If no precompiled runners provided, build one-shot runners from the bound log_prob_fn.
    # wf=None is used as a dummy (eqx.filter_pmap treats it as an empty pytree).
    if runners is None:
        runners = make_mcmc_runners(lambda _, x: log_prob_fn(x))
        wf = None

    _run_chunk, _run_chunk_adapt, _run_init_lp = runners
    _call_chunk       = lambda pos, lp, ck, ss: _run_chunk(wf, pos, lp, ck, ss)
    _call_chunk_adapt = lambda pos, lp, ck, ss: _run_chunk_adapt(wf, pos, lp, ck, ss)
    chain_log_probs   = _run_init_lp(wf, init_positions)

    # Phase 1: Burn-in
    total_burnin_steps    = 0
    total_burnin_accepted = 0
    burn_in_acceptance    = 0.0
    consec   = 0
    max_rhat = float('inf')

    # Phase 1a: step-size adaptation (fixed small chunk size, so only 1 JIT compile)
    # Run until step size changes direction twice (oscillating, so stabilized), or max chunks.
    # Skipped when adapt_step_size=False; Phase 1b then burns in at the given step size.
    if adapt_step_size:
        if verbose:
            print(f"Burn-in: {total_chains} chains ({num_devices} devices x {num_chains_per_device}), adapting step size ...")
        prev_step         = float(step_size)
        prev_direction    = None
        direction_changes = 0
        for adapt_idx in range(_BURNIN_ADAPT_MAX_CHUNKS):
            key, chunk_keys = _split_keys(key, num_devices, _BURNIN_ADAPT_CHUNK_SIZE)
            (init_positions, chain_log_probs), accepted = _call_chunk_adapt(
                init_positions, chain_log_probs, chunk_keys, step_size
            )
            # accepted: [num_devices, _BURNIN_ADAPT_CHUNK_SIZE, num_chains_per_device]
            steps_this_chunk       = total_chains * _BURNIN_ADAPT_CHUNK_SIZE
            chunk_acc              = float(jnp.mean(accepted))
            total_burnin_steps    += steps_this_chunk
            total_burnin_accepted += int(jnp.sum(accepted))
            step_size = step_size * (1.1 if chunk_acc > target_acceptance else 0.9)

            new_step  = float(step_size)
            direction = 1 if new_step > prev_step else -1
            if prev_direction is not None and direction != prev_direction:
                direction_changes += 1
            prev_direction = direction
            prev_step      = new_step

            if verbose:
                print(f"  adapt {adapt_idx+1:2d}: acc={chunk_acc:.3f}  step={new_step:.4f}")
            if direction_changes >= 2:
                if verbose:
                    print("  Step size stabilized.\n")
                break
        else:
            raise RuntimeError(
                f"Step-size adaptation exceeded {_BURNIN_ADAPT_MAX_CHUNKS} chunks without stabilizing. "
                f"Consider increasing _BURNIN_ADAPT_MAX_CHUNKS or adjusting the initial step_size."
            )

    # Phase 1b: R-hat convergence over the accumulated (subsampled) chain history
    if verbose:
        print(f"Burn-in: checking R-hat (accumulated history) ...")
    rhat_history: list = []   # list of JAX arrays [_BURNIN_SUBSAMPLE, total_chains, *state_shape]
    for chunk_idx in range(_MAX_BURNIN_CHUNKS):
        key, chunk_keys = _split_keys(key, num_devices, _BURNIN_CHUNK_SIZE)
        (init_positions, chain_log_probs), positions, accepted = _call_chunk(
            init_positions, chain_log_probs, chunk_keys, step_size
        )
        # positions: [num_devices, _BURNIN_CHUNK_SIZE, num_chains_per_device, *state_shape]
        # accepted:  [num_devices, _BURNIN_CHUNK_SIZE, num_chains_per_device]
        steps_this_chunk       = total_chains * _BURNIN_CHUNK_SIZE
        chunk_acc              = float(jnp.mean(accepted))
        total_burnin_steps    += steps_this_chunk
        total_burnin_accepted += int(jnp.sum(accepted))

        if adapt_step_size:
            step_size = step_size * (1.1 if chunk_acc > target_acceptance else 0.9)

        # Subsample this chunk and append to accumulated history.
        # positions[:, idx]: [num_devices, _BURNIN_SUBSAMPLE, num_chains_per_device, *state_shape]
        # Reshape to [_BURNIN_SUBSAMPLE, total_chains, *state_shape] for R-hat.
        idx = np.round(np.linspace(0, _BURNIN_CHUNK_SIZE - 1, _BURNIN_SUBSAMPLE)).astype(int)
        sub = positions[:, idx]                                                # [num_devices, _BURNIN_SUBSAMPLE, num_chains_per_device, *]
        sub = sub.swapaxes(0, 1).reshape(_BURNIN_SUBSAMPLE, total_chains, *state_shape)
        rhat_history.append(sub)

        past_min = total_burnin_steps >= min_burn_in
        if past_min:
            accumulated = jnp.concatenate(rhat_history, axis=0)  # [total_subsampled, total_chains, *]
            rhat        = bj_diag.potential_scale_reduction(jnp.moveaxis(accumulated, 1, 0))
            max_rhat    = float(jnp.max(rhat))
            if verbose:
                print(f"  chunk {chunk_idx+1:3d}: acc={chunk_acc:.3f}  "
                      f"R-hat={max_rhat:.4f}  step={float(step_size):.4f}  "
                      f"(history={accumulated.shape[0] * total_chains:,} steps)")
            if max_rhat < rhat_threshold:
                consec += 1
                if consec >= _REQUIRED_CONSECUTIVE:
                    if verbose:
                        print("  Burn-in converged.\n")
                    break
            else:
                consec = 0
        else:
            if verbose:
                print(f"  chunk {chunk_idx+1:3d}: acc={chunk_acc:.3f}  "
                      f"step={float(step_size):.4f}  (below min_burn_in)")
    else:
        raise RuntimeError(
            f"Burn-in exceeded {_MAX_BURNIN_CHUNKS} chunks without R-hat converging "
            f"(R-hat={max_rhat:.4f}, threshold={rhat_threshold}). "
            f"Consider increasing _MAX_BURNIN_CHUNKS or min_burn_in."
        )

    burn_in_acceptance = total_burnin_accepted / total_burnin_steps
    if verbose:
        print(f"Burn-in: {total_burnin_steps:,} steps  "
              f"acc={burn_in_acceptance:.3f}  step={float(step_size):.4f}\n")

    # Phase 2: Pilot (estimate the autocorrelation time, set thinning)
    # Uses _call_chunk at _PILOT_CHUNK_SIZE == _BURNIN_CHUNK_SIZE to reuse the existing compile.
    total_pilot_steps = 0

    if run_pilot:
        if verbose:
            print("Pilot: estimating autocorrelation time ...")
        pilot_jax = None   # accumulated positions on GPU, grown incrementally

        for pilot_chunk_idx in range(_MAX_PILOT_CHUNKS):
            key, chunk_keys = _split_keys(key, num_devices, _PILOT_CHUNK_SIZE)
            (init_positions, chain_log_probs), positions, _ = _call_chunk(
                init_positions, chain_log_probs, chunk_keys, step_size
            )
            # positions: [num_devices, _PILOT_CHUNK_SIZE, num_chains_per_device, *state_shape]
            # Reshape to [_PILOT_CHUNK_SIZE, total_chains, *state_shape]
            chunk_jax = positions.swapaxes(0, 1).reshape(_PILOT_CHUNK_SIZE, total_chains, *state_shape)
            pilot_jax = chunk_jax if pilot_jax is None else jnp.concatenate([pilot_jax, chunk_jax], axis=0)
            total_pilot_steps += _PILOT_CHUNK_SIZE

            # Subsample accumulated history to nearest power of 2 <= total_pilot_steps
            # for FFT-friendly ESS computation. Estimates improve as history grows.
            n_steps   = pilot_jax.shape[0]
            ess_steps = min(1 << (n_steps.bit_length() - 1), _MAX_PILOT_ESS_STEPS)  # cap FFT size
            idx       = np.round(np.linspace(0, n_steps - 1, ess_steps)).astype(int)
            pilot_sub = jnp.moveaxis(pilot_jax[idx], 1, 0)          # [total_chains, ess_steps, *]
            ess       = bj_diag.effective_sample_size(pilot_sub)
            min_ess   = float(jnp.min(ess))
            tau_raw   = total_pilot_steps * total_chains / max(min_ess, 1.0)

            if verbose:
                print(f"  chunk {pilot_chunk_idx+1}: {total_pilot_steps:,} steps  "
                      f"ess_steps={ess_steps}  tau={tau_raw:.1f}  "
                      f"(need {int(reliability_factor * tau_raw):,})")

            if total_pilot_steps >= reliability_factor * tau_raw:
                break
        else:
            raise RuntimeError(
                f"Pilot phase exceeded {_MAX_PILOT_CHUNKS} chunks without converging "
                f"(tau={tau_raw:.1f}, total_steps={total_pilot_steps:,}). "
                f"Consider increasing _MAX_PILOT_CHUNKS."
            )

        thinning = max(1, int(np.ceil(tau_raw)))
        if verbose:
            print(f"  Pilot done: tau={tau_raw:.1f}  thinning={thinning}\n")

        if on_thinning_determined is not None:
            on_thinning_determined(thinning)

    # init_positions/chain_log_probs already hold final states for all chains
    sampling_positions = init_positions
    sampling_log_probs = chain_log_probs

    # Phase 3: Sampling (parallel chains)
    num_steps_total   = num_samples * thinning
    steps_per_chain   = (num_steps_total + total_chains - 1) // total_chains
    chunk_size        = min(100_000, steps_per_chain)
    # Round up to a multiple of chunk_size so every chunk has the same shape (avoids recompile)
    steps_per_chain   = ((steps_per_chain + chunk_size - 1) // chunk_size) * chunk_size
    sample_idx        = 0
    global_step       = 0
    num_samp_accepted = 0
    last_ckpt_idx     = 0

    progress = tqdm(total=num_samples, desc="Sampling", unit="samples", disable=not verbose)

    while global_step < steps_per_chain and sample_idx < num_samples:
        steps_here = min(chunk_size, steps_per_chain - global_step)

        key, chunk_keys = _split_keys(key, num_devices, steps_here)
        (sampling_positions, sampling_log_probs), positions, accepted = _call_chunk(
            sampling_positions, sampling_log_probs, chunk_keys, step_size
        )
        # positions: [num_devices, steps_here, num_chains_per_device, *state_shape]
        num_samp_accepted += int(jnp.sum(accepted))

        i_start = int((-global_step) % thinning)
        keep    = jnp.arange(i_start, steps_here, thinning)

        if len(keep) > 0:
            thinned      = positions[:, keep]                      # [num_devices, k, num_chains_per_device, *]
            thinned      = thinned.swapaxes(0, 1)                 # [k, num_devices, num_chains_per_device, *]
            thinned_flat = thinned.reshape(-1, *state_shape)       # [k * total_chains, *]
            n     = min(len(thinned_flat), num_samples - sample_idx)
            write = samples_offset + sample_idx
            samples_array[write : write + n] = thinned_flat[:n]
            sample_idx += n
            progress.update(n)

        global_step += steps_here

        # Periodically persist partial progress so an interrupted run can resume.
        if (on_checkpoint is not None and checkpoint_every > 0
                and sample_idx - last_ckpt_idx >= checkpoint_every
                and sample_idx < num_samples):
            on_checkpoint(sample_idx, np.array(sampling_positions[0, 0]), float(step_size))
            last_ckpt_idx = sample_idx

    progress.close()

    num_steps_sampling  = steps_per_chain * total_chains
    sampling_acceptance = num_samp_accepted / num_steps_sampling if num_steps_sampling > 0 else 0.0
    total_steps         = total_burnin_steps + total_pilot_steps + num_steps_sampling

    info = {
        'acceptance_rate'    : (total_burnin_accepted + num_samp_accepted) / max(total_steps, 1),
        'final_step_size'    : float(step_size),
        'burn_in_acceptance' : burn_in_acceptance,
        'sampling_acceptance': sampling_acceptance,
        'num_steps'          : total_steps,
        'thinning'           : thinning,
        'final_position'     : np.array(sampling_positions[0, 0]),  # device 0, chain 0
    }
    if tau_raw is not None:
        info['tau_raw'] = tau_raw

    if return_samples:
        return jnp.array(samples_array), info
    return None, info


# High-level caching wrapper

def ensure_pregenerated_samples_mcmc(
    log_prob_fn: Callable[[Array], float],
    rng_key: PRNGKeyArray,
    num_particles: int,
    dim: int,
    num_samples: int,
    system_type: str,
    samples_dir: str = None,
    step_size: float = 0.5,
    min_burn_in: int = 100_000,
    adapt_step_size: bool = True,
    jastrow_params: dict = None,
    checkpoint_callback: Callable[[], None] = None,
    checkpoint_every: int = 0,
    num_chains_per_device: Optional[int] = None,
) -> str:
    """Ensure pregenerated MCMC samples exist, generating or extending as needed.

    Samples are cached in a numpy memmap (.dat) file.  A companion .meta file
    stores the MCMC state (last position, step size, thinning) so that a second
    call can extend the sample set without re-running burn-in or the pilot phase.

    checkpoint_every > 0 persists partial progress every that many samples during
    the sampling phase (flush + .meta update + checkpoint_callback), so an
    interrupted run resumes from the last checkpoint. Unlike calling this function
    repeatedly with growing targets, burn-in, pilot, and JIT compilation are paid
    only once. checkpoint_callback (e.g. a Modal volume.commit) runs after each.

    num_chains_per_device is passed through to metropolis_hastings.

    jastrow_params (e.g. {"b", "interaction_strength", "omega"}) is recorded in
    .meta; if an existing cache records different values, ValueError is raised.

    Returns:
        Path to the .dat sample file.
    """
    filename = f"mcmc_base_samples_n{num_particles}_d{dim}"

    if samples_dir is None:
        utils_dir   = os.path.dirname(__file__)
        samples_dir = os.path.join(utils_dir, '..', '..', 'precomputation', 'pregenerated_samples', system_type)
    else:
        samples_dir = os.path.join(samples_dir, system_type)

    os.makedirs(samples_dir, exist_ok=True)
    base          = os.path.abspath(os.path.join(samples_dir, filename))
    meta_filepath = base + '.meta'
    filepath      = base + '.dat'

    # Check what already exists
    existing   = 0
    mcmc_state = None
    thinning   = 1

    if os.path.exists(meta_filepath):
        with open(meta_filepath) as f:
            meta = json.load(f)
        existing = meta.get('num_samples', 0)
        if 'last_state' in meta and 'final_step_size' in meta:
            mcmc_state = {
                'position' : np.array(meta['last_state']),
                'step_size': float(meta['final_step_size']),
            }
        if 'thinning' in meta:
            thinning = int(meta['thinning'])
        # The directory name rounds b, so the recorded params are what tie the
        # samples to the caller's wavefunction.
        recorded = meta.get('jastrow_params')
        if jastrow_params is not None:
            if recorded is None:
                print(f"WARNING: {meta_filepath} records no jastrow_params; "
                      f"cannot check it was sampled with {jastrow_params}.")
            elif recorded != jastrow_params:
                raise ValueError(
                    f"{meta_filepath} was sampled with jastrow_params={recorded}, "
                    f"but the caller's wavefunction has {jastrow_params}."
                )

    print(f"Sample file : {filepath}")
    print(f"Existing    : {existing:,}  /  requested: {num_samples:,}")

    if existing >= num_samples:
        print("Sufficient samples already exist.\n")
        return filepath

    needed = num_samples - existing
    print(f"Generating {needed:,} additional samples...\n")

    # Open / extend memmap
    shape = (num_samples, num_particles, dim)
    if existing > 0:
        old_data = np.array(np.memmap(filepath, dtype='float64', mode='r',
                                      shape=(existing, num_particles, dim)))
        mm = np.memmap(filepath, dtype='float64', mode='w+', shape=shape)
        mm[:existing] = old_data
        mm.flush()  # durably preserve the copied prior samples before generating more
    else:
        mm = np.memmap(filepath, dtype='float64', mode='w+', shape=shape)

    # Determine initial state / burn-in
    if mcmc_state is not None:
        print("Resuming from saved MCMC state (warm-starting burn-in).\n")
        initial   = jnp.array(mcmc_state['position'])
        step_size = mcmc_state['step_size']
        run_pilot = False
    else:
        rng_key, sk = jax.random.split(rng_key)
        initial   = 0.1 * jax.random.normal(sk, shape=(num_particles, dim))
        run_pilot = True

    def on_thinning_determined(t: int):
        nonlocal thinning
        thinning = t
        _write_meta(meta_filepath, existing, num_particles, dim,
                    t, step_size, min_burn_in, None, None, jastrow_params)

    def on_checkpoint(num_written: int, position: np.ndarray, step_now: float):
        # Flush samples and write .meta (count and chain state), then commit.
        mm.flush()
        _write_meta(meta_filepath, existing + num_written, num_particles, dim,
                    thinning, step_now, min_burn_in, position, None, jastrow_params)
        if checkpoint_callback is not None:
            checkpoint_callback()

    _, info = metropolis_hastings(
        log_prob_fn            = log_prob_fn,
        initial_state          = initial,
        key                    = rng_key,
        num_samples            = needed,
        samples_array          = mm,
        samples_offset         = existing,
        step_size              = step_size,
        min_burn_in            = min_burn_in,
        thinning               = thinning,
        run_pilot              = run_pilot,
        adapt_step_size        = adapt_step_size,
        on_thinning_determined = on_thinning_determined,
        init_spread            = float(step_size),  # spread chains at distribution scale
        on_checkpoint          = on_checkpoint if checkpoint_every > 0 else None,
        checkpoint_every       = checkpoint_every,
        num_chains_per_device  = num_chains_per_device,
    )

    mm.flush()

    _write_meta(
        meta_filepath, num_samples, num_particles, dim,
        int(info['thinning']), float(info['final_step_size']), min_burn_in,
        np.array(info['final_position']), float(info['sampling_acceptance']),
        jastrow_params,
    )

    print(f"Done. acc={info['sampling_acceptance']:.3f}  "
          f"step={info['final_step_size']:.4f}  thinning={info['thinning']}")
    print(f"Total samples: {num_samples:,}\n")
    return filepath


def _write_meta(path, num_samples, num_particles, dim, thinning,
                final_step_size, min_burn_in, last_state,
                sampling_acceptance, jastrow_params):
    meta = {
        'num_samples'    : int(num_samples),
        'num_particles'  : int(num_particles),
        'dim'            : int(dim),
        'thinning'       : int(thinning),
        'final_step_size': float(final_step_size),
        'min_burn_in'    : int(min_burn_in),
    }
    if last_state is not None:
        meta['last_state'] = np.array(last_state).tolist()
    if sampling_acceptance is not None:
        meta['sampling_acceptance'] = float(sampling_acceptance)
    if jastrow_params is not None:
        meta['jastrow_params'] = jastrow_params
    with open(path, 'w') as f:
        json.dump(meta, f)
