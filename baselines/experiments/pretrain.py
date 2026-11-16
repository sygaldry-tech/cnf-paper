"""Pretrain FermiNet orbitals against the noninteracting Slater determinant.

Samples are drawn from |psi_slater|^2, as in FermiNet's pretraining
(https://github.com/google-deepmind/ferminet).
"""

import hashlib
import pickle
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray
from tqdm import tqdm

from vmc.optimization import check_convergence

from baselines.utils.sampler import burn_in, initialize_walkers, mh_sweep

_PRECOMPUTE_DIR = Path(__file__).parent.parent.parent / "precomputation"

# Iterations between host syncs of the loss.
_SYNC_EVERY = 10


def _loss(wavefunction, slater_wf, samples: Array) -> Array:
    """Mean squared error between every determinant's orbitals and the target.

    SlaterWavefunction's matrix is (i, j) = orbital_i(x_j), so its transpose
    matches FermiNet's electron-major orbitals.
    """
    targets = jnp.swapaxes(
        jax.vmap(slater_wf._build_slater_matrix)(samples), -2, -1
    )  # [batch, N, N]
    orbitals = jax.vmap(wavefunction.network)(samples)  # [batch, num_det, N, num_orb]
    num_electrons = samples.shape[1]
    orbitals = orbitals[:, :, :, :num_electrons]
    return jnp.mean((orbitals - targets[:, None, :, :]) ** 2)


_loss_and_grad = eqx.filter_jit(eqx.filter_value_and_grad(_loss))


@eqx.filter_pmap(axis_name="devices", in_axes=(None, None, 0))
def _loss_and_grad_sharded(wavefunction, slater_wf, samples):
    """Per-device loss and gradient, averaged across devices before returning."""
    loss, grads = eqx.filter_value_and_grad(_loss)(wavefunction, slater_wf, samples)
    return jax.lax.pmean(loss, "devices"), jax.lax.pmean(grads, "devices")


def loss_and_grad(wavefunction, slater_wf, samples: Array):
    """Loss and gradient over the whole batch, sharded across local devices."""
    num_devices = jax.local_device_count()
    if num_devices == 1:
        return _loss_and_grad(wavefunction, slater_wf, samples)

    batch = samples.shape[0]
    if batch % num_devices != 0:
        raise ValueError(f"batch {batch} is not divisible by {num_devices} devices")
    shard = lambda a: a.reshape(num_devices, batch // num_devices, *a.shape[1:])

    loss, grads = _loss_and_grad_sharded(wavefunction, slater_wf, shard(samples))
    first = lambda a: a[0]
    return jax.tree_util.tree_map(first, loss), jax.tree_util.tree_map(first, grads)


@eqx.filter_jit
def _adam_update(wavefunction, grads, adam_state, step, learning_rate,
                 beta1=0.9, beta2=0.999, eps=1e-8):
    """Apply one Adam update from a precomputed gradient."""
    m, v = adam_state
    m = jax.tree_util.tree_map(lambda m_, g: beta1 * m_ + (1 - beta1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda v_, g: beta2 * v_ + (1 - beta2) * g**2, v, grads)

    bias1 = 1 - beta1**step
    bias2 = 1 - beta2**step
    updates = jax.tree_util.tree_map(
        lambda m_, v_: learning_rate * (m_ / bias1) / (jnp.sqrt(v_ / bias2) + eps),
        m, v,
    )
    params, static = eqx.partition(wavefunction, eqx.is_array)
    params = jax.tree_util.tree_map(lambda p, u: p - u, params, updates)
    return eqx.combine(params, static), (m, v)


# Config keys the pretrained orbitals depend on. Excludes pretrain_iterations (a
# cap; see pretrain_to_slater), num_gpus, and interaction_strength (the target is
# noninteracting).
_CACHE_KEYS = (
    "num_particles", "dim", "omega", "arch_tag", "batch_size", "seed",
    "pretrain_lr", "pretrain_mcmc_steps", "mcmc_burn_in",
    "mcmc_move_width", "mcmc_init_width", "mcmc_target_acceptance",
    "convergence_window", "convergence_lower_tol",
    "convergence_required_consecutive", "convergence_num_subintervals",
    "use_convergence_check",
)


def _cache_paths(config) -> tuple[Path, Path]:
    """Model and metadata paths for this configuration's pretrained orbitals."""
    digest = hashlib.sha256(
        repr([(k, config.get(k)) for k in _CACHE_KEYS]).encode()
    ).hexdigest()[:12]
    stem = (
        f"ferminet_n{config['num_particles']}_d{config['dim']}"
        f"_omega{config['omega']:.2f}_{config['arch_tag']}_{digest}"
    )
    cache_dir = (
        _PRECOMPUTE_DIR / "ferminet_pretrained" / f"harmonic_{config['dim']}d"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{stem}.eqx", cache_dir / f"{stem}.meta"


def _write_cache(model_path: Path, meta_path: Path, wavefunction, info) -> None:
    """Write both files via temporaries, so an interrupted run leaves neither."""
    tmp_model = model_path.with_suffix(".eqx.tmp")
    tmp_meta = meta_path.with_suffix(".meta.tmp")
    eqx.tree_serialise_leaves(tmp_model, wavefunction)
    with open(tmp_meta, "wb") as f:
        pickle.dump(info, f)
    tmp_model.rename(model_path)
    tmp_meta.rename(meta_path)


def pretrain_to_slater(wavefunction, slater_wf, key: PRNGKeyArray, config) -> tuple:
    """Fit the FermiNet orbitals to the Slater determinant's.

    Args:
        wavefunction: FermiNetWavefunction to pretrain, modified functionally
        slater_wf: SlaterWavefunction supplying both the targets and the samples
        key: PRNG key
        config: flat config dict

    Results are cached under precomputation/ferminet_pretrained/, keyed by
    _CACHE_KEYS. A cached fit that hit the iteration cap is refit if the cap
    has since been raised.

    Returns:
        (wavefunction, info) where info records the wall time, the loss history,
        whether the fit converged, and whether it came from cache.
    """
    iterations = config.get("pretrain_iterations", 1000)
    if iterations <= 0:
        return wavefunction, {
            "pretrain_time_s": 0.0, "pretrain_losses": [],
            "pretrain_converged": False, "pretrain_cached": False,
        }

    model_path, meta_path = _cache_paths(config)
    if model_path.exists() and meta_path.exists():
        with open(meta_path, "rb") as f:
            info = pickle.load(f)
        capped = not info.get("pretrain_converged", True)
        if capped and len(info["pretrain_losses"]) < iterations:
            print(
                f"Cached pretraining stopped at its {len(info['pretrain_losses'])}"
                f"-iteration cap, below the current {iterations}. Refitting."
            )
        else:
            wavefunction = eqx.tree_deserialise_leaves(model_path, wavefunction)
            print(
                f"Pretraining loaded from cache: {model_path.name}\n"
                f"  {len(info['pretrain_losses'])} iterations, "
                f"{info['pretrain_time_s']:.1f}s when first computed"
            )
            return wavefunction, {**info, "pretrain_cached": True}

    learning_rate = config.get("pretrain_lr", 1e-3)
    batch_size = config["batch_size"]
    key, key_walkers, key_burn = jax.random.split(key, 3)

    t_start = time.perf_counter()

    walkers = initialize_walkers(
        key_walkers, batch_size, config["num_particles"], config["dim"],
        config["mcmc_init_width"],
    )
    walkers, step_size = burn_in(
        slater_wf, walkers, key_burn, config["mcmc_move_width"],
        config["mcmc_burn_in"], config["mcmc_target_acceptance"],
    )

    params, _ = eqx.partition(wavefunction, eqx.is_array)
    adam_state = (
        jax.tree_util.tree_map(jnp.zeros_like, params),
        jax.tree_util.tree_map(jnp.zeros_like, params),
    )

    # Convergence on the loss uses check_convergence's log-slope (variance) branch.
    use_convergence = config.get("use_convergence_check", True)
    window = config.get("convergence_window", 100)
    required = config.get("convergence_required_consecutive", 5)
    consecutive_converged = 0

    mcmc_steps = config.get("pretrain_mcmc_steps", 1)

    losses = []
    pending = []
    converged_at = None
    progress = tqdm(range(iterations), desc="pretrain")
    for iteration in progress:
        key, subkey = jax.random.split(key)
        walkers, _ = mh_sweep(slater_wf, walkers, subkey, step_size, mcmc_steps)
        loss, grads = loss_and_grad(wavefunction, slater_wf, walkers)
        wavefunction, adam_state = _adam_update(
            wavefunction, grads, adam_state, iteration + 1, learning_rate
        )

        # Sync losses to the host every _SYNC_EVERY iterations, not every one.
        pending.append(loss)
        if len(pending) < _SYNC_EVERY and iteration + 1 < iterations:
            continue
        losses.extend(float(v) for v in jax.device_get(pending))
        num_new, pending = len(pending), []
        progress.set_postfix({"loss": f"{losses[-1]:.3e}"})

        if not use_convergence:
            continue

        # Check convergence at each iteration of the synced chunk.
        converged_at = None
        for end in range(len(losses) - num_new + 1, len(losses) + 1):
            converged, _ = check_convergence(
                losses[:end], losses[:end],
                window=window,
                lower_tol=config.get("convergence_lower_tol", 0.01),
                upper_tol=config.get("convergence_upper_tol", None),
                variance_lower_tol=config.get("convergence_variance_lower_tol", None),
                num_subintervals=config.get("convergence_num_subintervals", 1),
                check_energy=False,
            )
            consecutive_converged = consecutive_converged + 1 if converged else 0
            if consecutive_converged >= required:
                converged_at = end - 1
                break

        if converged_at is not None:
            print(f"\nPretraining converged at iteration {converged_at}")
            break

    elapsed = time.perf_counter() - t_start
    print(f"Pretraining done: {len(losses)} iterations in {elapsed:.1f}s")

    info = {
        "pretrain_time_s": elapsed,
        "pretrain_losses": losses,
        "pretrain_converged": converged_at is not None,
    }
    _write_cache(model_path, meta_path, wavefunction, info)
    return wavefunction, {**info, "pretrain_cached": False}
