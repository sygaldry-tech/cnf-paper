"""Jastrow-Slater wavefunction psi(x) = psi_Slater(x) * exp(J(x)) with a two-body Pade-Jastrow J."""

import os
import numpy as np
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray
from typing import Optional

from vmc.utils import metropolis_hastings


class JastrowSlaterWavefunction(eqx.Module):
    """Slater determinant times a Pade-Jastrow factor.

    psi(x) = psi_base(x) * exp(J(x)),  J(x) = sum_{i<j} a * r_ij / (1 + b * r_ij)

    a = k/(D+1) is fixed by the cusp condition for spinless (same-spin) fermions in
    D dimensions (k/4 in 3D), k the interaction strength. b sets the decay length
    and is optimized externally.
    """

    base_wf: eqx.Module
    a: float = eqx.field(static=True)  # cusp parameter, k/(D+1)
    b: jnp.ndarray  # decay parameter
    normalize: bool = eqx.field(static=True)
    log_norm: float  # log of the normalization constant; 0 if normalize=False
    num_particles: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(
        self,
        base_wf: eqx.Module,
        interaction_strength: float,
        b: float = 1.0,
        normalize: bool = False,
        samples_path: Optional[str] = None,
        num_norm_samples: int = 50_000,
    ):
        """Initialize Jastrow-Slater wavefunction.

        Args:
            base_wf: Base Slater wavefunction
            interaction_strength: Coupling constant k; the cusp parameter is a = k/(D+1).
            b: Decay parameter. Can be optimized externally via optimize_jastrow.
            normalize: If True, compute normalization constant from samples
            samples_path: Path to pregenerated samples (.dat) for normalization.
                If None and normalize=True, samples are generated via MCMC.
            num_norm_samples: Samples for normalization estimate (if samples_path is None)
        """
        self.base_wf = base_wf
        self.num_particles = base_wf.num_particles
        self.dim = base_wf.dim
        self.a = interaction_strength / (self.dim + 1)
        self.b = jnp.array(b)
        self.normalize = normalize

        if normalize:
            self.log_norm = self._compute_normalization(samples_path, num_norm_samples)
            print(f"Jastrow normalization: log(N) = {self.log_norm:.6f}, N = {jnp.exp(self.log_norm):.6f}")
        else:
            self.log_norm = 0.0

    def _compute_normalization(self, samples_path: Optional[str], num_norm_samples: int) -> float:
        """Estimate log(C), C = sqrt(mean(exp(2 * J(x)))) over x ~ |psi_base|^2.

        Args:
            samples_path: Path to pregenerated samples (.dat), or None to generate via MCMC
            num_norm_samples: Number of samples (only used if samples_path is None)
        """
        if samples_path is not None:
            if not os.path.exists(samples_path):
                raise FileNotFoundError(f"Samples file not found: {samples_path}")

            meta_path = samples_path.replace('.dat', '.meta')
            if os.path.exists(meta_path):
                import json
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                    num_particles = meta['num_particles']
                    dim = meta['dim']
                    num_available = meta['num_samples']
            else:
                raise FileNotFoundError(f"Metadata file not found: {meta_path}")

            num_to_load = min(num_norm_samples, num_available)
            shape = (num_available, num_particles, dim)
            samples_memmap = np.memmap(samples_path, dtype='float64', mode='r', shape=shape)
            samples = jnp.array(samples_memmap[:num_to_load])
            del samples_memmap
            print(f"Loaded {num_to_load:,} samples from {samples_path} for normalization")
        else:
            print(f"Generating {num_norm_samples:,} samples via MCMC from base wavefunction for normalization...")

            key = jax.random.PRNGKey(42)  # fixed seed for reproducibility
            key, subkey = jax.random.split(key)
            initial_state = 0.5 * jax.random.normal(subkey, shape=(self.num_particles, self.dim))

            samples, mcmc_info = metropolis_hastings(
                log_prob_fn=self.base_wf.log_prob,
                initial_state=initial_state,
                key=key,
                num_samples=num_norm_samples,
                step_size=0.5,
                min_burn_in=100_000,
            )
            print(f"MCMC acceptance rate: {mcmc_info['acceptance_rate']:.3f}")

        J_values = jax.vmap(self._jastrow_factor)(samples)  # [num_samples]

        # logsumexp keeps this numerically stable compared to summing exp(2*J) directly
        log_mean_exp_2J = jax.scipy.special.logsumexp(2.0 * J_values) - jnp.log(len(J_values))
        log_N = 0.5 * log_mean_exp_2J

        return float(log_N)

    def _jastrow_factor(self, x: Array) -> Array:
        """Compute Jastrow factor J(x) = sum_{i<j} u(r_ij).

        Args:
            x: Electron positions [N, D]
        """
        num_electrons = x.shape[0]

        if num_electrons < 2:
            return 0.0

        diff = x[:, None, :] - x[None, :, :]  # [N, N, 3]

        # eps keeps the gradient finite on the diagonal, where diff = 0
        distances = jnp.sqrt(jnp.sum(diff**2, axis=-1) + 1e-20)  # [N, N]

        u = self.a * distances / (1.0 + self.b * distances)  # [N, N]

        # i < j
        upper_tri_mask = jnp.triu(jnp.ones((num_electrons, num_electrons)), k=1)
        J = jnp.sum(upper_tri_mask * u)

        return J

    def log_psi(self, x: Array) -> tuple[Array, Array]:
        """Compute (sign, log|psi(x)|), log|psi| = log|psi_base| + J - log_norm.

        The Jastrow factor is positive, so sign(psi) = sign(psi_base).

        Args:
            x: Electron positions [N, D]
        """
        sign_base, log_abs_base = self.base_wf.log_psi(x)

        J = self._jastrow_factor(x)
        log_abs = log_abs_base + J - self.log_norm

        return sign_base, log_abs

    def log_prob(self, x: Array) -> Array:
        """Compute log |psi(x)|^2 for MCMC sampling."""
        _, log_abs = self.log_psi(x)
        return 2.0 * log_abs

    def sample(
        self,
        key: PRNGKeyArray,
        num_samples: int,
        step_size: float = None,
        min_burn_in: int = None,
    ) -> Array:
        """Sample from |psi|^2 using MCMC.

        step_size and min_burn_in default to the values set in metropolis_hastings.

        Returns:
            Samples of shape [num_samples, N, D]
        """
        key, subkey = jax.random.split(key)
        initial_state = 0.5 * jax.random.normal(subkey, shape=(self.num_particles, self.dim))
        kwargs = {k: v for k, v in dict(step_size=step_size, min_burn_in=min_burn_in).items() if v is not None}

        samples, _ = metropolis_hastings(
            log_prob_fn=self.log_prob,
            initial_state=initial_state,
            key=key,
            num_samples=num_samples,
            **kwargs,
        )
        return samples

    def sample_and_log_psi(
        self,
        key: PRNGKeyArray,
        num_samples: int,
        step_size: float = None,
        min_burn_in: int = None,
    ) -> tuple[Array, tuple[Array, Array]]:
        """Sample from |psi|^2 using MCMC and evaluate log_psi.

        step_size and min_burn_in default to the values set in metropolis_hastings.

        Returns:
            samples: Array of shape [num_samples, N, D]
            (signs, log_abs): Tuple of wavefunction evaluations
        """
        samples = self.sample(
            key=key,
            num_samples=num_samples,
            step_size=step_size,
            min_burn_in=min_burn_in,
        )

        signs, log_abs = jax.vmap(self.log_psi)(samples)

        return samples, (signs, log_abs)
