"""Batched access to pregenerated base-wavefunction samples."""

import json

import jax.numpy as jnp
import numpy as np


class PregeneratedSampler:
    """Draws shuffled batches from a memmapped sample cache (.dat with a .meta sidecar)."""

    def __init__(
        self,
        filepath: str,
        num_particles: int,
        dim: int,
        seed: int = 0,
    ):
        """Open filepath as a read-only memmap of shape [num_samples, num_particles, dim]."""
        self.filepath = filepath
        self.num_particles = num_particles
        self.dim = dim

        # .meta is written by ensure_pregenerated_samples_mcmc
        meta_filepath = filepath.replace('.dat', '.meta')
        with open(meta_filepath, 'r') as f:
            meta = json.load(f)
            self.num_samples = meta.get('num_samples', 0)
            print(f"Loaded sample count from metadata: {self.num_samples:,}")

        shape = (self.num_samples, num_particles, dim)
        self.samples = np.memmap(filepath, dtype='float64', mode='r', shape=shape)

        self.rng = np.random.RandomState(seed)
        self.indices = np.arange(self.num_samples)
        self.rng.shuffle(self.indices)
        self.current_idx = 0

        print(f"PregeneratedSampler initialized with {self.num_samples:,} samples")

    def start_epoch(self, num_required: int = 0) -> None:
        """Reshuffle and rewind, so the next num_samples draws are all distinct.

        Args:
            num_required: Distinct samples the caller will draw; raises
                ValueError if it exceeds the cache size.
        """
        if num_required > self.num_samples:
            raise ValueError(
                f"Requested {num_required} distinct samples but the cache holds "
                f"only {self.num_samples}."
            )
        self.rng.shuffle(self.indices)
        self.current_idx = 0

    def get_batch(self, batch_size: int) -> jnp.ndarray:
        """Draw a random batch of samples, reshuffling when exhausted."""
        if self.current_idx + batch_size > self.num_samples:
            self.rng.shuffle(self.indices)
            self.current_idx = 0

        batch_indices = self.indices[self.current_idx:self.current_idx + batch_size]
        self.current_idx += batch_size
        return jnp.array(self.samples[batch_indices])

    def __del__(self):
        if hasattr(self, 'samples'):
            del self.samples
