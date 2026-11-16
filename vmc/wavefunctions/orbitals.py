"""Orbital functions for harmonic oscillator systems."""

import jax
import jax.numpy as jnp
import math


def harmonic_oscillator_1d(num_orbitals, omega=1.0):
    """Generate 1D harmonic oscillator orbitals.

    Returns the first num_orbitals eigenstates of the 1D quantum harmonic oscillator.

    The nth eigenstate is:
        psi_n(x) = (1 / sqrt(2^n * n!)) * (omega/pi)^(1/4) * H_n(sqrt(omega) * x) * exp(-omega * x^2 / 2)

    where H_n are the Hermite polynomials (physicists' convention).

    Args:
        num_orbitals: Number of orbitals to generate (n=0, 1, ..., num_orbitals-1)
        omega: Harmonic trap frequency

    Returns:
        List of orbital functions, each taking a position array [1]
    """

    def hermite_physicists(n, x):
        """Physicists' Hermite polynomial H_n(x).

        Uses precomputed expressions for n <= 9, fori_loop for higher n.
        """
        if n == 0:
            return jnp.ones_like(x)
        elif n == 1:
            return 2.0 * x
        elif n == 2:
            return 4.0 * x**2 - 2.0
        elif n == 3:
            return 8.0 * x**3 - 12.0 * x
        elif n == 4:
            return 16.0 * x**4 - 48.0 * x**2 + 12.0
        elif n == 5:
            return 32.0 * x**5 - 160.0 * x**3 + 120.0 * x
        elif n == 6:
            return 64.0 * x**6 - 480.0 * x**4 + 720.0 * x**2 - 120.0
        elif n == 7:
            return 128.0 * x**7 - 1344.0 * x**5 + 3360.0 * x**3 - 1680.0 * x
        elif n == 8:
            return 256.0 * x**8 - 3584.0 * x**6 + 13440.0 * x**4 - 13440.0 * x**2 + 1680.0
        elif n == 9:
            return 512.0 * x**9 - 9216.0 * x**7 + 48384.0 * x**5 - 80640.0 * x**3 + 30240.0 * x
        else:
            # Recurrence H_{k+1} = 2x H_k - 2k H_{k-1}
            def body_fn(k, carry):
                H_prev_prev, H_prev = carry
                H_curr = 2.0 * x * H_prev - 2.0 * k * H_prev_prev
                return H_prev, H_curr

            _, result = jax.lax.fori_loop(1, n, body_fn, (jnp.ones_like(x), 2.0 * x))
            return result

    orbitals = []

    for n in range(num_orbitals):
        norm = (1.0 / jnp.sqrt(2**n * math.factorial(n))) * (omega / jnp.pi) ** 0.25

        # Factory binds n and norm by value rather than the loop variable by reference.
        def make_orbital(n_level, normalization):
            def phi(x):
                x_val = x[0]
                H_val = hermite_physicists(n_level, jnp.sqrt(omega) * x_val)
                return normalization * H_val * jnp.exp(-0.5 * omega * x_val**2)
            return phi

        orbitals.append(make_orbital(n, norm))

    return orbitals


def harmonic_oscillator_3d(num_orbitals, omega=1.0):
    """Generate 3D isotropic harmonic oscillator orbitals.

    Each eigenstate is a product of 1D states,
        psi_{n_x,n_y,n_z}(r) = psi_{n_x}(x) * psi_{n_y}(y) * psi_{n_z}(z),
    with energy omega * (n + 3/2), n = n_x + n_y + n_z, and shell degeneracy
    (n+1)(n+2)/2. Orbitals are ordered by increasing n, and within a shell
    lexicographically in (n_x, n_y):
        n=1: (0,0,1), (0,1,0), (1,0,0)

    Args:
        num_orbitals: Number of orbitals to generate
        omega: Harmonic trap frequency

    Returns:
        List of orbital functions, each taking a position array [3]
    """

    quantum_numbers = []
    N = 0
    while len(quantum_numbers) < num_orbitals:
        for nx in range(N + 1):
            for ny in range(N + 1 - nx):
                nz = N - nx - ny
                quantum_numbers.append((nx, ny, nz))
                if len(quantum_numbers) >= num_orbitals:
                    break
            if len(quantum_numbers) >= num_orbitals:
                break
        N += 1

    quantum_numbers = quantum_numbers[:num_orbitals]

    max_n = max(max(nx, ny, nz) for nx, ny, nz in quantum_numbers)
    orbitals_1d = harmonic_oscillator_1d(max_n + 1, omega=omega)

    orbitals_3d = []
    for nx, ny, nz in quantum_numbers:
        phi_x = orbitals_1d[nx]
        phi_y = orbitals_1d[ny]
        phi_z = orbitals_1d[nz]

        def make_3d_orbital(phi_x_fn, phi_y_fn, phi_z_fn):
            def phi_3d(r):
                return phi_x_fn(r[0:1]) * phi_y_fn(r[1:2]) * phi_z_fn(r[2:3])

            return phi_3d

        orbitals_3d.append(make_3d_orbital(phi_x, phi_y, phi_z))

    return orbitals_3d

