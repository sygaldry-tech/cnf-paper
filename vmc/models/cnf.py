"""Continuous Normalizing Flow bijector using diffrax.

Implements a CNF that transforms samples via neural ODE:
    dy/dt = f(t, y)

where f is a permutation equivariant vector field (e.g., Deep Sets).

The log determinant is computed via the instantaneous change of variables:
    d/dt log|det J| = tr(df/dy)
"""

import equinox as eqx
import diffrax
import folx
import jax
import jax.numpy as jnp
from folx.api import FwdJacobian, FwdLaplArray as _FwdLaplArray
from jaxtyping import Array


class CNF(eqx.Module):
    """Continuous Normalizing Flow bijector.

    Transforms samples by integrating a neural ODE from t=0 to t=1.
    """

    vector_field: eqx.Module
    dt0: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    stepsize_controller: diffrax.AbstractStepSizeController = eqx.field(static=True)
    adjoint: diffrax.AbstractAdjoint = eqx.field(static=True)
    step_callback: callable = eqx.field(static=True)

    def __init__(
        self,
        vector_field: eqx.Module,
        dt0: float = 1,
        rtol: float = 1e-5,
        atol: float = 2e-7,
        max_steps: int = 64,
        fixed_steps: int = None,
        adjoint: diffrax.AbstractAdjoint = None,
        step_callback: callable = None,
    ):
        """Initialize CNF.

        Args:
            vector_field: Neural network f(t, y) -> dy/dt. Must be callable
                with signature (t: scalar, y: Array[N, D]) -> Array[N, D].
                Should be permutation equivariant for particle systems.
            dt0: Initial step size hint for adaptive stepping
            rtol: Relative tolerance for adaptive stepping
            atol: Absolute tolerance for adaptive stepping
            max_steps: Maximum number of solver steps
            fixed_steps: If set, use exactly this many fixed steps of size 1/fixed_steps
                (overrides rtol/atol/dt0/max_steps).
            adjoint: Adjoint method for backpropagation. Defaults to RecursiveCheckpointAdjoint.
            step_callback: Optional callable(num_steps: int) called after each ODE solve.
        """
        self.vector_field = vector_field
        if fixed_steps is not None:
            self.stepsize_controller = diffrax.ConstantStepSize()
            self.dt0 = 1.0 / fixed_steps
            self.max_steps = fixed_steps
        else:
            self.stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
            self.dt0 = dt0  # None means diffrax chooses; negative handled per solve
            self.max_steps = max_steps
        self.adjoint = adjoint if adjoint is not None else diffrax.RecursiveCheckpointAdjoint()
        self.step_callback = step_callback

    def forward(self, z: Array) -> Array:
        """Transform from base to target: z -> x.

        Integrates the ODE from t=0 to t=1.

        Args:
            z: Input array of shape [N, D]

        Returns:
            x: Transformed array of shape [N, D]
        """
        term = diffrax.ODETerm(lambda t, y, args: self.vector_field(y))
        solver = diffrax.Tsit5(scan_kind="bounded")
        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=0.0,
            t1=1.0,
            dt0=self.dt0,
            y0=z,
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            adjoint=self.adjoint,
        )

        if self.step_callback is not None:
            jax.debug.callback(self.step_callback, solution.stats["num_steps"])
        return solution.ys[-1]

    def inverse(self, x: Array) -> Array:
        """Transform from target to base: x -> z.

        Integrates the ODE from t=1 to t=0.

        Args:
            x: Input array of shape [N, D]

        Returns:
            z: Transformed array of shape [N, D]
        """
        term = diffrax.ODETerm(lambda t, y, args: self.vector_field(y))
        solver = diffrax.Tsit5(scan_kind="bounded")
        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=1.0,
            t1=0.0,
            dt0=None if self.dt0 is None else -self.dt0,
            y0=x,
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            adjoint=self.adjoint,
        )

        if self.step_callback is not None:
            jax.debug.callback(self.step_callback, solution.stats["num_steps"])
        return solution.ys[-1]

    def forward_and_log_det(self, z: Array) -> tuple[Array, Array]:
        """Transform from base to target with log determinant.

        Returns:
            x: Transformed array of shape [N, D]
            logdet: Log determinant scalar (log |det dx/dz|)
        """
        def augmented_dynamics(t, state, args):
            y, _ = state
            dy, trace = self.vector_field.field_and_trace_jacobian(y)
            return dy, trace

        term = diffrax.ODETerm(augmented_dynamics)
        solver = diffrax.Tsit5(scan_kind="bounded")
        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=0.0,
            t1=1.0,
            dt0=self.dt0,
            y0=(z, jnp.array(0.0)),
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            saveat=diffrax.SaveAt(t1=True),
            adjoint=self.adjoint,
        )

        if self.step_callback is not None:
            jax.debug.callback(self.step_callback, solution.stats["num_steps"])
        x = solution.ys[0][0]
        logdet = solution.ys[1][0]
        return x, logdet

    def inverse_with_laplacian(
        self,
        y: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Run inverse ODE with augmented forward-Laplacian state.

        Integrates the augmented system (p, S, c, log_det, g_ld, c_ld) from t=1 to t=0,
        where:
            S    = d(p)/d(y)     (Jacobian of inverse map, N_D x N_D)
            c    = laplacian_y(p)     (coordinate Laplacian, N_D)
            g_ld = grad_y(log|det S|)     (N_D)
            c_ld = laplacian_y(log|det S|)     (scalar)

        Args:
            y: Input of shape [N, D]

        Returns:
            p:       z = F^-1(y), shape [N, D]
            S:       d(z)/d(y) at t=0, shape [N_D, N_D]
            c:       laplacian_y(z) at t=0, shape [N_D]
            log_det: log|det(d(z)/d(y))|, scalar
            g_ld:    grad_y(log_det), shape [N_D]
            c_ld:    laplacian_y(log_det), scalar
        """
        N, D = y.shape
        N_D = N * D

        def augmented_dynamics(t, state, args):
            p, S, c, log_det, g_ld, c_ld = state

            # Single folx call on combined [v, div_v]: R^{N_D} -> R^{N_D+1}.
            # Propagates (S, c) through both simultaneously via a single primal
            # pass, fully forward-mode for all vector field types.
            # For gradient fields, field_and_trace_jacobian uses inner folx on phi,
            # so this is nested folx (forward-over-forward) with no reverse mode.
            def combined(p_flat):
                v, div_v = self.vector_field.field_and_trace_jacobian(p_flat.reshape(N, D))
                return jnp.append(v.ravel(), div_v)

            fwd_in = _FwdLaplArray(x=p.ravel(), jacobian=FwdJacobian.from_dense(S.T), laplacian=c)
            fwd = folx.forward_laplacian(combined)(fwd_in)

            # dense_array[k, i] = (J_combined S)[i, k], shape [N_D, N_D+1]
            dp_dt       = fwd.x[:N_D].reshape(N, D)
            d_logdet_dt = fwd.x[N_D]
            dS_dt       = fwd.jacobian.dense_array[:, :N_D].T
            d_gld_dt    = fwd.jacobian.dense_array[:, N_D]
            dc_dt       = fwd.laplacian[:N_D]
            d_cld_dt    = fwd.laplacian[N_D]

            return dp_dt, dS_dt, dc_dt, d_logdet_dt, d_gld_dt, d_cld_dt

        term = diffrax.ODETerm(augmented_dynamics)
        # No scan_kind="bounded": forward-mode AD inside augmented dynamics is
        # incompatible with scan. Parameter gradients flow via RecursiveCheckpointAdjoint.
        solver = diffrax.Tsit5()

        S0     = jnp.eye(N_D)
        c0     = jnp.zeros(N_D)
        g_ld0  = jnp.zeros(N_D)
        y0 = (y, S0, c0, jnp.array(0.0), g_ld0, jnp.array(0.0))

        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=1.0,
            t1=0.0,
            dt0=None if self.dt0 is None else -self.dt0,
            y0=y0,
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            saveat=diffrax.SaveAt(t1=True),
            adjoint=self.adjoint,
        )

        if self.step_callback is not None:
            jax.debug.callback(self.step_callback, solution.stats["num_steps"])
        p_out    = solution.ys[0][0]
        S_out    = solution.ys[1][0]
        c_out    = solution.ys[2][0]
        log_det  = solution.ys[3][0]
        g_ld_out = solution.ys[4][0]
        c_ld_out = solution.ys[5][0]

        return p_out, S_out, c_out, log_det, g_ld_out, c_ld_out

    def inverse_and_log_det(self, x: Array) -> tuple[Array, Array]:
        """Transform from target to base with log determinant.

        Returns:
            z: Transformed array of shape [N, D]
            logdet: Log determinant of inverse (log |det dz/dx|)
        """
        def augmented_dynamics(t, state, args):
            y, _ = state
            dy, trace = self.vector_field.field_and_trace_jacobian(y)
            return dy, trace

        term = diffrax.ODETerm(augmented_dynamics)
        solver = diffrax.Tsit5(scan_kind="bounded")
        solution = diffrax.diffeqsolve(
            terms=term,
            solver=solver,
            t0=1.0,
            t1=0.0,
            dt0=None if self.dt0 is None else -self.dt0,
            y0=(x, jnp.array(0.0)),
            stepsize_controller=self.stepsize_controller,
            max_steps=self.max_steps,
            saveat=diffrax.SaveAt(t1=True),
            adjoint=self.adjoint,
        )

        if self.step_callback is not None:
            jax.debug.callback(self.step_callback, solution.stats["num_steps"])
        z = solution.ys[0][0]
        logdet = solution.ys[1][0]
        return z, logdet
