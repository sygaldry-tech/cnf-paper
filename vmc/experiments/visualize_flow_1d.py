"""Visualize a trained 1D flow wavefunction for 2 particles.

Trains a CNF with Slater determinant base (1D harmonic oscillator orbitals)
and DeepSets vector field on a 1D harmonic trap with repulsive Coulomb
interaction. On first run, trains the model and saves a checkpoint to
results/harmonic_1d/flow_1d/. On subsequent runs, loads the checkpoint and
skips training.

Writes to the same directory:
  flow_1d.pdf               3 panels: signed base wavefunction, signed trained
                            wavefunction, vector field with one forward
                            trajectory z -> x
  flow_1d_born.pdf          the same, with Born distributions |psi|^2
  flow_1d_trajectories.png  vector field with several trajectories
  flow_1d_splash.pdf        textless vertical version for slides
"""

import pickle
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import ConnectionPatch
from tqdm import tqdm

jax.config.update("jax_enable_x64", True)

plt.rcParams["mathtext.fontset"] = "cm"

from vmc.energy import LocalEnergy, coulomb_interaction, harmonic_trap
from vmc.models import CNF, DeepSets
from vmc.optimization import check_convergence, sr_step
from vmc.wavefunctions import FlowWavefunction, harmonic_oscillator_1d, SlaterWavefunction


# ===========================================================================
# Configuration
# ===========================================================================

# System
N = 2
D = 1
OMEGA = 1.0
K_COULOMB = -2.0  # repulsive 1D Coulomb: U(r) = k * |x1 - x2|

# Vector field architecture
HIDDEN_DIM = 8
NUM_HIDDEN_LAYERS = 2

# Training
LR_INIT = 5e-2
LR_FINAL = 1e-3
BATCH_SIZE = 2**12
POOL_SIZE = 2**16
MAX_ITERS = 300
PLOT_EVERY = 10
PINV_RCUTOFF = 1e-6   # relative eigenvalue cutoff for the QGT soft pseudo-inverse
PINV_ACUTOFF = 0.0    # absolute eigenvalue cutoff

# If True, ignore any existing checkpoint and retrain from scratch. If False,
# train_or_load reuses a checkpoint at CHECKPOINT_PATH/MODEL_PATH when present.
FORCE_RECOMPUTE = False

# Convergence
CONV_WINDOW = 20
CONV_LOWER_TOL = .01
CONV_UPPER_TOL = .1

# Plot grid
GRID_SIZE = 80       # resolution for heatmaps
QUIVER_SIZE = 18     # resolution for vector field arrows
PLOT_RANGE = 4     # axes: [-PLOT_RANGE, PLOT_RANGE]

# Trajectory
TRAJ_NUM_POINTS = 500

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "results" / "harmonic_1d" / "flow_1d"
CHECKPOINT_PATH = CHECKPOINT_DIR / "checkpoint.pkl"
MODEL_PATH = CHECKPOINT_DIR / "model.eqx"
OUTPUT_DIR = PROJECT_ROOT / "results" / "harmonic_1d" / "flow_1d"


# ===========================================================================
# Model construction
# ===========================================================================

def make_model(key):
    """Construct FlowWavefunction with Slater determinant base and DeepSets VF."""
    orbitals = harmonic_oscillator_1d(num_orbitals=N, omega=OMEGA)
    base_wf = SlaterWavefunction(orbitals=orbitals, num_particles=N, dim=D)
    key, subkey = jax.random.split(key)
    net = DeepSets(
        key=subkey,
        input_dim=D,
        hidden_dim=HIDDEN_DIM,
        output_dim=D,
        num_hidden_layers=NUM_HIDDEN_LAYERS,
        final_layer_init_std=1e-6,
    )
    cnf = CNF(net, rtol=1e-7, atol=1e-9)
    flow_wf = FlowWavefunction(base_wf, cnf)
    return flow_wf, base_wf


# ===========================================================================
# Evaluation helpers
# ===========================================================================

@eqx.filter_jit
def evaluate_wf_grid(wf, xs):
    """Evaluate psi(x1, x2) on a 2D grid of shape [G, G].

    Args:
        wf: Wavefunction with log_psi method.
        xs: 1D array of grid coordinates, shape [G].

    Returns:
        vals: Array of shape [G, G], signed wavefunction values.
    """
    X1, X2 = jnp.meshgrid(xs, xs)

    def psi(x1, x2):
        x = jnp.array([[x1], [x2]])  # [N=2, D=1]
        sign, logabs = wf.log_psi(x)
        return sign * jnp.exp(logabs)

    return jax.vmap(jax.vmap(psi))(X1, X2)


@eqx.filter_jit
def evaluate_vf_grid(cnf, xs):
    """Evaluate vector field v(x1, x2) on a 2D grid of shape [G, G].

    Args:
        cnf: CNF bijector.
        xs: 1D array of grid coordinates, shape [G].

    Returns:
        V1, V2: Arrays of shape [G, G], one per particle.
    """
    X1, X2 = jnp.meshgrid(xs, xs)

    def vf(x1, x2):
        x = jnp.array([[x1], [x2]])  # [N=2, D=1]
        v = cnf.vector_field(x)       # [N=2, D=1]
        return v[:, 0]                # [2]

    V = jax.vmap(jax.vmap(vf))(X1, X2)  # [G, G, 2]
    return V[..., 0], V[..., 1]


@eqx.filter_jit
def get_trajectory(cnf, z):
    """Compute forward ODE trajectory z -> x with dense time output.

    Args:
        cnf: CNF bijector.
        z: Starting configuration, shape [N=2, D=1].

    Returns:
        traj: Shape [TRAJ_NUM_POINTS, N, D].
    """
    ts = jnp.linspace(0.0, 1.0, TRAJ_NUM_POINTS)
    term = diffrax.ODETerm(lambda t, y, args: cnf.vector_field(y))
    sol = diffrax.diffeqsolve(
        terms=term,
        solver=diffrax.Tsit5(),
        t0=0.0,
        t1=1.0,
        dt0=0.1,
        y0=z,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=1e-7, atol=1e-9),
        max_steps=64,
    )
    return sol.ys  # [TRAJ_NUM_POINTS, N, D]


# ===========================================================================
# Training
# ===========================================================================

def train(key):
    """Train the flow model until convergence."""
    print("Building model...")
    key, subkey = jax.random.split(key)
    flow_wf, base_wf = make_model(subkey)

    potential_fn = lambda x: harmonic_trap(x, OMEGA) + coulomb_interaction(x, K_COULOMB)
    local_energy = LocalEnergy(potential_fn, chunk_size=None, use_augmented_dynamics=True)

    # Generate a fixed pool of base samples via MCMC
    print(f"Generating {POOL_SIZE} base samples via MCMC...")
    key, subkey = jax.random.split(key)
    z_pool = base_wf.sample(subkey, POOL_SIZE)  # [POOL_SIZE, N, D]
    print("Done.")

    energies = []
    variances = []

    progress = tqdm(range(MAX_ITERS), desc="Training")
    for iteration in progress:
        # Exponential LR decay: LR_INIT -> LR_FINAL over MAX_ITERS steps
        lr = LR_INIT * (LR_FINAL / LR_INIT) ** (iteration / max(MAX_ITERS - 1, 1))

        key, subkey = jax.random.split(key)
        idx = jax.random.randint(subkey, (BATCH_SIZE,), 0, POOL_SIZE)
        z_batch = z_pool[idx]  # [BATCH_SIZE, N, D]

        # Push base samples through flow: z -> x ~ |psi_flow|^2
        x_batch = jax.vmap(flow_wf.bijector.forward)(z_batch)  # [BATCH_SIZE, N, D]

        flow_wf, metrics = sr_step(
            flow_wf, local_energy,
            samples=x_batch,
            learning_rate=lr,
            rpinv=PINV_RCUTOFF,
            apinv=PINV_ACUTOFF,
        )

        energies.append(metrics['energy_mean'])
        variances.append(metrics['local_energy_var'])

        progress.set_postfix(E=f"{metrics['energy_mean']:.5f}",
                             std=f"{metrics['energy_std']:.2e}", lr=f"{lr:.2e}")

        if (iteration + 1) % PLOT_EVERY == 0:
            make_plot(flow_wf, verbose=False)

        if len(energies) >= CONV_WINDOW:
            converged, _ = check_convergence(
                energies, variances,
                window=CONV_WINDOW,
                lower_tol=CONV_LOWER_TOL,
                upper_tol=CONV_UPPER_TOL,
            )
            if converged:
                print(f"Converged at iteration {iteration}.")
                break

    print(f"Final energy: {energies[-1]:.5f}")
    return flow_wf, energies


def train_or_load(key):
    """Train the flow model or load from checkpoint."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    if not FORCE_RECOMPUTE and CHECKPOINT_PATH.exists() and MODEL_PATH.exists():
        print(f"Loading checkpoint from {CHECKPOINT_DIR}...")
        try:
            key, subkey = jax.random.split(key)
            flow_wf, _ = make_model(subkey)
            flow_wf = eqx.tree_deserialise_leaves(str(MODEL_PATH), flow_wf)
            with open(CHECKPOINT_PATH, "rb") as f:
                data = pickle.load(f)
            print(f"Loaded. (Trained for {len(data['energies'])} iterations,"
                  f" final E = {data['energies'][-1]:.5f})")
            return flow_wf, data["energies"]
        except Exception as e:
            print(f"Checkpoint incompatible with current config ({e}).")
            print("Delete results/harmonic_1d/flow_1d/ to retrain from scratch.")
            raise

    key, subkey = jax.random.split(key)
    flow_wf, energies = train(subkey)

    print(f"Saving checkpoint to {CHECKPOINT_DIR}...")
    eqx.tree_serialise_leaves(str(MODEL_PATH), flow_wf)
    with open(CHECKPOINT_PATH, "wb") as f:
        pickle.dump({"energies": energies}, f)
    print("Saved.")

    return flow_wf, energies


# ===========================================================================
# Plotting
# ===========================================================================

def make_plot(flow_wf, verbose=True):
    """Generate the three-panel figure."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_wf = flow_wf.base_wf
    cnf = flow_wf.bijector

    xs_grid = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, GRID_SIZE)
    xs_quiver = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, QUIVER_SIZE)

    base_vals = np.array(evaluate_wf_grid(base_wf, xs_grid))
    flow_vals = np.array(evaluate_wf_grid(flow_wf, xs_grid))

    V1, V2 = evaluate_vf_grid(cnf, xs_quiver)
    V1, V2 = np.array(V1), np.array(V2)

    z_traj = jnp.array([[0.0], [1.1]])  # [N=2, D=1] fixed starting point
    traj = np.array(get_trajectory(cnf, z_traj))  # [T, N, D]
    traj_x1 = traj[:, 0, 0]
    traj_x2 = traj[:, 1, 0]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    extent = [-PLOT_RANGE, PLOT_RANGE, -PLOT_RANGE, PLOT_RANGE]

    # Shared heatmap kwargs (signed wf: red=negative, blue=positive)
    imshow_kw = dict(
        origin="lower", extent=extent, aspect="equal",
        cmap="RdBu", norm=mcolors.CenteredNorm(), interpolation="bilinear",
    )

    nodal_kw = dict(color="gray", lw=0.8, ls="--", alpha=0.5)

    # Panel 1: base wavefunction
    ax = axes[0]
    ax.imshow(base_vals, **imshow_kw)
    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_title(r"Base Wavefunction $\psi_\mathrm{base}$", fontsize=8)
    ax.set_xlabel("Particle 1", fontsize=8)
    ax.set_ylabel("Particle 2", fontsize=8)
    ax.tick_params(labelsize=7)

    # Panel 2: target wavefunction
    ax = axes[1]
    ax.imshow(flow_vals, **imshow_kw)
    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_title(r"Trained Wavefunction $\psi_\mathrm{target}$", fontsize=8)
    ax.set_xlabel("Particle 1", fontsize=8)
    ax.tick_params(labelsize=7)

    # Panel 3: vector field + trajectory
    ax = axes[2]

    # Streamplot coloured by speed
    speed = np.sqrt(V1**2 + V2**2) + 1e-10
    xs_np = np.array(xs_quiver)
    strm = ax.streamplot(
        xs_np, xs_np, V1, V2,
        color=speed, cmap="Blues", linewidth=0.8, density=1.2,
        arrowsize=0.8, arrowstyle="->",
        norm=mcolors.Normalize(vmin=0, vmax=np.percentile(speed, 95)),
    )
    strm.lines.set_zorder(1)
    strm.arrows.set_zorder(1)

    # Gradient trajectory: blue (z) -> orange (x)
    t = np.linspace(0, 1, len(traj_x1))
    pts = np.array([traj_x1, traj_x2]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="autumn_r", linewidth=1.8, zorder=3,
                        norm=mcolors.Normalize(vmin=0, vmax=1))
    lc.set_array(t[:-1])
    ax.add_collection(lc)

    # Endpoints
    ax.scatter([traj_x1[0]],  [traj_x2[0]],  color="C0", s=35, zorder=5,
               label=r"$z \sim \Pi_\mathrm{base}$", edgecolors="white", linewidths=0.5)
    ax.scatter([traj_x1[-1]], [traj_x2[-1]], color="C1", s=35, zorder=5,
               label=r"$x \sim \Pi_\mathrm{target}$", edgecolors="white", linewidths=0.5)

    # Trajectory legend proxy (LineCollection doesn't support label=)
    ax.plot([], [], color=plt.cm.autumn_r(0.5), linewidth=1.8, label=r"$y(t)$")

    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_xlim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_ylim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_aspect("equal")
    ax.set_title(r"Deep Sets Vector Field $v_\theta(y)$", fontsize=8)
    ax.set_xlabel("Particle 1", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

    # Ensure y ticks match x ticks on all panels
    ticks = axes[0].get_xticks()
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])

    fig.tight_layout()
    save_path = OUTPUT_DIR / "flow_1d.pdf"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"Saved to {save_path}")


def make_born_plot(flow_wf):
    """Three-panel figure like make_plot, but showing the Born distribution
    |psi|^2 (base and target) instead of the signed wavefunction."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_wf = flow_wf.base_wf
    cnf = flow_wf.bijector

    xs_grid = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, GRID_SIZE)
    xs_quiver = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, QUIVER_SIZE)

    print("Evaluating base wavefunction on grid...")
    base_born = np.array(evaluate_wf_grid(base_wf, xs_grid)) ** 2

    print("Evaluating target wavefunction on grid...")
    flow_born = np.array(evaluate_wf_grid(flow_wf, xs_grid)) ** 2

    print("Evaluating vector field on grid...")
    V1, V2 = evaluate_vf_grid(cnf, xs_quiver)
    V1, V2 = np.array(V1), np.array(V2)

    print("Computing trajectory...")
    z_traj = jnp.array([[0.0], [1.1]])  # [N=2, D=1] fixed starting point
    traj = np.array(get_trajectory(cnf, z_traj))  # [T, N, D]
    traj_x1 = traj[:, 0, 0]
    traj_x2 = traj[:, 1, 0]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    extent = [-PLOT_RANGE, PLOT_RANGE, -PLOT_RANGE, PLOT_RANGE]

    # Born density is non-negative: blue colormap from 0 up.
    imshow_kw = dict(
        origin="lower", extent=extent, aspect="equal",
        cmap="Blues", vmin=0.0, interpolation="bilinear",
    )

    nodal_kw = dict(color="gray", lw=0.8, ls="--", alpha=0.5)

    # Panel 1: base Born distribution
    ax = axes[0]
    ax.imshow(base_born, **imshow_kw)
    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_title(r"Base Born Distribution $|\psi_\mathrm{base}|^2$", fontsize=8)
    ax.set_xlabel("Particle 1", fontsize=8)
    ax.set_ylabel("Particle 2", fontsize=8)
    ax.tick_params(labelsize=7)

    # Panel 2: target Born distribution
    ax = axes[1]
    ax.imshow(flow_born, **imshow_kw)
    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_title(r"Trained Born Distribution $|\psi_\mathrm{target}|^2$", fontsize=8)
    ax.set_xlabel("Particle 1", fontsize=8)
    ax.tick_params(labelsize=7)

    # Panel 3: vector field + trajectory
    ax = axes[2]

    speed = np.sqrt(V1**2 + V2**2) + 1e-10
    xs_np = np.array(xs_quiver)
    strm = ax.streamplot(
        xs_np, xs_np, V1, V2,
        color=speed, cmap="Blues", linewidth=0.8, density=1.2,
        arrowsize=0.8, arrowstyle="->",
        norm=mcolors.Normalize(vmin=0, vmax=np.percentile(speed, 95)),
    )
    strm.lines.set_zorder(1)
    strm.arrows.set_zorder(1)

    t = np.linspace(0, 1, len(traj_x1))
    pts = np.array([traj_x1, traj_x2]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="autumn_r", linewidth=1.8, zorder=3,
                        norm=mcolors.Normalize(vmin=0, vmax=1))
    lc.set_array(t[:-1])
    ax.add_collection(lc)

    ax.scatter([traj_x1[0]],  [traj_x2[0]],  color="C0", s=35, zorder=5,
               label=r"$z \sim \Pi_\mathrm{base}$", edgecolors="white", linewidths=0.5)
    ax.scatter([traj_x1[-1]], [traj_x2[-1]], color="C1", s=35, zorder=5,
               label=r"$x \sim \Pi_\mathrm{target}$", edgecolors="white", linewidths=0.5)
    ax.plot([], [], color=plt.cm.autumn_r(0.5), linewidth=1.8, label=r"$y(t)$")

    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_xlim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_ylim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_aspect("equal")
    ax.set_title(r"Deep Sets Vector Field $v_\theta(y)$", fontsize=8)
    ax.set_xlabel("Particle 1", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

    # Ensure y ticks match x ticks on all panels
    ticks = axes[0].get_xticks()
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])

    fig.tight_layout()
    save_path = OUTPUT_DIR / "flow_1d_born.pdf"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {save_path}")


def make_splash_plot(flow_wf, num_trajectories=6):
    """Generate a tall, textless 3-panel figure for a presentation splash slide.

    Panels stack vertically, base wavefunction -> vector field with sample
    trajectories -> trained wavefunction, joined by arrows. No titles, axis
    labels, ticks, or legend.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_wf = flow_wf.base_wf
    cnf = flow_wf.bijector

    xs_grid = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, GRID_SIZE)
    xs_quiver = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, QUIVER_SIZE)

    print("Evaluating wavefunctions on grid...")
    base_vals = np.array(evaluate_wf_grid(base_wf, xs_grid))
    flow_vals = np.array(evaluate_wf_grid(flow_wf, xs_grid))

    print("Evaluating vector field on grid...")
    V1, V2 = evaluate_vf_grid(cnf, xs_quiver)
    V1, V2 = np.array(V1), np.array(V2)

    print(f"Computing {num_trajectories} trajectories...")
    z_starts = base_wf.sample(jax.random.PRNGKey(88), num_trajectories)
    trajectories = [np.array(get_trajectory(cnf, z_starts[j]))
                    for j in range(num_trajectories)]

    fig, axes = plt.subplots(3, 1, figsize=(2.4, 8.4))
    fig.subplots_adjust(hspace=0.10)
    extent = [-PLOT_RANGE, PLOT_RANGE, -PLOT_RANGE, PLOT_RANGE]

    imshow_kw = dict(
        origin="lower", extent=extent, aspect="equal",
        cmap="RdBu", norm=mcolors.CenteredNorm(), interpolation="bilinear",
    )
    nodal_kw = dict(color="gray", lw=0.8, ls="--", alpha=0.5)

    # Panel 1: base wavefunction
    axes[0].imshow(base_vals, **imshow_kw)
    axes[0].axline((0, 0), slope=1, **nodal_kw)

    # Panel 2: vector field with trajectories
    ax = axes[1]
    speed = np.sqrt(V1**2 + V2**2) + 1e-10
    xs_np = np.array(xs_quiver)
    strm = ax.streamplot(
        xs_np, xs_np, V1, V2,
        color=speed, cmap="Blues", linewidth=0.8, density=1.2,
        arrowsize=0.8, arrowstyle="->",
        norm=mcolors.Normalize(vmin=0, vmax=np.percentile(speed, 95)),
    )
    strm.lines.set_zorder(1)
    strm.arrows.set_zorder(1)

    for traj in trajectories:
        traj_x1 = traj[:, 0, 0]
        traj_x2 = traj[:, 1, 0]
        t = np.linspace(0, 1, len(traj_x1))
        pts = np.array([traj_x1, traj_x2]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="autumn_r", linewidth=1.8, zorder=3,
                            norm=mcolors.Normalize(vmin=0, vmax=1))
        lc.set_array(t[:-1])
        ax.add_collection(lc)
        ax.scatter([traj_x1[0]], [traj_x2[0]], color="C0", s=28, zorder=5,
                   edgecolors="white", linewidths=0.5)
        ax.scatter([traj_x1[-1]], [traj_x2[-1]], color="C1", s=28, zorder=5,
                   edgecolors="white", linewidths=0.5)

    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_xlim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_ylim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_aspect("equal")

    # Panel 3: trained wavefunction
    axes[2].imshow(flow_vals, **imshow_kw)
    axes[2].axline((0, 0), slope=1, **nodal_kw)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("0.6")

    # Arrows in the gaps between panels
    arrow_kw = dict(
        arrowstyle="-|>", color="black", linewidth=0.9,
        mutation_scale=8, shrinkA=0, shrinkB=0,
    )
    for upper, lower in ((axes[0], axes[1]), (axes[1], axes[2])):
        fig.add_artist(ConnectionPatch(
            xyA=(0.5, -0.045), coordsA=upper.transAxes,
            xyB=(0.5, 1.045), coordsB=lower.transAxes, **arrow_kw,
        ))

    save_path = OUTPUT_DIR / "flow_1d_splash.pdf"
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved to {save_path}")


def make_multi_trajectory_plot(flow_wf, num_trajectories=5):
    """Generate a single-panel figure: vector field with multiple trajectories."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cnf = flow_wf.bijector
    base_wf = flow_wf.base_wf

    xs_quiver = jnp.linspace(-PLOT_RANGE, PLOT_RANGE, QUIVER_SIZE)

    print("Evaluating vector field on grid...")
    V1, V2 = evaluate_vf_grid(cnf, xs_quiver)
    V1, V2 = np.array(V1), np.array(V2)

    print(f"Sampling {num_trajectories} starting points from base distribution...")
    z_starts = base_wf.sample(jax.random.PRNGKey(88), num_trajectories)

    print("Computing trajectories...")
    trajectories = [np.array(get_trajectory(cnf, z_starts[j])) for j in range(num_trajectories)]

    fig, ax = plt.subplots(1, 1, figsize=(3.0, 1.25))

    speed = np.sqrt(V1**2 + V2**2) + 1e-10
    xs_np = np.array(xs_quiver)
    strm = ax.streamplot(
        xs_np, xs_np, V1, V2,
        color=speed, cmap="Blues", linewidth=0.8, density=1.2,
        arrowsize=0.8, arrowstyle="->",
        norm=mcolors.Normalize(vmin=0, vmax=np.percentile(speed, 95)),
    )
    strm.lines.set_zorder(1)
    strm.arrows.set_zorder(1)

    nodal_kw = dict(color="gray", lw=0.8, ls="--", alpha=0.5)

    for j, traj in enumerate(trajectories):
        traj_x1 = traj[:, 0, 0]
        traj_x2 = traj[:, 1, 0]
        t = np.linspace(0, 1, len(traj_x1))
        pts = np.array([traj_x1, traj_x2]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="autumn_r", linewidth=1.8, zorder=3,
                            norm=mcolors.Normalize(vmin=0, vmax=1))
        lc.set_array(t[:-1])
        ax.add_collection(lc)
        ax.scatter([traj_x1[0]], [traj_x2[0]], color="C0", s=35, zorder=5,
                   marker="o", edgecolors="white", linewidths=0.5)
        ax.scatter([traj_x1[-1]], [traj_x2[-1]], color="C1", s=35, zorder=5,
                   marker="o", edgecolors="white", linewidths=0.5)

    # Legend proxies (one entry per color)
    ax.scatter([], [], color="C0", s=35, marker="o", edgecolors="white",
               linewidths=0.5, label=r"$z_j$")
    ax.scatter([], [], color="C1", s=35, marker="o", edgecolors="white",
               linewidths=0.5, label=r"$x_j$")
    ax.plot([], [], color=plt.cm.autumn_r(0.5), linewidth=1.8, label=r"$y(t)$")

    ax.axline((0, 0), slope=1, **nodal_kw)
    ax.set_xlim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_ylim(-PLOT_RANGE, PLOT_RANGE)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1.0, 0.5),
              framealpha=0.7)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save_path = OUTPUT_DIR / "flow_1d_trajectories.png"
    legend = ax.get_legend()
    fig.savefig(save_path, dpi=600, bbox_inches="tight", pad_inches=0.05,
                bbox_extra_artists=(legend,))
    plt.close(fig)
    print(f"Saved to {save_path}")


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    key, subkey = jax.random.split(key)
    flow_wf, energies = train_or_load(subkey)
    make_plot(flow_wf)
    make_born_plot(flow_wf)
    make_multi_trajectory_plot(flow_wf, num_trajectories=6)
    make_splash_plot(flow_wf, num_trajectories=6)
