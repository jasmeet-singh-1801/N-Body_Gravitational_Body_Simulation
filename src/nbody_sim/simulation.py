import numpy as np
from numba import njit

from nbody_sim import config
from nbody_sim.config import FORCE_CALCULATOR
from nbody_sim.integrators import (
    velocity_verlet_integrator,
    symplectic_euler_integrator,
    explicit_euler_integrator,
)

# --------------------------------------------------------
# Numerical Integrators
# --------------------------------------------------------

INTEGRATORS = {
    "explicit-euler": {"func": explicit_euler_integrator, "name": "Explicit Euler"},
    "symplectic-euler": {"func": symplectic_euler_integrator, "name": "Symplectic Euler"},
    "velocity-verlet": {"func": velocity_verlet_integrator, "name": "Velocity Verlet"},
}

@njit(cache=True)
def _potential_energy(pos, m, G, softening):
    """Exact softened potential energy, sum over all pairs."""
    total = 0.0
    eps2 = softening * softening
    for i in range(pos.shape[0]):
        for j in range(i + 1, pos.shape[0]):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            dz = pos[i, 2] - pos[j, 2]
            total -= G * m[i] * m[j] / np.sqrt(dx * dx + dy * dy + dz * dz + eps2)
    return total


# Calculate the Hamiltonian of the System
def total_energy(n_vars, n_mass, time_steps, G=1, softening=0.0):
    n_mass = n_mass.reshape(-1, 1)  # (N, 1)
    kinetic_energy = np.zeros(time_steps)
    potential_energy = np.zeros(time_steps)

    for t in range(time_steps):
        p = n_vars[:, 1, :, t]  # (N, 3)
        kinetic_energy[t] = 0.5 * np.sum(np.sum(p**2, axis=1) / n_mass[:, 0])

        pos = n_vars[:, 0, :, t]  # (N, 3)
        if len(pos) > 500:
            # pairwise loop without the (N, N, 3) array, 600 MB at N = 5000
            potential_energy[t] = _potential_energy(np.ascontiguousarray(pos), n_mass[:, 0], G, softening)
            continue
        diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N, N, 3)
        dist = np.linalg.norm(diff, axis=-1)  # (N, N)

        dist = np.hypot(dist, softening)  # same softened potential as the forces
        np.fill_diagonal(dist, np.inf)  # avoid division by zero

        pe_matrix = -G * (n_mass @ n_mass.T) / dist
        potential_energy[t] = np.sum(np.triu(pe_matrix, k=1))

    hamiltonian = kinetic_energy + potential_energy
    return hamiltonian, kinetic_energy, potential_energy


def calculate_jacobian_determinant_in_time(integrator_func, n_bodies, time_steps, dt, initial_state=None, masses=None, G=1.0, perturbation=1e-5, tolerance=1e-12, force_calculator=FORCE_CALCULATOR, softening=0.0, central=True, frozen_bodies=None, save_every=1):
    """
    det of the one-step Jacobian d(x_{t+1})/d(x_t) along the trajectory, by finite differences.
    The product over all steps is the change of phase-space volume (1 for symplectic integrators).

    central differences with relative step 1e-5 by default: error O(h^2) + O(eps/h).
    forward differences with 1e-8 were dominated by round-off (~1e-8 per step).
    """
    dim = 6 * n_bodies # 6 df per body (3 pos + 3 mom)

    m = masses if masses is not None else np.ones(n_bodies)

    if initial_state is not None:
        x = np.asarray(initial_state, dtype=float).flatten()
    else:
        if n_bodies == 2:
            # q1, q2 separated; p1, p2 moderate
            q1 = np.array([-0.5, 0.0, 0.0])
            q2 = np.array([+0.5, 0.0, 0.0])
            p1 = np.array([0.0, +0.3, 0.0])
            p2 = np.array([0.0, -0.3, 0.0])
            x = np.concatenate([q1, p1, q2, p2])
        else:
            x = np.random.rand(dim) - 0.5

    # perturbation per component, relative to its size (median for zero entries)
    nz = np.abs(x[x != 0])
    median_scale = np.median(nz) if len(nz) > 0 else 1.0

    def step_forward(states):
        # one integrator step for each row of states
        nv = np.zeros((len(states), n_bodies, 2, 3, 2))
        nv[..., 0] = states.reshape(len(states), n_bodies, 2, 3)
        return np.array([
            integrator_func(nv[b], m, 2, dt=dt, G=G, show_progress=False, tolerance=tolerance,
                            force_calculator=force_calculator, softening=softening,
                            frozen_bodies=frozen_bodies, save_every=save_every)[..., 1].ravel()
            for b in range(len(states))
        ])

    determinants = np.ones(time_steps)
    for t in range(1, time_steps):
        scales = np.maximum(np.abs(x), median_scale) * perturbation
        shifts = np.diag(scales)
        if central:
            out = step_forward(np.vstack([x, x + shifts, x - shifts]))
            jacobian = (out[1:dim + 1] - out[dim + 1:]).T / (2 * scales)
        else:
            out = step_forward(np.vstack([x, x + shifts]))
            jacobian = (out[1:] - out[0]).T / scales
        determinants[t] = np.linalg.det(jacobian)
        x = out[0]

    return determinants

# --------------------------------------------------------
# Propagate the system state in time with given integrator
# --------------------------------------------------------
def propagate_state(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    dt: float,
    G: float,
    tolerance: float,
    save_results: bool = True,
    skip_jacobian: bool = False,
    is_perturbed: bool = False,
    softening: float = 0.0,
    frozen_bodies: list | None = None,
    save_every: int = 1,
    integrator_name: str | None = None,
    force_calculator: str | None = None,
    scenario: str | None = None,
) -> dict:
    """
    Propagate the system state with specified integrator and return results.
    Integrator, force calculator and scenario name default to config.
    """
    integrator_name = integrator_name or config.CHOSEN_INTEGRATOR
    force_calculator = force_calculator or config.FORCE_CALCULATOR
    integrator = INTEGRATORS.get(integrator_name, None)
    if integrator is None:
        raise ValueError(f"Unknown integrator: {integrator_name}. Valid options are: {list(INTEGRATORS.keys())}")
    
    time_steps = n_vars.shape[3]

    print(f"\n  Running {integrator['name']}...")
    
    n_vars_out = integrator['func'](
        n_vars.copy(),
        n_mass,
        time_steps=time_steps,
        dt=dt,
        G=G,
        tolerance=tolerance,
        softening=softening,
        force_calculator=force_calculator,
        frozen_bodies=frozen_bodies,
        save_every=save_every,
    )
    
    # Compute energies
    h, k, p = total_energy(
        n_vars_out, n_mass, time_steps, G, softening
    )
    jacobian_determinants = None  # not computed
    if not skip_jacobian and len(n_mass) > config.JACOBIAN_MAX_BODIES:
        print(f"  Jacobian skipped: {len(n_mass)} bodies > JACOBIAN_MAX_BODIES ({config.JACOBIAN_MAX_BODIES})")
        skip_jacobian = True
    work = (time_steps - 1) * save_every * (12 * len(n_mass) + 1)
    if not skip_jacobian and work > config.JACOBIAN_MAX_WORK:
        print(f"  Jacobian skipped: {work:.1e} integrator steps > JACOBIAN_MAX_WORK ({config.JACOBIAN_MAX_WORK:.0e})")
        skip_jacobian = True
    if not skip_jacobian:
        try:
            initial_state = n_vars_out[:, :, :, 0]
            jacobian_determinants = calculate_jacobian_determinant_in_time(
                integrator_func=integrator['func'],
                n_bodies=len(n_mass),
                time_steps=time_steps,
                dt=dt,
                tolerance=tolerance,
                initial_state=initial_state,
                masses=n_mass,
                G=G,
                softening=softening,
                force_calculator=force_calculator,
                frozen_bodies=frozen_bodies,
                save_every=save_every,
            )
        except Exception as e:
            print(f"Warning: Jacobian determinant computation failed: {e}")


    if save_results:
        try:
            from nbody_sim.utils import save_results_npz
            run_scenario = scenario or config.DEFAULT_SCENARIO
            if is_perturbed:
                run_scenario = 'perturbed_' + run_scenario
            save_results_npz(
                out_dir=config.OUTPUT_DIR,
                run_scenario=run_scenario,
                integrator=integrator_name,
                force_calculator=force_calculator,
                dt=dt * save_every,
                save_every=save_every,
                G=G,
                tolerance=tolerance,
                softening=softening,
                n_mass=n_mass,
                n_vars=n_vars_out,
                hamiltonian=h,
                kinetic_energy=k,
                potential_energy=p,
                jacobian_determinants=jacobian_determinants
            )
        except Exception as e:
            print(f"Warning: failed to save results: {e}")
    
    return {
        'n_vars': n_vars_out,
        'hamiltonian': h,
        'kinetic': k,
        'potential': p,
        'jacobian_determinants': jacobian_determinants
    }