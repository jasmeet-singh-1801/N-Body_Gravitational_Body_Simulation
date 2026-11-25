import numpy as np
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
    "explicit-euler": {
        "func": lambda *args, **kwargs: explicit_euler_integrator(*args, **kwargs),
        "name": "Explicit Euler"
    },
    "symplectic-euler": {
        "func": lambda *args, **kwargs: symplectic_euler_integrator(*args, **kwargs),
        "name": "Symplectic Euler"
    },
    "velocity-verlet": {
        "func": lambda *args, **kwargs: velocity_verlet_integrator(*args, **kwargs),
        "name": "Velocity Verlet"
    }
}

# Calculate the Hamiltonian of the System
def total_energy(n_vars, n_mass, time_steps, G=1, softening=0.0):
    n_mass = n_mass.reshape(-1, 1)  # (N, 1)
    kinetic_energy = np.zeros(time_steps)
    potential_energy = np.zeros(time_steps)

    for t in range(time_steps):
        p = n_vars[:, 1, :, t]  # (N, 3)
        kinetic_energy[t] = 0.5 * np.sum(np.sum(p**2, axis=1) / n_mass[:, 0])

        pos = n_vars[:, 0, :, t]  # (N, 3)
        diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N, N, 3)
        dist = np.linalg.norm(diff, axis=-1)  # (N, N)

        dist = np.hypot(dist, softening)  # same softened potential as the forces
        np.fill_diagonal(dist, np.inf)  # avoid division by zero

        pe_matrix = -G * (n_mass @ n_mass.T) / dist
        potential_energy[t] = np.sum(np.triu(pe_matrix, k=1))

    hamiltonian = kinetic_energy + potential_energy
    return hamiltonian, kinetic_energy, potential_energy


def calculate_jacobian_determinant_in_time(integrator_func, n_bodies, time_steps, dt, initial_state=None, masses=None, G=1.0, perturbation=1e-8, tolerance=1e-12, force_calculator=FORCE_CALCULATOR, softening=0.0):
    dim = 6 * n_bodies # 6 df per body (3 pos + 3 mom)

    m = masses if masses is not None else np.ones(n_bodies)

    if initial_state is not None:
        X_H_initial = initial_state.flatten()
    else:
        if n_bodies == 2:
            # q1, q2 separated; p1, p2 moderate
            q1 = np.array([-0.5, 0.0, 0.0])
            q2 = np.array([+0.5, 0.0, 0.0])
            p1 = np.array([0.0, +0.3, 0.0])
            p2 = np.array([0.0, -0.3, 0.0])
            X_H_initial = np.concatenate([q1, p1, q2, p2])
        else:
            X_H_initial = np.random.rand(dim) - 0.5

    # Create 6 df * n_bodies copies of the initial state
    dupe_states = np.tile(X_H_initial, (dim + 1, 1))

    # Scale the perturbation per component relative to state magnitude.
    nz = np.abs(X_H_initial[X_H_initial != 0])
    median_scale = np.median(nz) if len(nz) > 0 else 1.0
    scales = np.maximum(np.abs(X_H_initial), median_scale) * perturbation
    dupe_states[1:, :] += np.diag(scales)
    
    # Prepare storage for volume history
    determinants = np.zeros(time_steps)
    determinants[0] = 1.0 # Initial volume is 1.0
    
    # Change shape to be closer to n_vars (num_bodies, 2 variables - pos or momentum, 3 dimensions, time_steps)
    current_nvars = dupe_states.reshape(dim + 1, n_bodies, 2, 3)

    def step_forward(state_batch):
        all_nvars = np.zeros((dim + 1, n_bodies, 2, 3, 2))
        all_nvars[:, :, :, :, 0] = state_batch # Set initial state for each batch
        
        results = []
        for b in range(dim + 1):
            out = integrator_func(all_nvars[b], m, 2, dt=dt, G=G, show_progress=False, tolerance=tolerance, force_calculator=force_calculator, softening=softening) # Run for 1 step
            results.append(out[:, :, :, 1]) # Each output is (n_bodies, 2, 3) at t=1

        return np.array(results)
    
    for t in range(1, time_steps):
        propagated_nvars = step_forward(current_nvars)
        
        current_unperturbed_state = propagated_nvars[0].flatten()
        perturbed_states = propagated_nvars[1:].reshape(dim, -1) # Flatten perturbed states to (dim, dim) - each row is a perturbed state vector
        
        # Transpose to put change with respect to a given dimension in each column
        # Divide each column by its own perturbation scale (relative perturbation)
        jacobian = (perturbed_states - current_unperturbed_state).T / scales

        det = np.linalg.det(jacobian)
        determinants[t] = det

        unperturbed = propagated_nvars[0].flatten()
        new_states = np.tile(unperturbed, (dim + 1, 1))
        scales = np.maximum(np.abs(unperturbed), median_scale) * perturbation
        new_states[1:, :] += np.diag(scales)
        current_nvars = new_states.reshape(dim + 1, n_bodies, 2, 3)
        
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
    )
    
    # Compute energies
    h, k, p = total_energy(
        n_vars_out, n_mass, time_steps, G, softening
    )
    jacobian_determinants = np.full_like(h, 1.0)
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
                perturbation=1e-8,
                softening=softening,
                force_calculator=force_calculator,
            )
        except Exception as e:
            print(f"⚠ Jacobian determinant computation failed: {e}")
    else:
        jacobian_determinants = np.full_like(h, 1.0)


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
                dt=dt,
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
            print(f"⚠ Failed to save results: {e}")
    
    return {
        'n_vars': n_vars_out,
        'hamiltonian': h,
        'kinetic': k,
        'potential': p,
        'jacobian_determinants': jacobian_determinants
    }