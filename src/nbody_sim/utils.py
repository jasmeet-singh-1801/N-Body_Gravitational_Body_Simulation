import numpy as np
from pathlib import Path
from nbody_sim import config

# --------------------------------------------------
# Helpers: saving results
# --------------------------------------------------
def save_results_npz(
    *,
    out_dir: str,
    run_scenario: str,
    integrator: str,
    force_calculator: str,
    dt: float,
    G: float,
    tolerance: float,
    softening: float = 0.0,
    n_mass: np.ndarray,
    n_vars: np.ndarray,
    hamiltonian: np.ndarray | None = None,
    kinetic_energy: np.ndarray | None = None,
    potential_energy: np.ndarray | None = None,
    jacobian_determinants: np.ndarray | None = None,
):
    """
    Save simulation results to outputs/results as a single compressed .npz file.
    Stores metadata + arrays so plotting/analysis can be done later without rerunning.

    n_vars is expected to be shaped like:
      (n_bodies, n_components, n_dims, time_steps)
    which matches how it's used elsewhere in this script.
    """
    results_dir = Path(out_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    time_steps = n_vars.shape[-1]
    t = np.arange(time_steps) * dt

    file_name = (f"{run_scenario}_{integrator}_{force_calculator}.npz").replace('-', '_')
    file_path = results_dir / file_name

    payload = dict(
        t=t,
        dt=float(dt),
        G=float(G),
        scenario=str(run_scenario),
        integrator=str(integrator),
        force_calculator=str(force_calculator),
        tolerance=float(tolerance),
        softening=float(softening),
        masses=np.asarray(n_mass),
        n_vars=np.asarray(n_vars),
    )

    # Optional diagnostics (if provided)
    if hamiltonian is not None:
        payload["hamiltonian"] = np.asarray(hamiltonian)
    if kinetic_energy is not None:
        payload["kinetic_energy"] = np.asarray(kinetic_energy)
    if potential_energy is not None:
        payload["potential_energy"] = np.asarray(potential_energy)
    if jacobian_determinants is not None:
        payload["jacobian_determinants"] = np.asarray(jacobian_determinants)

    np.savez_compressed(file_path, **payload)
    print(f"[OK] Saved numerical results to: {file_path}")

# --------------------------------------------------
# Helpers: loading results
# --------------------------------------------------
def load_results_npz(file_path: str):
    """
    Load simulation results from a .npz file saved by save_results_npz.
    Returns a dict with all the arrays and metadata and the file stem.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {file_path}")

    data = np.load(file_path, allow_pickle=True)
    
    return dict(data), file_path.stem

def to_com_frame(masses, positions, momenta):
    """Shift positions and momenta so the centre of mass is at rest in the origin."""
    m = np.asarray(masses, dtype=float).ravel()
    q = np.asarray(positions, dtype=float)
    p = np.asarray(momenta, dtype=float)
    com = m @ q / m.sum()
    v_com = p.sum(axis=0) / m.sum()
    return q - com, p - m[:, None] * v_com


# --------------------------------------------------
# Helpers: perturbing scenarios
# --------------------------------------------------
def add_perturbation(n_vars: np.ndarray, pos_perturbation: float = 1e-6, mom_perturbation: float = 1e-6) -> dict:
    """
    Return a copy of nvars with random perturbations added.
    """
    n_vars_out = n_vars.copy()
    positions = n_vars_out[:, 0, :, 0]
    momenta = n_vars_out[:, 1, :, 0]

    # add noise to every entry
    noise_p = positions * (np.random.uniform(-pos_perturbation, pos_perturbation, positions.shape))
    noise_m = momenta * (np.random.uniform(-mom_perturbation, mom_perturbation, momenta.shape))

    n_vars_out[:, 0, :, 0] = positions + noise_p
    n_vars_out[:, 1, :, 0] = momenta + noise_m

    return n_vars_out

# --------------------------------------------------
# Helpers: nondimensionalization
# --------------------------------------------------
def nondimensionalize(positions: np.ndarray, momenta: np.ndarray, masses: np.ndarray, dt: float, length_scale=None, mass_scale=None, G=None):
    if G is None:
        G = config.GRAVITATIONAL_CONSTANT
    if mass_scale is None:
        # Total system mass
        mass_scale = float(np.sum(masses))
    if length_scale is None:
        # RMS distance from center of mass
        r_com = np.sum(masses[:, np.newaxis] * positions, axis=0) / mass_scale
        r_rel = positions - r_com
        length_scale = float(np.sqrt(np.mean(np.sum(r_rel**2, axis=1))))

    # Nondimensionalize positions
    positions /= length_scale

    # Nondimensionalize momenta
    momenta /= np.sqrt(G * mass_scale**3 / length_scale)

    # Nondimensionalize masses
    masses /= mass_scale

    # Nondimensionalize time step
    dt /= np.sqrt(length_scale**3 / (G * mass_scale))

    return positions, momenta, masses, dt, length_scale, mass_scale

# --------------------------------------------------
# Helpers: redimensionalization
# --------------------------------------------------
def dimensionalize(positions: np.ndarray, momenta: np.ndarray, masses: np.ndarray, dt: float, length_scale: float, mass_scale: float, G=None):
    if G is None:
        G = config.GRAVITATIONAL_CONSTANT

    positions *= length_scale
    momenta *= np.sqrt(G * mass_scale**3 / length_scale)
    masses *= mass_scale

    return positions, momenta, masses, dt
