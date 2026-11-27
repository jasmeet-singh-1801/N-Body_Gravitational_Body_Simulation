from pathlib import Path

import numpy as np

from nbody_sim import config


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
    save_every: int = 1,
    n_mass: np.ndarray,
    n_vars: np.ndarray,
    hamiltonian: np.ndarray | None = None,
    kinetic_energy: np.ndarray | None = None,
    potential_energy: np.ndarray | None = None,
    jacobian_determinants: np.ndarray | None = None,
):
    """
    Save the run to <out_dir>/results/<scenario>_<integrator>_<force>.npz with its parameters,
    so plots can be made again later (scripts/visualize_npz.py) without rerunning.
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
        save_every=int(save_every),
        masses=np.asarray(n_mass),
        n_vars=np.asarray(n_vars),
    )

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


def load_results_npz(file_path: str):
    """Arrays and parameters saved by save_results_npz as a dict, and the file stem."""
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


def add_perturbation(n_vars: np.ndarray, pos_perturbation: float = 1e-6, mom_perturbation: float = 1e-6) -> np.ndarray:
    """Copy of n_vars with every initial coordinate and momentum changed by a random relative amount."""
    n_vars_out = n_vars.copy()
    positions = n_vars_out[:, 0, :, 0]
    momenta = n_vars_out[:, 1, :, 0]

    noise_p = positions * (np.random.uniform(-pos_perturbation, pos_perturbation, positions.shape))
    noise_m = momenta * (np.random.uniform(-mom_perturbation, mom_perturbation, momenta.shape))

    n_vars_out[:, 0, :, 0] = positions + noise_p
    n_vars_out[:, 1, :, 0] = momenta + noise_m

    return n_vars_out


def nondimensionalize(positions: np.ndarray, momenta: np.ndarray, masses: np.ndarray, dt: float, length_scale=None,
                      mass_scale=None, G=None):
    """
    SI values to units with G = 1: lengths in length_scale, masses in mass_scale, time in
    sqrt(length_scale^3 / (G mass_scale)). Defaults: total mass and RMS distance from the centre of mass.
    positions, momenta and masses are divided in place.
    """
    if G is None:
        G = config.GRAVITATIONAL_CONSTANT
    if mass_scale is None:
        mass_scale = float(np.sum(masses))
    if length_scale is None:
        r_com = np.sum(masses[:, np.newaxis] * positions, axis=0) / mass_scale
        r_rel = positions - r_com
        length_scale = float(np.sqrt(np.mean(np.sum(r_rel**2, axis=1))))

    positions /= length_scale
    momenta /= np.sqrt(G * mass_scale**3 / length_scale)
    masses /= mass_scale
    dt /= np.sqrt(length_scale**3 / (G * mass_scale))

    return positions, momenta, masses, dt, length_scale, mass_scale
