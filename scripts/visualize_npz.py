"""
Visualize a saved simulation NPZ file.

Usage:
    python scripts/visualize_npz.py <path_to_npz_file> [options]

Examples:
    python scripts/visualize_npz.py outputs/results/sun-4planet-1moon_velocity-verlet.npz
    python scripts/visualize_npz.py outputs/results/sun-4planet-1moon_velocity-verlet.npz --no-animate
    python scripts/visualize_npz.py outputs/results/sun-4planet-1moon_velocity-verlet.npz --no-show
"""

import argparse
import numpy as np
from nbody_sim.utils import load_results_npz
from nbody_sim import graphing


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize a saved simulation NPZ file.")
    parser.add_argument("npz_file", type=str, help="Path to the .npz simulation file.")
    parser.add_argument(
        "--no-animate",
        action="store_true",
        help="Skip the 3D animation.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display plots, only save the files.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Override the output subdirectory name (default: derived from file stem).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # Load NPZ
    # ------------------------------------------------------------------
    print(f"Loading: {args.npz_file}")

    try:
        data, file_stem = load_results_npz(args.npz_file)
    except Exception as e:
        print(f"Error loading NPZ file: {e}")
        return

    n_vars = data["n_vars"]
    n_mass = data["masses"]
    dt = float(data["dt"])
    G = float(data["G"])
    time_steps = n_vars.shape[3]

    scenario = str(data.get("scenario", "unknown"))
    integrator = str(data.get("integrator", "unknown"))
    force_calculator = str(data.get("force_calculator", "unknown"))
    tolerance = float(data.get("tolerance", 0.0))

    hamiltonian = data.get("hamiltonian", None)
    kinetic_energy = data.get("kinetic_energy", None)
    potential_energy = data.get("potential_energy", None)
    jacobian_determinants = data.get("jacobian_determinants", None)

    run_name = scenario + '_' + integrator + '_' + force_calculator
    run_name = run_name.replace('-', '_')
    show_plots = not args.no_show
    do_animate = not args.no_animate

    print(f"  Scenario  : {scenario}")
    print(f"  Integrator: {integrator}")
    print(f"  Force Calculator: {force_calculator}")
    print(f"  Bodies    : {len(n_mass)}")
    print(f"  Time steps: {time_steps}  (dt={dt:.2e})")
    print(f"  Run name  : {run_name}")

    if hamiltonian is None:
        print("[warn] No energy data in file - conservation plot will be empty.")
        hamiltonian = np.zeros(time_steps)
        kinetic_energy = np.zeros(time_steps)
        potential_energy = np.zeros(time_steps)

    import nbody_sim.config as _cfg
    _original_animate = _cfg.ANIMATE
    _cfg.ANIMATE = do_animate

    try:
        graphing.create_visualizations(
            n_vars=n_vars,
            n_mass=n_mass,
            hamiltonian=hamiltonian,
            kinetic_energy=kinetic_energy,
            potential_energy=potential_energy,
            jacobian_determinants=jacobian_determinants,
            dt=dt,
            time_steps=time_steps,
            run_name=run_name,
            chosen_integrator=integrator,
            G=G,
            tolerance=tolerance,
            use_color_sequence=True,
            show_plots=show_plots,
        )
    finally:
        _cfg.ANIMATE = _original_animate


if __name__ == "__main__":
    main()
