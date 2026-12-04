"""
Make the plots and the animation again from a run saved by run_simulation.py, without rerunning it.

Usage:
    python scripts/visualize_npz.py outputs/results/star_3planets_moon_velocity_verlet_numba.npz
    python scripts/visualize_npz.py outputs/results/star_3planets_moon_velocity_verlet_numba.npz --no-animate --no-show
"""
import argparse

import numpy as np

from nbody_sim import graphing
from nbody_sim.utils import load_results_npz


def parse_args():
    parser = argparse.ArgumentParser(description="Plots and animation of a saved run.")
    parser.add_argument("npz_file", help="results file written by run_simulation.py")
    parser.add_argument("--no-animate", action="store_true", help="skip the animation")
    parser.add_argument("--no-show", action="store_true", help="save the figures without opening windows")
    parser.add_argument("--run-name", help="output folder name (default: scenario_integrator_force)")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading: {args.npz_file}")
    data, _ = load_results_npz(args.npz_file)

    n_vars = data["n_vars"]
    n_mass = data["masses"]
    dt = float(data["dt"])
    G = float(data["G"])
    time_steps = n_vars.shape[3]

    scenario = str(data.get("scenario", "unknown"))
    integrator = str(data.get("integrator", "unknown"))
    force_calculator = str(data.get("force_calculator", "unknown"))
    tolerance = float(data.get("tolerance", 0.0))

    hamiltonian = data.get("hamiltonian")
    kinetic_energy = data.get("kinetic_energy")
    potential_energy = data.get("potential_energy")
    jacobian_determinants = data.get("jacobian_determinants")
    run_name = args.run_name or f"{scenario}_{integrator}_{force_calculator}".replace('-', '_')

    print(f"  Scenario  : {scenario}")
    print(f"  Integrator: {integrator}")
    print(f"  Force     : {force_calculator}")
    print(f"  Bodies    : {len(n_mass)}")
    print(f"  Time steps: {time_steps}  (dt={dt:.2e})")
    print(f"  Run name  : {run_name}")

    if hamiltonian is None:
        print("  no energy data in the file, the conservation plot stays empty")
        hamiltonian = np.zeros(time_steps)
        kinetic_energy = np.zeros(time_steps)
        potential_energy = np.zeros(time_steps)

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
        force_calculator=force_calculator,
        G=G,
        tolerance=tolerance,
        show_plots=not args.no_show,
        animate=not args.no_animate,
    )


if __name__ == "__main__":
    main()
