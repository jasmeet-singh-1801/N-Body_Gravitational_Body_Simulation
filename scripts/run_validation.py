"""
Velocity Verlet against exact solutions: a Kepler orbit (two bodies, e = 0.82) with a convergence study,
and Euler's collinear and Lagrange's equilateral three-body solutions. Figures go to
outputs/validation/run_<timestamp>/.

Usage:
    python scripts/run_validation.py
    python scripts/run_validation.py --quick --no-show
    python scripts/run_validation.py --steps 1000 --skip-convergence
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from nbody_sim import simulation
from nbody_sim.analytics.error_analysis import (
    energy_rating,
    generate_comparison_data,
    plot_error_analysis_comprehensive,
    plot_error_comparison,
    plot_error_convergence,
    plot_kepler_laws_verification,
)
from nbody_sim.analytics.three_body import EquilateralTriangleSolution, EulerCollinearSolution
from nbody_sim.config import G

FILES = {
    "two_body": "01_two_body_error_analysis.png",
    "kepler": "02_two_body_kepler_verification.png",
    "euler": "03_euler_error_analysis.png",
    "lagrange": "04_lagrange_error_analysis.png",
    "convergence": "05_two_body_convergence.png",
    "comparison": "06_two_vs_three_body_comparison.png",
}


def create_two_body_initial_conditions(time_steps):
    # separation 1 and relative speed 0.6: eccentricity 0.82, a demanding pericentre passage
    n_vars = np.zeros((2, 2, 3, time_steps))
    n_vars[:, 0, 0, 0] = [0.5, -0.5]
    n_vars[:, 1, 1, 0] = [0.3, -0.3]
    return n_vars, np.array([1.0, 1.0])


def _initial_state(solution, masses, size, time_steps, dt):
    n_vars = np.zeros((3, 2, 3, time_steps))
    n_vars[..., 0] = solution.generate_analytical_trajectory(masses, size, G, time_steps, dt)[..., 0]
    return n_vars, masses


def create_euler_initial_conditions(time_steps, dt=0.01):
    return _initial_state(EulerCollinearSolution(), np.array([10.0, 1.0, 5.0]), 2.0, time_steps, dt)


def create_lagrange_initial_conditions(time_steps, dt=0.01):
    return _initial_state(EquilateralTriangleSolution(), np.array([1.0, 1.0, 1.0]), 1.0, time_steps, dt)


def compare(solver_type, n_vars, masses, time_steps, dt, **solver_params):
    return generate_comparison_data(
        n_bodies=len(masses), solver_type=solver_type, masses=masses, initial_conditions=n_vars, G=G, dt=dt,
        time_steps=time_steps, integrator_func=simulation.velocity_verlet_integrator,
        integrator_args={"tolerance": 0.05}, **solver_params)


def convergence_study(output_dir, show, quick):
    """Final position error at fixed total time against dt; velocity Verlet should give order 2."""
    # dt >= 0.02 does not resolve the pericentre passage (r = 0.1, v = 6), so no order can be measured there
    t_total = 10.0
    dt_values = [0.01, 0.005, 0.0025] if quick else [0.01, 0.005, 0.0025, 0.00125, 0.000625]
    errors = []
    for dt in dt_values:
        steps = round(t_total / dt) + 1
        data = compare("two_body", *create_two_body_initial_conditions(steps), steps, dt)
        errors.append(np.mean(data["position_error"][:, -1]))
        print(f"  dt = {dt:.6f}: final position error {errors[-1]:.2e}")
    order = np.polyfit(np.log(dt_values), np.log(errors), 1)[0]
    print(f"  observed order {order:.2f} (expected 2)")
    plot_error_convergence(dt_values, errors, expected_order=2.0, solver_name="Velocity Verlet (2-Body)",
                           save_path=output_dir / FILES["convergence"], show=show)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--quick", action="store_true", help="at most 200 steps, shorter convergence study")
    parser.add_argument("--no-show", action="store_true", help="save the figures without opening windows")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--skip-2body", action="store_true", help="only the three-body solutions")
    parser.add_argument("--skip-convergence", action="store_true")
    args = parser.parse_args()

    output_dir = Path(f"outputs/validation/run_{datetime.now():%Y%m%d_%H%M%S}")
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = min(200, args.steps) if args.quick else args.steps
    dt, show = args.dt, not args.no_show
    print(f"{steps} steps, dt = {dt}, figures in {output_dir}")
    t0 = time.perf_counter()

    results = {}
    if not args.skip_2body:
        print("\nTwo-body Kepler orbit")
        results["two_body"] = compare("two_body", *create_two_body_initial_conditions(steps), steps, dt)
        plot_error_analysis_comprehensive(results["two_body"], save_path=output_dir / FILES["two_body"], show=show)
        plot_kepler_laws_verification(results["two_body"], save_path=output_dir / FILES["kepler"], show=show)

    print("\nEuler's collinear solution")
    results["euler"] = compare("euler_collinear", *create_euler_initial_conditions(steps, dt), steps, dt, R=2.0)
    plot_error_analysis_comprehensive(results["euler"], save_path=output_dir / FILES["euler"], show=show)

    print("\nLagrange's equilateral solution")
    results["lagrange"] = compare("lagrange_equilateral", *create_lagrange_initial_conditions(steps, dt), steps, dt,
                                  d=1.0)
    plot_error_analysis_comprehensive(results["lagrange"], save_path=output_dir / FILES["lagrange"], show=show)

    if not args.skip_2body:
        if not args.skip_convergence:
            print("\nConvergence study")
            convergence_study(output_dir, show, args.quick)
        plot_error_comparison(results["two_body"], results["euler"], save_path=output_dir / FILES["comparison"],
                              show=show)

    print(f"\nDone in {time.perf_counter() - t0:.1f} s. Mean relative energy error:")
    for key, name in [("two_body", "2-body Kepler"), ("euler", "Euler 3-body"), ("lagrange", "Lagrange 3-body")]:
        if key in results:
            print(f"  {name:16s} {energy_rating(np.mean(results[key]['energy_error']))[1]}")
    written = [f for f in FILES.values() if (output_dir / f).exists()]
    print(f"{len(written)} figures written to {output_dir}")


if __name__ == "__main__":
    main()
