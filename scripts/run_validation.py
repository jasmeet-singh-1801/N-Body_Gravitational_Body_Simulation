#!/usr/bin/env python3
"""
2-Body & 3-Body Exact Solutions

This script validates the numerical integrator against analytical solutions:
- 2-Body: Keplerian orbits (elliptical)
- 3-Body: Euler collinear configuration
- 3-Body: Lagrange equilateral configuration

All plots are saved in outputs/validation/

Usage:
    python scripts/run_validation.py              # Run all validations
    python scripts/run_validation.py --quick      # Quick test (fewer steps)
    python scripts/run_validation.py --no-show    # Save plots without displaying
"""
import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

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
from nbody_sim.config import G

# ANSI terminal colours
COLORS = {
    'HEADER': '\033[95m',
    'BLUE': '\033[94m',
    'YELLOW': '\033[93m',
    'END': '\033[0m',
    'BOLD': '\033[1m',
}

TAGS = {
    'SUCCESS': '[ok]  ',
    'FAIL': '[FAIL]',
    'WARNING': '[warn]',
    'INFO': '[info]',
}


def print_header(text: str):
    print(f"\n{COLORS['BOLD']}{COLORS['BLUE']}")
    print("="*80)
    print(f"  {text}")
    print("="*80)
    print(f"{COLORS['END']}")


def print_success(text: str):
    print(f"  {TAGS['SUCCESS']} {text}")


def print_warning(text: str):
    print(f"  {TAGS['WARNING']} {COLORS['YELLOW']}{text}{COLORS['END']}")


def print_info(text: str):
    print(f"  {TAGS['INFO']} {text}")


def print_progress(current: int, total: int, text: str):
    percentage = (current / total) * 100
    bar_length = 30
    filled = int(bar_length * current // total)
    bar = '█' * filled + '░' * (bar_length - filled)
    print(f"  [{bar}] {current}/{total} ({percentage:.1f}%) - {text}")


def create_two_body_initial_conditions(time_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    n_vars = np.zeros((2, 2, 3, time_steps))
    masses = np.array([1.0, 1.0])

    # separation 1 and relative speed 0.6: eccentricity 0.82, a demanding pericentre passage
    n_vars[0, 0, 0, 0] = 0.5   # body1 x
    n_vars[0, 0, 1, 0] = 0.0   # body1 y
    n_vars[1, 0, 0, 0] = -0.5  # body2 x
    n_vars[1, 0, 1, 0] = 0.0   # body2 y

    n_vars[0, 1, 1, 0] = 0.3   # body1 momentum y
    n_vars[1, 1, 1, 0] = -0.3  # body2 momentum y

    return n_vars, masses


def create_euler_initial_conditions(time_steps: int, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    from nbody_sim.analytics.three_body import EulerCollinearSolution

    masses = np.array([10.0, 1.0, 5.0])
    solver = EulerCollinearSolution()

    n_vars_full = solver.generate_analytical_trajectory(masses, 2.0, G, time_steps, dt)

    n_vars = np.zeros((3, 2, 3, time_steps))
    n_vars[:, :, :, 0] = n_vars_full[:, :, :, 0]

    return n_vars, masses


def create_lagrange_initial_conditions(time_steps: int, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    from nbody_sim.analytics.three_body import EquilateralTriangleSolution

    masses = np.array([1.0, 1.0, 1.0])
    solver = EquilateralTriangleSolution()

    n_vars_full = solver.generate_analytical_trajectory(masses, 1.0, G, time_steps, dt)

    n_vars = np.zeros((3, 2, 3, time_steps))
    n_vars[:, :, :, 0] = n_vars_full[:, :, :, 0]

    return n_vars, masses


def run_two_body_validation(
    time_steps: int,
    dt: float,
    output_dir: Path,
    show_plots: bool,
    quick: bool = False
) -> Dict:
    print_header(" 2-BODY: Keplerian Orbit Validation")

    start_time = time.time()

    print_info("Generating initial conditions...")
    n_vars, masses = create_two_body_initial_conditions(time_steps)
    print_success(f"Masses: {masses}")

    print_info("Running numerical simulation and comparing with analytical solution...")
    data = generate_comparison_data(
        n_bodies=2,
        solver_type='two_body',
        masses=masses,
        initial_conditions=n_vars,
        G=G,
        dt=dt,
        time_steps=time_steps,
        integrator_func=simulation.velocity_verlet_integrator,
        integrator_args={'tolerance': 0.05}
    )

    print_info("Generating error analysis plot...")
    plot_error_analysis_comprehensive(
        data,
        save_path=output_dir / "01_two_body_error_analysis.png",
        show=show_plots
    )
    print_success("Error analysis plot saved")

    print_info("Generating Kepler's laws verification plot...")
    plot_kepler_laws_verification(
        data,
        save_path=output_dir / "02_two_body_kepler_verification.png",
        show=show_plots
    )
    print_success("Kepler's laws verification saved")

    elapsed = time.time() - start_time
    print_success(f"2-Body validation completed in {elapsed:.2f} seconds")

    return data


def run_euler_validation(
    time_steps: int,
    dt: float,
    output_dir: Path,
    show_plots: bool,
    quick: bool = False
) -> Dict:
    print_header("3-BODY: Euler Collinear Validation")

    start_time = time.time()

    print_info("Generating initial conditions...")
    n_vars, masses = create_euler_initial_conditions(time_steps, dt)
    print_success(f"Masses: {masses}")

    print_info("Running numerical simulation and comparing with analytical solution...")
    data = generate_comparison_data(
        n_bodies=3,
        solver_type='euler_collinear',
        masses=masses,
        initial_conditions=n_vars,
        G=G,
        dt=dt,
        time_steps=time_steps,
        integrator_func=simulation.velocity_verlet_integrator,
        integrator_args={'tolerance': 0.05},
        R=2.0
    )

    print_info("Generating error analysis plot...")
    plot_error_analysis_comprehensive(
        data,
        save_path=output_dir / "03_euler_error_analysis.png",
        show=show_plots
    )
    print_success("Error analysis plot saved")

    elapsed = time.time() - start_time
    print_success(f"Euler validation completed in {elapsed:.2f} seconds")

    return data


def run_lagrange_validation(
    time_steps: int,
    dt: float,
    output_dir: Path,
    show_plots: bool,
    quick: bool = False
) -> Dict:
    print_header("3-BODY: Lagrange Equilateral Validation")

    start_time = time.time()

    print_info("Generating initial conditions...")
    n_vars, masses = create_lagrange_initial_conditions(time_steps, dt)
    print_success(f"Masses: {masses}")

    print_info("Running numerical simulation and comparing with analytical solution...")
    data = generate_comparison_data(
        n_bodies=3,
        solver_type='lagrange_equilateral',
        masses=masses,
        initial_conditions=n_vars,
        G=G,
        dt=dt,
        time_steps=time_steps,
        integrator_func=simulation.velocity_verlet_integrator,
        integrator_args={'tolerance': 0.05},
        d=1.0
    )

    print_info("Generating error analysis plot...")
    plot_error_analysis_comprehensive(
        data,
        save_path=output_dir / "04_lagrange_error_analysis.png",
        show=show_plots
    )
    print_success("Error analysis plot saved")

    elapsed = time.time() - start_time
    print_success(f"Lagrange validation completed in {elapsed:.2f} seconds")

    return data


def run_convergence_study_2body(
    output_dir: Path,
    show_plots: bool,
    quick: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    print_header(" 2-BODY: Convergence Study (2nd Order Verification)")

    start_time = time.time()

    # same total time for every dt. dt >= 0.02 does not resolve the pericentre
    # passage (r = 0.1, v = 6) and destroys the orbit, so no order can be measured there
    t_total = 10.0
    if quick:
        dt_values = [0.01, 0.005, 0.0025]
    else:
        dt_values = [0.01, 0.005, 0.0025, 0.00125, 0.000625]
    time_steps_list = [round(t_total / dt) + 1 for dt in dt_values]

    errors = []
    total = len(dt_values)

    for i, (dt, steps) in enumerate(zip(dt_values, time_steps_list), 1):
        print_progress(i, total, f"Testing dt = {dt:.4f}")

        n_vars, masses = create_two_body_initial_conditions(steps)

        data = generate_comparison_data(
            n_bodies=2,
            solver_type='two_body',
            masses=masses,
            initial_conditions=n_vars,
            G=G,
            dt=dt,
            time_steps=steps,
            integrator_func=simulation.velocity_verlet_integrator,
            integrator_args={'tolerance': 0.05}
        )

        error = np.mean(data['position_error'][:, -1])
        errors.append(error)

    log_dt = np.log(dt_values)
    log_error = np.log(errors)
    observed_order = np.polyfit(log_dt, log_error, 1)[0]

    print_info("Generating convergence plot...")
    plot_error_convergence(
        dt_values, errors,
        expected_order=2.0,
        solver_name="Velocity Verlet (2-Body)",
        save_path=output_dir / "05_two_body_convergence.png",
        show=show_plots
    )

    if abs(observed_order - 2.0) < 0.2:
        print_success(f"Observed order of accuracy: {observed_order:.2f} (expected 2.0)")
    else:
        print_warning(f"Observed order of accuracy: {observed_order:.2f}, expected 2.0")

    elapsed = time.time() - start_time
    print_success(f"Convergence study completed in {elapsed:.2f} seconds")

    return dt_values, errors


def run_comparison_plot(
    two_body_data: Dict,
    three_body_data: Dict,
    output_dir: Path,
    show_plots: bool
):
    print_header("2-BODY vs 3-BODY Comparison")

    plot_error_comparison(
        two_body_data,
        three_body_data,
        save_path=output_dir / "06_two_vs_three_body_comparison.png",
        show=show_plots
    )
    print_success("Comparison plot saved")


def print_summary(
    results: Dict,
    output_dir: Path,
    elapsed_time: float,
    quick: bool,
    show_plots: bool
):
    print_header("VALIDATION SUMMARY")

    print(f"  Total time: {elapsed_time:.2f} seconds")
    print(f"  Quick mode: {'Yes' if quick else 'No'}")
    print(f"  Plots displayed: {'Yes' if show_plots else 'No'}")
    print()

    print(f"  Files saved to: {output_dir.absolute()}")
    print("\n  Generated plots:")

    files = [
        "01_two_body_error_analysis.png",
        "02_two_body_kepler_verification.png",
        "03_euler_error_analysis.png",
        "04_lagrange_error_analysis.png",
        "05_two_body_convergence.png",
        "06_two_vs_three_body_comparison.png"
    ]

    for file in files:
        file_path = output_dir / file
        if file_path.exists():
            print(f"    written      {file}")
        else:
            print(f"    not written  {file}")

    print()

    # rating from the mean relative energy error |E(t) - E0| / |E0|
    print("  Energy conservation (mean relative energy error over the run):")
    for key, name in [('two_body', '2-body Kepler'), ('euler', 'Euler 3-body'), ('lagrange', 'Lagrange 3-body')]:
        if key in results:
            print(f"    {name:16s} {energy_rating(np.mean(results[key]['energy_error']))[1]}")

    print("\n  Validation complete.")


def main():
    parser = argparse.ArgumentParser(
        description='2-Body & 3-Body Exact Solutions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_validation.py              # Run all validations
  python scripts/run_validation.py --quick      # Quick test (fewer steps)
  python scripts/run_validation.py --no-show    # Save plots without displaying
  python scripts/run_validation.py --steps 1000 # More time steps
        """
    )

    parser.add_argument('--quick', action='store_true',
                       help='Quick mode (fewer time steps for testing)')
    parser.add_argument('--no-show', action='store_true',
                       help='Save plots without displaying them')
    parser.add_argument('--dt', type=float, default=0.01,
                       help='Time step size (default: 0.01)')
    parser.add_argument('--steps', type=int, default=500,
                       help='Number of time steps (default: 500)')
    parser.add_argument('--skip-2body', action='store_true',
                       help='Skip 2-body validation')
    parser.add_argument('--skip-convergence', action='store_true',
                       help='Skip convergence study')

    args = parser.parse_args()

    # Setup output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"outputs/validation/run_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print header
    print(f"\n{COLORS['BOLD']}{COLORS['HEADER']}")
    print("=" * 40)
    print("2-Body & 3-Body Exact Solutions")
    print("=" * 40)
    print(f"{COLORS['END']}")

    # Configuration
    time_steps = min(200, args.steps) if args.quick else args.steps
    dt = args.dt
    show_plots = not args.no_show

    print(f"\n{TAGS['INFO']} Configuration:")
    print(f"    Time steps: {time_steps}")
    print(f"    dt: {dt}")
    print(f"    Output directory: {output_dir}")
    print(f"    Quick mode: {'Yes' if args.quick else 'No'}")
    print(f"    Show plots: {'Yes' if show_plots else 'No'}")

    start_time = time.time()
    results = {}

    try:
        # Run 2-body validation (unless skipped)
        if not args.skip_2body:
            results['two_body'] = run_two_body_validation(
                time_steps, dt, output_dir, show_plots, args.quick
            )

        # Run Euler 3-body validation
        results['euler'] = run_euler_validation(
            time_steps, dt, output_dir, show_plots, args.quick
        )

        # Run Lagrange 3-body validation
        results['lagrange'] = run_lagrange_validation(
            time_steps, dt, output_dir, show_plots, args.quick
        )

        # Run convergence study (unless skipped)
        if not args.skip_convergence and not args.skip_2body:
            run_convergence_study_2body(output_dir, show_plots, args.quick)

        # Generate comparison plot if we have both types
        if not args.skip_2body and 'two_body' in results and 'euler' in results:
            run_comparison_plot(
                results['two_body'],
                results['euler'],
                output_dir,
                show_plots
            )

        elapsed_time = time.time() - start_time

        # Print summary
        print_summary(results, output_dir, elapsed_time, args.quick, show_plots)

    except KeyboardInterrupt:
        print(f"\n{TAGS['WARNING']} Validation interrupted by user")
    except Exception as e:
        print(f"\n{TAGS['FAIL']} Error during validation: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())