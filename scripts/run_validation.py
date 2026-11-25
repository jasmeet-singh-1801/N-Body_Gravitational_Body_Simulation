#!/usr/bin/env python3
"""
2-Body & 3-Body Exact Solutions

This script validates the numerical integrator against analytical solutions:
- 2-Body: Keplerian orbits (elliptical)
- 3-Body: Euler collinear configuration
- 3-Body: Lagrange equilateral configuration

All plots are saved with professional styling in outputs/validation/

Usage:
    python scripts/run_validation.py              # Run all validations
    python scripts/run_validation.py --quick      # Quick test (fewer steps)
    python scripts/run_validation.py --no-show    # Save plots without displaying
"""
import argparse
import numpy as np
from pathlib import Path
import time
from datetime import datetime
from typing import Dict, Tuple

from nbody_sim import simulation
from nbody_sim.config import G
from nbody_sim.analytics.error_analysis import (
    generate_comparison_data,
    plot_error_analysis_comprehensive,
    plot_kepler_laws_verification,
    plot_error_comparison,
    plot_error_convergence,
)


# ============================================================================
# CONFIGURATION & STYLING
# ============================================================================

class ValidationConfig:
    """Configuration for validation runs."""
    
    # Color scheme for console output
    COLORS = {
        'HEADER': '\033[95m',
        'BLUE': '\033[94m',
        'GREEN': '\033[92m',
        'YELLOW': '\033[93m',
        'RED': '\033[91m',
        'END': '\033[0m',
        'BOLD': '\033[1m'
    }
    
    # Emoji indicators
    EMOJI = {
        'SUCCESS': '✅',
        'FAIL': '❌',
        'WARNING': '⚠️ ',
        'INFO': '📌',
        'TIME': '⏱️',
        'PLOT': '📊',
        'ROCKET': '🚀',
        'STAR': '🌟',
        'CHECK': '✔️',
        'CROSS': '✖️'
    }


def print_header(text: str):
    """Print a formatted header."""
    print(f"\n{ValidationConfig.COLORS['BOLD']}{ValidationConfig.COLORS['BLUE']}")
    print("="*80)
    print(f"  {text}")
    print("="*80)
    print(f"{ValidationConfig.COLORS['END']}")


def print_success(text: str):
    """Print success message."""
    print(f"  {ValidationConfig.EMOJI['SUCCESS']} {text}")


def print_warning(text: str):
    """Print warning message."""
    print(f"  {ValidationConfig.EMOJI['WARNING']} {ValidationConfig.COLORS['YELLOW']}{text}{ValidationConfig.COLORS['END']}")


def print_info(text: str):
    """Print info message."""
    print(f"  {ValidationConfig.EMOJI['INFO']} {text}")


def print_progress(current: int, total: int, text: str):
    """Print progress message."""
    percentage = (current / total) * 100
    bar_length = 30
    filled = int(bar_length * current // total)
    bar = '█' * filled + '░' * (bar_length - filled)
    print(f"  [{bar}] {current}/{total} ({percentage:.1f}%) - {text}")


# ============================================================================
# INITIAL CONDITIONS GENERATORS
# ============================================================================

def create_two_body_initial_conditions(time_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create initial conditions for a 2-body elliptical orbit.
    
    Returns
    -------
    tuple
        (n_vars, masses) - Initial conditions and masses
    """
    n_vars = np.zeros((2, 2, 3, time_steps))
    masses = np.array([1.0, 1.0])
    
    # Set initial positions (separated by 1 unit)
    n_vars[0, 0, 0, 0] = 0.5   # body1 x
    n_vars[0, 0, 1, 0] = 0.0   # body1 y
    n_vars[1, 0, 0, 0] = -0.5  # body2 x
    n_vars[1, 0, 1, 0] = 0.0   # body2 y
    
    # Initial velocities for elliptical orbit (eccentricity ~0.6)
    n_vars[0, 1, 1, 0] = 0.3   # body1 momentum y
    n_vars[1, 1, 1, 0] = -0.3  # body2 momentum y
    
    return n_vars, masses


def create_euler_initial_conditions(time_steps: int, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create initial conditions for Euler collinear solution.
    
    Returns
    -------
    tuple
        (n_vars, masses) - Initial conditions and masses
    """
    from nbody_sim.analytics.three_body import EulerCollinearSolution
    
    masses = np.array([10.0, 1.0, 5.0])
    solver = EulerCollinearSolution()
    
    # Generate full analytical solution (we'll use t=0 as initial conditions)
    n_vars_full = solver.generate_analytical_trajectory(masses, 2.0, G, time_steps, dt)
    
    # Create initial conditions array (only t=0 populated)
    n_vars = np.zeros((3, 2, 3, time_steps))
    n_vars[:, :, :, 0] = n_vars_full[:, :, :, 0]
    
    return n_vars, masses


def create_lagrange_initial_conditions(time_steps: int, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create initial conditions for Lagrange equilateral solution.
    
    Returns
    -------
    tuple
        (n_vars, masses) - Initial conditions and masses
    """
    from nbody_sim.analytics.three_body import EquilaterTriangleSolution
    
    masses = np.array([1.0, 1.0, 1.0])
    solver = EquilaterTriangleSolution()
    
    # Generate full analytical solution
    n_vars_full = solver.generate_analytical_trajectory(masses, 1.0, G, time_steps, dt)
    
    # Create initial conditions array
    n_vars = np.zeros((3, 2, 3, time_steps))
    n_vars[:, :, :, 0] = n_vars_full[:, :, :, 0]
    
    return n_vars, masses


# ============================================================================
# VALIDATION RUNNERS
# ============================================================================

def run_two_body_validation(
    time_steps: int,
    dt: float,
    output_dir: Path,
    show_plots: bool,
    quick: bool = False
) -> Dict:
    """
    Run 2-body Keplerian orbit validation.
    
    Returns
    -------
    dict
        Validation results and data
    """
    print_header(" 2-BODY: Keplerian Orbit Validation")
    
    start_time = time.time()
    
    # Create initial conditions
    print_info("Generating initial conditions...")
    n_vars, masses = create_two_body_initial_conditions(time_steps)
    print_success(f"Masses: {masses}")
    
    # Generate comparison data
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
    
    # Plot 1: Error analysis
    print_info("Generating error analysis plot...")
    plot_error_analysis_comprehensive(
        data,
        save_path=output_dir / "01_two_body_error_analysis.png",
        show=show_plots
    )
    print_success("Error analysis plot saved")
    
    # Plot 2: Kepler's laws verification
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
    """
    Run Euler collinear 3-body validation.
    
    Returns
    -------
    dict
        Validation results and data
    """
    print_header("3-BODY: Euler Collinear Validation")
    
    start_time = time.time()
    
    # Create initial conditions
    print_info("Generating initial conditions...")
    n_vars, masses = create_euler_initial_conditions(time_steps, dt)
    print_success(f"Masses: {masses}")
    
    # Generate comparison data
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
    
    # Plot error analysis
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
    """
    Run Lagrange equilateral 3-body validation.
    
    Returns
    -------
    dict
        Validation results and data
    """
    print_header("3-BODY: Lagrange Equilateral Validation")
    
    start_time = time.time()
    
    # Create initial conditions
    print_info("Generating initial conditions...")
    n_vars, masses = create_lagrange_initial_conditions(time_steps, dt)
    print_success(f"Masses: {masses}")
    
    # Generate comparison data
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
    
    # Plot error analysis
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
    """
    Run convergence study for 2-body problem.
    
    Returns
    -------
    tuple
        (dt_values, errors)
    """
    print_header(" 2-BODY: Convergence Study (2nd Order Verification)")
    
    start_time = time.time()
    
    # Test different dt values
    if quick:
        dt_values = [0.1, 0.05, 0.01]
        time_steps_list = [100, 200, 500]
    else:
        dt_values = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002]
        time_steps_list = [100, 200, 500, 1000, 2000, 5000]
    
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
        
        # Use final position error as metric
        error = np.mean(data['position_error'][:, -1])
        errors.append(error)
    
    # Calculate observed order
    log_dt = np.log(dt_values)
    log_error = np.log(errors)
    observed_order = np.polyfit(log_dt, log_error, 1)[0]
    
    # Plot convergence
    print_info("Generating convergence plot...")
    plot_error_convergence(
        dt_values, errors,
        expected_order=2.0,
        solver_name="Velocity Verlet (2-Body)",
        save_path=output_dir / "05_two_body_convergence.png",
        show=show_plots
    )
    
    print_success(f"Observed order of accuracy: {observed_order:.2f} (expected 2.0)")
    
    elapsed = time.time() - start_time
    print_success(f"Convergence study completed in {elapsed:.2f} seconds")
    
    return dt_values, errors


def run_comparison_plot(
    two_body_data: Dict,
    three_body_data: Dict,
    output_dir: Path,
    show_plots: bool
):
    """
    Generate comparison plot between 2-body and 3-body errors.
    """
    print_header("2-BODY vs 3-BODY Comparison")
    
    plot_error_comparison(
        two_body_data,
        three_body_data,
        save_path=output_dir / "06_two_vs_three_body_comparison.png",
        show=show_plots
    )
    print_success("Comparison plot saved")


# ============================================================================
# SUMMARY REPORT
# ============================================================================

def print_summary(
    results: Dict,
    output_dir: Path,
    elapsed_time: float,
    quick: bool,
    show_plots: bool
):
    """
    Print a beautiful summary of validation results.
    """
    print_header("VALIDATION SUMMARY")
    
    # Time info
    print(f"{ValidationConfig.EMOJI['TIME']}  Total time: {elapsed_time:.2f} seconds")
    print(f"  Quick mode: {'Yes' if quick else 'No'}")
    print(f"  Plots displayed: {'Yes' if show_plots else 'No'}")
    print()
    
    # Files generated
    print(f"{ValidationConfig.EMOJI['PLOT']}  Files saved to: {output_dir.absolute()}")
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
            print(f"    {ValidationConfig.EMOJI['CHECK']} {file}")
        else:
            print(f"    {ValidationConfig.EMOJI['CROSS']} {file} (not generated)")
    
    print()
    
    # Quality assessment
    print(f"{ValidationConfig.EMOJI['STAR']}  Quality Assessment:")
    
    if 'two_body' in results:
        two_body_data = results['two_body']
        energy_error = np.mean(two_body_data['energy_error'])
        
        if energy_error < 1e-6:
            status = f"{ValidationConfig.EMOJI['SUCCESS']} Excellent"
        elif energy_error < 1e-4:
            status = f"{ValidationConfig.EMOJI['SUCCESS']} Good"
        elif energy_error < 1e-2:
            status = f"{ValidationConfig.EMOJI['WARNING']} Acceptable"
        else:
            status = f"{ValidationConfig.EMOJI['FAIL']} Needs improvement"
        
        print(f"    2-Body: {status} (energy error: {energy_error:.2e})")
    
    if 'euler' in results:
        euler_data = results['euler']
        energy_error = np.mean(euler_data['energy_error'])
        
        if energy_error < 1e-6:
            status = f"{ValidationConfig.EMOJI['SUCCESS']} Excellent"
        elif energy_error < 1e-4:
            status = f"{ValidationConfig.EMOJI['SUCCESS']} Good"
        elif energy_error < 1e-2:
            status = f"{ValidationConfig.EMOJI['WARNING']} Acceptable"
        else:
            status = f"{ValidationConfig.EMOJI['FAIL']} Needs improvement"
        
        print(f"    Euler 3-Body: {status} (energy error: {energy_error:.2e})")
    
    if 'lagrange' in results:
        lagrange_data = results['lagrange']
        energy_error = np.mean(lagrange_data['energy_error'])
        
        if energy_error < 1e-6:
            status = f"{ValidationConfig.EMOJI['SUCCESS']} Excellent"
        elif energy_error < 1e-4:
            status = f"{ValidationConfig.EMOJI['SUCCESS']} Good"
        elif energy_error < 1e-2:
            status = f"{ValidationConfig.EMOJI['WARNING']} Acceptable"
        else:
            status = f"{ValidationConfig.EMOJI['FAIL']} Needs improvement"
        
        print(f"    Lagrange 3-Body: {status} (energy error: {energy_error:.2e})")
    
    print(f"\n{ValidationConfig.EMOJI['ROCKET']}  Validation complete!")


# ============================================================================
# MAIN
# ============================================================================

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
    print(f"\n{ValidationConfig.COLORS['BOLD']}{ValidationConfig.COLORS['HEADER']}")
    print("=" * 40)
    print("2-Body & 3-Body Exact Solutions")
    print("=" * 40)
    print(f"{ValidationConfig.COLORS['END']}")
    
    # Configuration
    time_steps = min(200, args.steps) if args.quick else args.steps
    dt = args.dt
    show_plots = not args.no_show
    
    print(f"\n{ValidationConfig.EMOJI['INFO']}  Configuration:")
    print(f"    • Time steps: {time_steps}")
    print(f"    • dt: {dt}")
    print(f"    • Output directory: {output_dir}")
    print(f"    • Quick mode: {'Yes' if args.quick else 'No'}")
    print(f"    • Show plots: {'Yes' if show_plots else 'No'}")
    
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
        print(f"\n{ValidationConfig.EMOJI['WARNING']} Validation interrupted by user")
    except Exception as e:
        print(f"\n{ValidationConfig.EMOJI['FAIL']} Error during validation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())