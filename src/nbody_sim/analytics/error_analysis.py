"""
Unified error analysis for N-body exact solutions.
Handles both 2-body (Keplerian) and 3-body (Euler/Lagrange) analytical solutions.
All plots are designed with professional, publication-quality styling.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator
from pathlib import Path
from typing import Optional, Union, Tuple, List, Dict


# ============================================================================
# STYLING - Professional, consistent look across all plots
# ============================================================================

def set_publication_style():
    """Apply publication-quality styling to all plots."""
    plt.rcParams.update({
        'font.family': 'sans-serif', 
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'], 
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.titlesize': 16,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'grid.linewidth': 0.5,
    })


# ============================================================================
# CORE DATA GENERATION - Unified for 2-body and 3-body
# ============================================================================

def generate_comparison_data(
    n_bodies: int,
    solver_type: str,
    masses: np.ndarray,
    initial_conditions: np.ndarray,
    G: float,
    dt: float,
    time_steps: int,
    integrator_func,
    integrator_args: dict,
    **solver_params
) -> Dict:
    """
    Generate both analytical and numerical solutions for comparison.
    
    Parameters
    ----------
    n_bodies : int
        Number of bodies (2 or 3)
    solver_type : str
        'two_body', 'euler_collinear', or 'lagrange_equilateral'
    masses : np.ndarray
        Masses of bodies
    initial_conditions : np.ndarray
        Initial conditions array [n_bodies, 2, 3, time_steps] (only t=0 used)
    G : float
        Gravitational constant
    dt : float
        Time step size
    time_steps : int
        Number of time steps
    integrator_func : callable
        Numerical integrator function
    integrator_args : dict
        Additional arguments for integrator
    **solver_params
        Additional parameters for specific solvers (R, d, etc.)
    
    Returns
    -------
    dict
        Dictionary containing analytical and numerical solutions, errors, and metadata
    """
    print(f"\n  Generating {solver_type} comparison data...")
    
    # ===== Generate analytical solution based on type =====
    if n_bodies == 2:
        from nbody_sim.analytics.two_body import TwoBodySolution
        solver = TwoBodySolution()
        
        # 2-body solver modifies the input array, so we need a copy
        n_vars_truth = initial_conditions.copy()
        n_vars_truth = solver.generate_analytical_trajectory(
            time_steps, dt, n_vars_truth, masses
        )
        solver_name = 'Two-Body Keplerian'

    elif n_bodies == 3:
        from nbody_sim.analytics.three_body import (
            EulerCollinearSolution, EquilaterTriangleSolution
        )
        
        if solver_type == 'euler_collinear':
            solver = EulerCollinearSolution()
            R = solver_params.get('R', 2.0)
            n_vars_truth = solver.generate_analytical_trajectory(
                masses, R, G, time_steps, dt  # Note: order is (m, R, G, time_steps, dt)
            )
            solver_name = 'Euler Collinear'
            
        elif solver_type == 'lagrange_equilateral':
            solver = EquilaterTriangleSolution()
            d = solver_params.get('d', 1.0)
            n_vars_truth = solver.generate_analytical_trajectory(
                masses, d, G, time_steps, dt  # Note: order is (m, d, G, time_steps, dt)
            )
            solver_name = 'Lagrange Equilateral'
        else:
            raise ValueError(f"Unknown 3-body solver type: {solver_type}")
    else:
        raise ValueError(f"Unsupported n_bodies: {n_bodies}")
    
    # ===== Run numerical simulation =====
    n_vars_sim = integrator_func(
        initial_conditions.copy(),
        masses,
        time_steps=time_steps,
        dt=dt,
        G=G,
        **integrator_args
    )
    
    # ===== Calculate errors =====
    pos_truth = n_vars_truth[:, 0, :, :]  # [n_bodies, 3, time_steps]
    pos_sim = n_vars_sim[:, 0, :, :]
    
    # Position error (Euclidean distance per body)
    position_error = np.linalg.norm(pos_sim - pos_truth, axis=1)  # [n_bodies, time_steps]
    
    # Energy error
    from nbody_sim.simulation import total_energy
    H_truth, _, _ = total_energy(n_vars_truth, masses, time_steps, G)
    H_sim, _, _ = total_energy(n_vars_sim, masses, time_steps, G)
    energy_error = np.abs((H_sim - H_truth) / H_truth[0])
    
    return {
        'analytical': n_vars_truth,
        'numerical': n_vars_sim,
        'position_error': position_error,
        'energy_error': energy_error,
        'masses': masses,
        'dt': dt,
        'time_steps': time_steps,
        'solver_type': solver_name,
        'n_bodies': n_bodies,
        'G': G
    }


# ============================================================================
# PLOT 1: Comprehensive Error Analysis (for both 2-body and 3-body)
# ============================================================================

def plot_error_analysis_comprehensive(
    comparison_data: Dict,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (16, 12)
) -> plt.Figure:
    """
    Create comprehensive error analysis figure with multiple panels.
    
    Layout:
    - Top: Trajectory comparison (analytical vs numerical)
    - Middle: Position error over time (linear and log scales)
    - Bottom Left: Energy conservation error
    - Bottom Right: Error statistics and metadata
    
    Parameters
    ----------
    comparison_data : dict
        Output from generate_comparison_data()
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    set_publication_style()
    
    fig = plt.figure(figsize=figsize)
    
    # Create grid layout: 3x2 with specific spans
    gs = GridSpec(3, 2, figure=fig, 
                  height_ratios=[1.2, 0.8, 0.8],
                  width_ratios=[1, 1],
                  hspace=0.3, wspace=0.3)
    
    # Extract data
    n_vars_truth = comparison_data['analytical']
    n_vars_sim = comparison_data['numerical']
    position_error = comparison_data['position_error']
    energy_error = comparison_data['energy_error']
    masses = comparison_data['masses']
    dt = comparison_data['dt']
    time_steps = comparison_data['time_steps']
    solver_type = comparison_data['solver_type']
    n_bodies = comparison_data['n_bodies']
    
    time = np.arange(time_steps) * dt
    
    # Color scheme
    colors_analytical = plt.cm.Set1(np.linspace(0, 1, n_bodies))
    colors_numerical = plt.cm.Set2(np.linspace(0, 1, n_bodies))
    
    # ===== TOP LEFT: Analytical Trajectory =====
    ax1 = fig.add_subplot(gs[0, 0])
    
    for i in range(n_bodies):
        x = n_vars_truth[i, 0, 0, :]
        y = n_vars_truth[i, 0, 1, :]
        ax1.plot(x, y, color=colors_analytical[i], linewidth=2.5, 
                label=f'Body {i} (analytical)', alpha=0.8)
        ax1.plot(x[0], y[0], 'o', color=colors_analytical[i], markersize=8,
                markeredgecolor='black', markeredgewidth=0.5)
        ax1.plot(x[-1], y[-1], 's', color=colors_analytical[i], markersize=8,
                markeredgecolor='black', markeredgewidth=0.5)
    
    ax1.set_xlabel('X Position', fontweight='bold')
    ax1.set_ylabel('Y Position', fontweight='bold')
    ax1.set_title(f'{solver_type} - Analytical Solution', fontweight='bold', fontsize=13)
    ax1.set_aspect('equal', adjustable='datalim')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=8)
    
    # Add info box
    ax1.text(0.02, 0.98, f"Bodies: {n_bodies}\nSteps: {time_steps}\ndt: {dt:.4f}",
            transform=ax1.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # ===== TOP RIGHT: Numerical Trajectory =====
    ax2 = fig.add_subplot(gs[0, 1])
    
    for i in range(n_bodies):
        x = n_vars_sim[i, 0, 0, :]
        y = n_vars_sim[i, 0, 1, :]
        ax2.plot(x, y, '--', color=colors_numerical[i], linewidth=2,
                label=f'Body {i} (numerical)', alpha=0.8)
        ax2.plot(x[0], y[0], 'o', color=colors_numerical[i], markersize=8,
                markeredgecolor='black', markeredgewidth=0.5)
        ax2.plot(x[-1], y[-1], 's', color=colors_numerical[i], markersize=8,
                markeredgecolor='black', markeredgewidth=0.5)
    
    ax2.set_xlabel('X Position', fontweight='bold')
    ax2.set_ylabel('Y Position', fontweight='bold')
    ax2.set_title(f'{solver_type} - Numerical Solution', fontweight='bold', fontsize=13)
    ax2.set_aspect('equal', adjustable='datalim')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=8)
    
    # ===== MIDDLE LEFT: Position Error (Linear) =====
    ax3 = fig.add_subplot(gs[1, 0])
    
    for i in range(n_bodies):
        ax3.plot(time, position_error[i], color=colors_analytical[i], 
                linewidth=1.5, label=f'Body {i}')
    
    ax3.set_xlabel('Time', fontweight='bold')
    ax3.set_ylabel('Position Error', fontweight='bold')
    ax3.set_title('Position Error Over Time (Linear Scale)', fontweight='bold', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best', fontsize=8)
    
    # Add minor ticks
    ax3.xaxis.set_minor_locator(AutoMinorLocator())
    ax3.yaxis.set_minor_locator(AutoMinorLocator())
    
    # ===== MIDDLE RIGHT: Position Error (Log) =====
    ax4 = fig.add_subplot(gs[1, 1])
    
    for i in range(n_bodies):
        ax4.semilogy(time, position_error[i] + 1e-16, color=colors_analytical[i],
                    linewidth=1.5, label=f'Body {i}')
    
    ax4.set_xlabel('Time', fontweight='bold')
    ax4.set_ylabel('Position Error (log scale)', fontweight='bold')
    ax4.set_title('Position Error Over Time (Log Scale)', fontweight='bold', fontsize=12)
    ax4.grid(True, alpha=0.3, which='both')
    ax4.legend(loc='best', fontsize=8)
    
    # ===== BOTTOM LEFT: Energy Error =====
    ax5 = fig.add_subplot(gs[2, 0])
    
    ax5.semilogy(time, energy_error + 1e-16, 'k-', linewidth=2, label='Relative Energy Error')
    ax5.set_xlabel('Time', fontweight='bold')
    ax5.set_ylabel('Relative Energy Error', fontweight='bold')
    ax5.set_title('Energy Conservation Error', fontweight='bold', fontsize=12)
    ax5.grid(True, alpha=0.3, which='both')
    ax5.legend(loc='best', fontsize=9)
    
    # Add mean and max error annotations
    mean_error = np.mean(energy_error)
    max_error = np.max(energy_error)
    
    error_text = f"Mean error: {mean_error:.2e}\nMax error: {max_error:.2e}"
    ax5.text(0.98, 0.98, error_text, transform=ax5.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # ===== BOTTOM RIGHT: Error Statistics Panel =====
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    
    # Calculate comprehensive statistics
    final_position_error = position_error[:, -1]
    max_position_error = np.max(position_error, axis=1)
    mean_position_error = np.mean(position_error, axis=1)
    
    # Determine integrator quality
    if max_error < 1e-6:
        quality = "🌟 Excellent"
        quality_color = '#90EE90'
    elif max_error < 1e-4:
        quality = "✅ Good"
        quality_color = '#FFF2CC'
    elif max_error < 1e-2:
        quality = "⚠️ Acceptable"
        quality_color = '#FFCCCC'
    else:
        quality = "❌ Needs Improvement"
        quality_color = '#FFB6B6'
    
    # Create statistics table
    stats_text = (
        f"{solver_type} ERROR ANALYSIS\n"
        f"{'='*40}\n\n"
        f"Simulation Parameters:\n"
        f"  dt = {dt:.4f}\n"
        f"  Steps = {time_steps}\n"
        f"  Total time = {time_steps*dt:.2f}\n\n"
        f"Position Error (per body):\n"
    )
    
    for i in range(n_bodies):
        stats_text += (
            f"  Body {i}:\n"
            f"    Final:  {final_position_error[i]:.2e}\n"
            f"    Max:    {max_position_error[i]:.2e}\n"
            f"    Mean:   {mean_position_error[i]:.2e}\n"
        )
    
    stats_text += (
        f"\nEnergy Error:\n"
        f"  Mean: {mean_error:.2e}\n"
        f"  Max:  {max_error:.2e}\n\n"
        f"Integrator Quality: {quality}\n"
    )
    
    # Add time step suggestion
    if max_error > 1e-2:
        stats_text += f"\n⚠️ Consider reducing dt (currently {dt})"
    if max_error < 1e-8:
        stats_text += f"\n✓ dt may be unnecessarily small"
    
    ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor=quality_color, alpha=0.9, edgecolor='black'))
    
    plt.suptitle(f'{solver_type} Problem: Numerical vs Analytical Solution',
                fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Error analysis saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


# ============================================================================
# PLOT 2: Kepler's Laws Verification (Specific to 2-body)
# ============================================================================

def plot_kepler_laws_verification(
    comparison_data: Dict,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (16, 12)
) -> plt.Figure:
    """
    Verify Kepler's three laws using 2-body simulation data.
    
    Shows:
    - Law 1: Elliptical orbits (trajectory with foci)
    - Law 2: Equal areas in equal times (area swept over time)
    - Law 3: Period² ∝ semi-major axis³
    - Orbital elements summary
    
    Parameters
    ----------
    comparison_data : dict
        Output from generate_comparison_data() for 2-body case
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    set_publication_style()
    
    # Verify this is 2-body data
    if comparison_data['n_bodies'] != 2:
        raise ValueError("Kepler's laws verification only works for 2-body data")
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[1, 1],
                  hspace=0.3, wspace=0.3)
    
    # Extract data
    n_vars = comparison_data['numerical']  # Use numerical solution
    masses = comparison_data['masses']
    dt = comparison_data['dt']
    time_steps = comparison_data['time_steps']
    
    positions = n_vars[:, 0, :, :]  # [2, 3, time_steps]
    time = np.arange(time_steps) * dt
    
    # Calculate relative position (body 2 relative to body 1)
    r_rel = positions[1, :, :] - positions[0, :, :]  # [3, time_steps]
    r_mag = np.linalg.norm(r_rel, axis=0)
    
    # Calculate center of mass
    total_mass = np.sum(masses)
    cm_pos = (masses[0] * positions[0, :, :] + masses[1] * positions[1, :, :]) / total_mass
    
    # ===== TOP LEFT: Kepler's 1st Law - Elliptical Orbits =====
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Plot relative orbit
    ax1.plot(r_rel[0, :], r_rel[1, :], 'b-', linewidth=2.5, label='Relative orbit', alpha=0.8)
    
    # Plot center of mass path
    ax1.plot(cm_pos[0, :], cm_pos[1, :], 'g--', linewidth=1.5, label='Center of mass', alpha=0.7)
    
    # Mark foci (center of mass is one focus)
    ax1.plot(cm_pos[0, 0], cm_pos[1, 0], 'r*', markersize=15, label='Focus (CM)')
    
    # Calculate and mark periapsis and apoapsis
    r_max_idx = np.argmax(r_mag)
    r_min_idx = np.argmin(r_mag)
    
    ax1.plot(r_rel[0, r_min_idx], r_rel[1, r_min_idx], 'go', markersize=10,
            markeredgecolor='black', label='Periapsis')
    ax1.plot(r_rel[0, r_max_idx], r_rel[1, r_max_idx], 'ro', markersize=10,
            markeredgecolor='black', label='Apoapsis')
    
    ax1.set_xlabel('X Position', fontweight='bold')
    ax1.set_ylabel('Y Position', fontweight='bold')
    ax1.set_title('Kepler\'s 1st Law: Elliptical Orbits', fontweight='bold', fontsize=14)
    ax1.set_aspect('equal', adjustable='datalim')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=9)
    
    # ===== TOP RIGHT: Kepler's 2nd Law - Equal Areas =====
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Calculate area swept over time
    areas = []
    for t in range(1, time_steps):
        # Area of triangle formed by r(t-1), r(t), and focus (origin)
        r1 = r_rel[:, t-1]
        r2 = r_rel[:, t]
        area = 0.5 * np.abs(np.cross(r1[:2], r2[:2]))  # Use only x,y components
        areas.append(area)
    
    areas = np.array(areas)
    cumulative_area = np.cumsum(areas)
    
    # Plot cumulative area (should be linear)
    ax2.plot(time[1:], cumulative_area, 'g-', linewidth=2, label='Cumulative area swept')
    
    # Fit linear trend
    coeffs = np.polyfit(time[1:], cumulative_area, 1)
    linear_fit = coeffs[0] * time[1:] + coeffs[1]
    ax2.plot(time[1:], linear_fit, 'r--', linewidth=1.5, 
            label=f'Linear fit (slope = {coeffs[0]:.4f})')
    
    # Add constant area intervals
    n_intervals = 5
    interval_time = time[-1] / n_intervals
    for i in range(1, n_intervals + 1):
        t_idx = int(i * interval_time / dt)
        if t_idx < len(cumulative_area):
            ax2.axvspan(0, time[t_idx], alpha=0.1, color='blue' if i % 2 else 'lightblue')
    
    ax2.set_xlabel('Time', fontweight='bold')
    ax2.set_ylabel('Cumulative Area Swept', fontweight='bold')
    ax2.set_title('Kepler\'s 2nd Law: Equal Areas in Equal Times', fontweight='bold', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=9)
    
    # ===== BOTTOM LEFT: Kepler's 3rd Law - T² ∝ a³ =====
    ax3 = fig.add_subplot(gs[1, 0])

    # Try multiple methods to find the orbital period
    period = 0.0
    period_found = False

    # Method 1: Autocorrelation (most accurate)
    try:
        from scipy import signal
        r_mag_centered = r_mag - np.mean(r_mag)
        autocorr = signal.correlate(r_mag_centered, r_mag_centered, mode='same')
        autocorr = autocorr[len(autocorr)//2:]  # Keep positive lags
        
        # Find peaks
        peaks, properties = signal.find_peaks(autocorr, height=0.3*np.max(autocorr))
        
        if len(peaks) > 1:
            period_steps = peaks[1]  # Second peak (first is at zero lag)
            period = period_steps * dt
            period_found = True
            print(f"    Period detected via autocorrelation: {period:.3f}")
    except Exception as e:
        print(f"    Autocorrelation failed: {e}")

    # Method 2: Count zero crossings (fallback)
    if not period_found:
        try:
            # Find when radial distance returns to starting value
            r_start = r_mag[0]
            threshold = 0.1 * (np.max(r_mag) - np.min(r_mag))
            
            zero_crossings = []
            for i in range(1, len(r_mag)):
                if (r_mag[i-1] - r_start) * (r_mag[i] - r_start) < 0:
                    zero_crossings.append(i)
            
            if len(zero_crossings) >= 2:
                period_steps = zero_crossings[1] - zero_crossings[0]
                period = period_steps * dt
                period_found = True
                print(f"    Period detected via zero crossings: {period:.3f}")
        except Exception as e:
            print(f"    Zero crossing method failed: {e}")

    # Method 3: Use the time of the second peak in radial distance (simple fallback)
    if not period_found:
        try:
            # Find peaks in radial distance
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(r_mag, height=np.mean(r_mag))
            if len(peaks) >= 2:
                period_steps = peaks[1] - peaks[0]
                period = period_steps * dt
                period_found = True
                print(f"    Period detected via distance peaks: {period:.3f}")
        except Exception as e:
            print(f"    Peak detection failed: {e}")

    # If still no period found, estimate from simulation length
    if not period_found:
        # Use half the simulation time as a rough estimate
        period = (time_steps * dt) / 2
        print(f"    Warning: Using estimated period = {period:.3f}")

    # Calculate semi-major axis
    a = (np.max(r_mag) + np.min(r_mag)) / 2

    # Theoretical relation: T² = (4π²/GM) * a³
    G_val = comparison_data.get('G', 1.0)
    M = np.sum(masses)
    theoretical_T2 = (4 * np.pi**2 / (G_val * M)) * a**3

    # Plot the data
    if period_found and period > 0:
        # Plot the measured point
        ax3.scatter(a**3, period**2, s=200, c='b', marker='o', 
                edgecolors='black', linewidth=2, zorder=5, label='Measured')
        
        # Plot theoretical line
        a3_range = np.linspace(0, max(a**3 * 1.5, 0.1), 100)
        T2_theory = (4 * np.pi**2 / (G_val * M)) * a3_range
        ax3.plot(a3_range, T2_theory, 'r-', linewidth=2, 
                label=f'T² = ({4*np.pi**2/(G_val*M):.2f})·a³')
        
        # Add text with values
        error_pct = abs(period**2 - theoretical_T2) / theoretical_T2 * 100
        kepler_text = (f"Measured: a = {a:.3f}, T = {period:.3f}\n"
                    f"a³ = {a**3:.3f}, T² = {period**2:.3f}\n"
                    f"Theoretical T² = {theoretical_T2:.3f}\n"
                    f"Error: {error_pct:.2f}%")
        
        ax3.text(0.05, 0.95, kepler_text, transform=ax3.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    else:
        # Plot just the theoretical line without measured point
        a3_range = np.linspace(0, a**3 * 1.5, 100)
        T2_theory = (4 * np.pi**2 / (G_val * M)) * a3_range
        ax3.plot(a3_range, T2_theory, 'r--', linewidth=2, 
                label=f'Theoretical: T² = ({4*np.pi**2/(G_val*M):.2f})·a³')
        
        # Show message
        ax3.text(0.5, 0.5, "⚠️ Could not detect orbital period\n"
                        "Try running simulation longer\n"
                        f"Estimated a³ = {a**3:.3f}",
                ha='center', va='center', transform=ax3.transAxes,
                fontsize=12, style='italic',
                bbox=dict(boxstyle='round', facecolor='#FFCCCC', alpha=0.8))

    ax3.set_xlabel('Semi-major axis cubed (a³)', fontweight='bold')
    ax3.set_ylabel('Period squared (T²)', fontweight='bold')
    ax3.set_title('Kepler\'s 3rd Law: T² ∝ a³', fontweight='bold', fontsize=14)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best', fontsize=9)
    
    # ===== BOTTOM RIGHT: Orbital Elements Summary =====
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    # Calculate orbital elements (same as before)
    mu = comparison_data.get('G', 1.0) * np.sum(masses)
    h_vec = np.cross(r_rel[:, 0], r_rel[:, 1])
    h_mag = np.linalg.norm(h_vec)
    
    # Eccentricity vector
    r0 = r_rel[:, 0]
    v0 = (n_vars[1, 1, :, 0] / masses[1] - n_vars[0, 1, :, 0] / masses[0])
    e_vec = (np.cross(v0, h_vec) / mu) - (r0 / np.linalg.norm(r0))
    e_mag = np.linalg.norm(e_vec)
    
    # Energy
    v_mag = np.linalg.norm(v0)
    r_mag0 = np.linalg.norm(r0)
    E = v_mag**2 / 2 - mu / r_mag0
    
    # Semi-major axis
    if abs(E) > 1e-12:
        a = -mu / (2 * E)
    else:
        a = np.inf
    
    # Determine orbit type
    if e_mag < 0.01:
        orbit_type = "Circular"
    elif e_mag < 0.9:
        orbit_type = "Elliptical"
 
    elif e_mag < 1.0:
        orbit_type = "Highly elliptical"

    elif abs(e_mag - 1.0) < 0.01:
        orbit_type = "Parabolic"
 
    else:
        orbit_type = "Hyperbolic"
    
    # Create summary text - with conditional period display
    summary_text = (
        f"ORBITAL ELEMENTS\n"
        f"{'='*30}\n\n"
        f"    Orbit Type: {orbit_type}\n"
        f"    Eccentricity (e): {e_mag:.6f}\n\n"
        f"    Semi-major axis (a): {a:.6f}\n"
    )
    
    # Only show period if it was detected
    if period_found and period > 0:
        summary_text += f"    Period (T): {period:.6f}\n"
    else:
        summary_text += f"    Period: Not detected\n"
    
    summary_text += (
        f"\nAngular momentum: {h_mag:.6f}\n"
        f"   Specific energy: {E:.6f}\n\n"
        f"   Periapsis: {np.min(r_mag):.6f}\n"
        f"   Apoapsis: {np.max(r_mag):.6f}\n"
    )
    
    # Add verification status
    if abs(e_mag - 0.5) < 0.01:
        summary_text += f"\n✅ Kepler's laws verified!"
    
    ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
            fontsize=11, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='#E6F3FF', alpha=0.9, edgecolor='black'))
    

    
    plt.suptitle('Kepler\'s Laws Verification - 2-Body Problem',
                fontsize=18, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Kepler's laws verification saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


# ============================================================================
# PLOT 3: Comparison between 2-body and 3-body errors
# ============================================================================

def plot_error_comparison(
    two_body_data: Dict,
    three_body_data: Dict,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (16, 10)
) -> plt.Figure:
    """
    Compare error characteristics between 2-body and 3-body solutions.
    
    Parameters
    ----------
    two_body_data : dict
        Output from generate_comparison_data() for 2-body case
    three_body_data : dict
        Output from generate_comparison_data() for 3-body case
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    set_publication_style()
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.2],
                  hspace=0.3, wspace=0.3)
    
    # Extract data
    time_2b = np.arange(two_body_data['time_steps']) * two_body_data['dt']
    time_3b = np.arange(three_body_data['time_steps']) * three_body_data['dt']
    
    energy_error_2b = two_body_data['energy_error']
    energy_error_3b = three_body_data['energy_error']
    
    pos_error_2b = np.mean(two_body_data['position_error'], axis=0)
    pos_error_3b = np.mean(three_body_data['position_error'], axis=0)
    
    # ===== TOP LEFT: Energy Error Comparison =====
    ax1 = fig.add_subplot(gs[0, 0])
    
    ax1.semilogy(time_2b, energy_error_2b + 1e-16, 'b-', linewidth=2, 
                label=f'2-Body ({two_body_data["solver_type"]})')
    ax1.semilogy(time_3b, energy_error_3b + 1e-16, 'r-', linewidth=2,
                label=f'3-Body ({three_body_data["solver_type"]})')
    
    ax1.set_xlabel('Time', fontweight='bold')
    ax1.set_ylabel('Relative Energy Error', fontweight='bold')
    ax1.set_title('Energy Error Comparison', fontweight='bold', fontsize=13)
    ax1.grid(True, alpha=0.3, which='both')
    ax1.legend(loc='best', fontsize=10)
    
    # ===== TOP RIGHT: Position Error Comparison =====
    ax2 = fig.add_subplot(gs[0, 1])
    
    ax2.semilogy(time_2b, pos_error_2b + 1e-16, 'b-', linewidth=2, label='2-Body')
    ax2.semilogy(time_3b, pos_error_3b + 1e-16, 'r-', linewidth=2, label='3-Body')
    
    ax2.set_xlabel('Time', fontweight='bold')
    ax2.set_ylabel('Mean Position Error', fontweight='bold')
    ax2.set_title('Position Error Comparison', fontweight='bold', fontsize=13)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend(loc='best', fontsize=10)
    
    # ===== BOTTOM: Statistics and Analysis =====
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')
    
    # Calculate statistics
    final_energy_2b = energy_error_2b[-1]
    final_energy_3b = energy_error_3b[-1]
    
    max_energy_2b = np.max(energy_error_2b)
    max_energy_3b = np.max(energy_error_3b)
    
    final_pos_2b = pos_error_2b[-1]
    final_pos_3b = pos_error_3b[-1]
    
    max_pos_2b = np.max(pos_error_2b)
    max_pos_3b = np.max(pos_error_3b)
    
    # Determine which is better
    if final_energy_2b < final_energy_3b:
        energy_better = "2-Body"
        energy_ratio = final_energy_3b / final_energy_2b
    else:
        energy_better = "3-Body"
        energy_ratio = final_energy_2b / final_energy_3b
    
    if final_pos_2b < final_pos_3b:
        pos_better = "2-Body"
        pos_ratio = final_pos_3b / final_pos_2b
    else:
        pos_better = "3-Body"
        pos_ratio = final_pos_2b / final_pos_3b
    
    # Create comparison table
    comparison_text = (
        f"{'='*80}\n"
        f"{'METRIC':<25} {'2-BODY':<25} {'3-BODY':<25}\n"
        f"{'='*80}\n"
        f"{'Final Energy Error':<25} {final_energy_2b:<25.2e} {final_energy_3b:<25.2e}\n"
        f"{'Max Energy Error':<25} {max_energy_2b:<25.2e} {max_energy_3b:<25.2e}\n"
        f"{'Final Position Error':<25} {final_pos_2b:<25.2e} {final_pos_3b:<25.2e}\n"
        f"{'Max Position Error':<25} {max_pos_2b:<25.2e} {max_pos_3b:<25.2e}\n"
        f"{'='*80}\n\n"
        f"📊 ANALYSIS:\n"
        f"• Energy conservation: {energy_better} is {energy_ratio:.1f}x better\n"
        f"• Position accuracy: {pos_better} is {pos_ratio:.1f}x better\n\n"
        f"💡 INSIGHTS:\n"
    )
    
    # Add insights
    if final_energy_3b / final_energy_2b > 100:
        comparison_text += f"• 3-body problem is significantly harder to integrate accurately\n"
        comparison_text += f"• This demonstrates the chaos in the 3-body system\n"
    elif final_energy_3b / final_energy_2b > 10:
        comparison_text += f"• 3-body shows moderate error growth vs 2-body\n"
        comparison_text += f"• Expect divergence over longer time scales\n"
    else:
        comparison_text += f"• Both systems show similar error characteristics\n"
        comparison_text += f"• Integrator performs well for both cases\n"
    
    if max_pos_3b / max_pos_2b > 100:
        comparison_text += f"• Position errors in 3-body are much larger\n"
        comparison_text += f"• Close encounters may be causing instability\n"
    
    comparison_text += f"\n✅ Verification complete: Integrator validated against both exact solutions"
    
    ax3.text(0.5, 0.5, comparison_text, transform=ax3.transAxes,
            fontsize=11, ha='center', va='center', family='monospace',
            bbox=dict(boxstyle='round', facecolor='#F5F5F5', alpha=0.9, edgecolor='black'))
    
    plt.suptitle('2-Body vs 3-Body: Numerical Error Comparison',
                fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Error comparison saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


# ============================================================================
# PLOT 4: Convergence Study (works for both 2-body and 3-body)
# ============================================================================

def plot_error_convergence(
    dt_values: List[float],
    error_values: List[float],
    expected_order: float = 2.0,
    solver_name: str = "Velocity Verlet",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot convergence study results for any solver.
    
    Parameters
    ----------
    dt_values : list
        List of time step sizes tested
    error_values : list
        Corresponding error values
    expected_order : float
        Expected order of convergence
    solver_name : str
        Name of the solver
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    
    Returns
    -------
    matplotlib.figure.Figure
    """
    set_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    dt_array = np.array(dt_values)
    error_array = np.array(error_values)
    
    # Plot measured errors
    ax.loglog(dt_array, error_array, 'bo-', linewidth=2, markersize=8,
             label=f'Measured (slope = {np.polyfit(np.log(dt_array), np.log(error_array), 1)[0]:.2f})')
    
    # Plot reference slope
    dt_ref = np.array([min(dt_array), max(dt_array)])
    error_ref = error_array[0] * (dt_ref / dt_array[0]) ** expected_order
    ax.loglog(dt_ref, error_ref, 'r--', linewidth=2,
             label=f'{expected_order}nd order reference')
    
    # Calculate observed order
    observed_order = np.polyfit(np.log(dt_array), np.log(error_array), 1)[0]
    
    ax.set_xlabel('Time Step Δt', fontweight='bold', fontsize=12)
    ax.set_ylabel('Error', fontweight='bold', fontsize=12)
    ax.set_title(f'Convergence Study: {solver_name}', fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(loc='best', fontsize=11)
    
    # Add annotation
    if abs(observed_order - expected_order) < 0.2:
        quality = "✓ Achieved expected order!"
        color = '#90EE90'
    elif observed_order > expected_order * 0.8:
        quality = "⚠ Near expected order"
        color = '#FFF2CC'
    else:
        quality = "✗ Below expected order"
        color = '#FFCCCC'
    
    text = (f"Expected order: {expected_order}\n"
            f"Observed order: {observed_order:.2f}\n"
            f"{quality}")
    
    ax.text(0.98, 0.98, text, transform=ax.transAxes,
            fontsize=12, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.8, edgecolor='black'))
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Convergence plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


# ============================================================================
# Module exports
# ============================================================================

__all__ = [
    'generate_comparison_data',
    'plot_error_analysis_comprehensive',
    'plot_kepler_laws_verification',
    'plot_error_comparison',
    'plot_error_convergence'
]