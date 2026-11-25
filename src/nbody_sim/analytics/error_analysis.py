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
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'grid.linewidth': 0.5,
    })


# ============================================================================
# KEPLER CHECKS
# ============================================================================

def pericentre_times(r, dt):
    """Times of the minima of r(t), refined with a parabola through the three samples around each."""
    i = np.where((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]))[0] + 1
    curvature = r[i - 1] - 2 * r[i] + r[i + 1]
    return (i + 0.5 * (r[i - 1] - r[i + 1]) / curvature) * dt


def orbital_period(r, dt):
    """Mean time between pericentre passages, None if there are fewer than two."""
    t = pericentre_times(r, dt)
    return float(np.mean(np.diff(t))) if len(t) >= 2 else None


def kepler_checks(r_rel, v_rel, mu, dt):
    """
    Relative deviations from Kepler's three laws for a bound orbit.
    r_rel, v_rel: (3, T) relative position and velocity, mu = G (m1 + m2).

    law1: max |r - p / (1 + e cos(theta - omega))| / r  (conic from the initial state)
    law2: (max - min) / mean of the areal velocity |r x v| / 2
    law3: |T^2 / (4 pi^2 a^3 / mu) - 1|, T measured, a from the energy
    """
    r0, v0 = r_rel[:, 0], v_rel[:, 0]
    h = np.cross(r0, v0)
    e_vec = np.cross(v0, h) / mu - r0 / np.linalg.norm(r0)
    e = np.linalg.norm(e_vec)
    a = -mu / (2 * (v0 @ v0 / 2 - mu / np.linalg.norm(r0)))
    r = np.linalg.norm(r_rel, axis=0)

    # angle from pericentre, measured in the orbital plane
    p_hat = e_vec / e if e > 1e-12 else r0 / np.linalg.norm(r0)
    q_hat = np.cross(h / np.linalg.norm(h), p_hat)
    nu = np.arctan2(q_hat @ r_rel, p_hat @ r_rel)
    conic = (h @ h / mu) / (1 + e * np.cos(nu))

    areal = 0.5 * np.linalg.norm(np.cross(r_rel, v_rel, axis=0), axis=0)
    period = orbital_period(r, dt)
    law3 = abs(period**2 / (4 * np.pi**2 * a**3 / mu) - 1) if period else np.nan
    return {
        "e": e, "a": a, "h": np.linalg.norm(h), "period": period,
        "law1": float(np.max(np.abs(r - conic) / r)),
        "law2": float(np.ptp(areal) / np.mean(areal)),
        "law3": float(law3),
    }


KEPLER_TOLERANCE = {"law1": 1e-3, "law2": 1e-6, "law3": 1e-3}

# upper limits of the relative energy error |E(t) - E0| / |E0| for each rating
ENERGY_RATINGS = [(1e-6, "excellent"), (1e-4, "good"), (1e-2, "acceptable"), (np.inf, "poor")]


def energy_rating(error):
    """Rating word and a sentence saying which limit the energy error is under."""
    for limit, word in ENERGY_RATINGS:
        if error < limit:
            reason = f"below {limit:.0e}" if np.isfinite(limit) else f"above {ENERGY_RATINGS[-2][0]:.0e}"
            return word, f"{word}: relative energy error {error:.1e} is {reason}"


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
    figsize: Tuple[int, int] = (12, 8.5)
) -> plt.Figure:
    """
    Numerical against analytical solution, four panels:
    orbits (exact: wide faint line, simulation: thin dashed line in the same colour),
    position error per body, relative energy error with the rating limits, and a short summary.
    """
    set_publication_style()
    n_vars_truth = comparison_data['analytical']
    n_vars_sim = comparison_data['numerical']
    position_error = comparison_data['position_error']
    energy_error = comparison_data['energy_error']
    dt = comparison_data['dt']
    time_steps = comparison_data['time_steps']
    solver_type = comparison_data['solver_type']
    n_bodies = comparison_data['n_bodies']
    time = np.arange(time_steps) * dt
    colors = plt.cm.tab10(np.arange(n_bodies))
    styles = ['-', '--', ':', '-.']

    fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True)
    ax_orbit, ax_pos, ax_energy, ax_text = axes.ravel()

    for i in range(n_bodies):
        ax_orbit.plot(n_vars_truth[i, 0, 0], n_vars_truth[i, 0, 1], color=colors[i], lw=6, alpha=0.25)
        ax_orbit.plot(n_vars_sim[i, 0, 0], n_vars_sim[i, 0, 1], '--', color=colors[i], lw=1.2,
                      label=f'body {i}')
        ax_orbit.plot(n_vars_truth[i, 0, 0, 0], n_vars_truth[i, 0, 1, 0], 'o', color=colors[i], ms=6)
    ax_orbit.plot([], [], color='0.5', lw=6, alpha=0.25, label='exact')
    ax_orbit.plot([], [], '--', color='0.3', lw=1.2, label='simulation')
    ax_orbit.set_aspect('equal', adjustable='datalim')
    ax_orbit.set_xlabel('x')
    ax_orbit.set_ylabel('y')
    ax_orbit.set_title('Orbits (dots: start)')
    ax_orbit.legend(fontsize=8, ncol=2)

    for i in range(n_bodies):
        ax_pos.semilogy(time, position_error[i] + 1e-17, styles[i % 4], color=colors[i], lw=1.5,
                        label=f'body {i}')
    ax_pos.set_xlabel('time')
    ax_pos.set_title('Distance to the exact position')
    ax_pos.legend(fontsize=8)

    ax_energy.semilogy(time, energy_error + 1e-17, color='k', lw=1.5)
    for limit, word in ENERGY_RATINGS[:-1]:
        ax_energy.axhline(limit, color='0.6', lw=0.8, ls=':')
        ax_energy.text(time[-1], limit, f' {word} below', fontsize=7, color='0.4', va='bottom', ha='right')
    ax_energy.set_xlabel('time')
    ax_energy.set_title(r'Relative energy error $|E(t) - E_0| / |E_0|$')

    rating, quality = energy_rating(np.max(energy_error))
    worst = int(np.argmax(position_error.max(axis=1)))
    lines = [
        solver_type,
        f"dt = {dt:g}, {time_steps} steps, t = {time[-1]:.2f}",
        "",
        f"largest position error  {position_error.max():.1e}  (body {worst})",
        f"final position error    {position_error[:, -1].max():.1e}",
        f"largest energy error    {np.max(energy_error):.1e}",
        f"mean energy error       {np.mean(energy_error):.1e}",
        "",
        f"rating {rating}: largest energy error",
        f"{quality.split(' is ')[-1]}",
    ]
    if np.max(energy_error) > 1e-2:
        lines.append(f"reduce dt (now {dt:g})")
    ax_text.axis('off')
    ax_text.text(0.02, 0.95, "\n".join(lines), va='top', family='monospace', fontsize=10,
                 transform=ax_text.transAxes,
                 bbox=dict(boxstyle='round', facecolor={"excellent": '#dff5df', "good": '#fff6d9',
                                                        "acceptable": '#fde2d6', "poor": '#f9d0d0'}[rating],
                           edgecolor='0.6'))

    fig.suptitle(f'{solver_type}: simulation against the exact solution', fontweight='bold')
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  Error analysis saved to: {save_path}")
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
    
    # ===== TOP LEFT: Kepler's 1st Law - Elliptical Orbits =====
    ax1 = fig.add_subplot(gs[0, 0])
    
    # relative orbit of body 1 around body 0; its focus is the origin
    ax1.plot(r_rel[0, :], r_rel[1, :], 'b-', linewidth=2.5, label='Relative orbit', alpha=0.8)
    ax1.plot(0.0, 0.0, 'r*', markersize=15, label='Focus (body 0)')
    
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
        area = 0.5 * abs(r1[0] * r2[1] - r1[1] * r2[0])  # x,y components only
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
    
    ax2.set_xlabel('Time', fontweight='bold')
    ax2.set_ylabel('Cumulative Area Swept', fontweight='bold')
    ax2.set_title('Kepler\'s 2nd Law: Equal Areas in Equal Times', fontweight='bold', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=9)
    
    # ===== BOTTOM LEFT: Kepler's 3rd Law - T² ∝ a³ =====
    ax3 = fig.add_subplot(gs[1, 0])

    mu = comparison_data.get('G', 1.0) * np.sum(masses)
    v_rel = n_vars[1, 1] / masses[1] - n_vars[0, 1] / masses[0]
    checks = kepler_checks(r_rel, v_rel, mu, dt)
    period = checks["period"]
    period_found = period is not None

    a = checks["a"]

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
        error_pct = checks["law3"] * 100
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
        ax3.text(0.5, 0.5, "Fewer than two pericentre passages\n"
                        "Run the simulation longer\n"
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
    
    e_mag = checks["e"]
    h_mag = checks["h"]
    r0 = r_rel[:, 0]
    E = v_rel[:, 0] @ v_rel[:, 0] / 2 - mu / np.linalg.norm(r0)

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
        f"ORBITAL ELEMENTS\n\n"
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
    
    # pass / fail from the measured deviations
    summary_text += "\nDeviation from Kepler (tolerance)\n"
    for law, name in [("law1", "1st, conic"), ("law2", "2nd, areas"), ("law3", "3rd, T^2/a^3")]:
        ok = checks[law] < KEPLER_TOLERANCE[law]
        summary_text += f"   {name:13s} {checks[law]:.1e} ({KEPLER_TOLERANCE[law]:.0e}) {'pass' if ok else 'FAIL'}\n"
    
    ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
            fontsize=11, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='#E6F3FF', alpha=0.9, edgecolor='black'))
    

    
    plt.suptitle('Kepler\'s Laws Verification - 2-Body Problem',
                fontsize=16, fontweight='bold')
    
    fig.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Kepler's laws plot saved to: {save_path}")
    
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
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 0.65],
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
    
    # comparison table
    ax3.axis('off')
    rows = [["final energy error", f"{final_energy_2b:.1e}", f"{final_energy_3b:.1e}"],
            ["largest energy error", f"{max_energy_2b:.1e}", f"{max_energy_3b:.1e}"],
            ["final position error", f"{final_pos_2b:.1e}", f"{final_pos_3b:.1e}"],
            ["largest position error", f"{max_pos_2b:.1e}", f"{max_pos_3b:.1e}"],
            ["energy rating", energy_rating(max_energy_2b)[0], energy_rating(max_energy_3b)[0]]]
    table = ax3.table(cellText=rows, colLabels=["", "2-body", "3-body"], loc="upper center",
                      cellLoc="center", colWidths=[0.3, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)
    ax3.text(0.5, 0.02,
             f"Energy error |E(t) - E0| / |E0|, position error = distance to the exact solution. "
             f"At the same dt the {energy_better} run has the {energy_ratio:.0f}x smaller final energy error;\n"
             "a larger error at the same dt usually means a closer approach between bodies.",
             transform=ax3.transAxes, ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('2-Body vs 3-Body: Numerical Error Comparison',
                fontsize=16, fontweight='bold')
    
    fig.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Error comparison saved to: {save_path}")
    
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
             label=f'slope {expected_order:g} (expected)')
    
    # Calculate observed order
    observed_order = np.polyfit(np.log(dt_array), np.log(error_array), 1)[0]
    
    ax.set_xlabel('Time Step Δt', fontweight='bold', fontsize=12)
    ax.set_ylabel('Error', fontweight='bold', fontsize=12)
    ax.set_title(f'Convergence Study: {solver_name}', fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(loc='best', fontsize=11)
    
    # Add annotation
    # slope of log(error) against log(dt); halving dt should divide the error by 2^order
    if abs(observed_order - expected_order) < 0.2:
        quality = "matches the expected order (within 0.2)"
        color = '#90EE90'
    elif observed_order > expected_order * 0.8:
        quality = "close to, but not within 0.2 of, the expected order"
        color = '#FFF2CC'
    else:
        quality = "below the expected order"
        color = '#FFCCCC'
    
    text = (f"Expected order: {expected_order}\n"
            f"Observed order: {observed_order:.2f}\n"
            f"{quality}")
    
    ax.text(0.98, 0.03, text, transform=ax.transAxes,
            fontsize=12, va='bottom', ha='right',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.8, edgecolor='black'))
    
    fig.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Convergence plot saved to: {save_path}")
    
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