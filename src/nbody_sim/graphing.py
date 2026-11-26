"""
N-body simulation visualization module for demo and analysis.
Implements the team's agreed-upon plot ordering:

1. Initial System Configuration - 3D positions + velocity vectors + mass distribution + parameters
2. Animation - orbits with fading trails (flat view for planar motion), disk views for many bodies
3. Trajectory + Position Analysis - Orbit trajectories + average position over time
4. Phase Space - Position vs velocity for each body
5. Conservation Laws - Energy + Jacobian determinant (Liouville's theorem)

All figures are designed to minimize pop-up windows during demos
by combining related information into single, well-organized figures.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Union, Tuple

from nbody_sim import animation
from nbody_sim.config import ANIMATION_FRAMES, FPS, PLOT_DIR, ANIMATION_DIR, TRAIL_STEPS, BODIES_PHASE_SPACE, FORCE_CALCULATOR


# systems with more bodies than this get the disk views instead of per-body trails
MANY_BODIES = 50


def plot_disk_snapshots(n_vars, n_mass, dt, save_path=None, show=True, fractions=(0, 0.025, 0.1, 0.4, 1)):
    """Face-on snapshots of a many-body system, coloured by initial angle.
    Snapshot times are fractions of the run; early ones show the winding by differential rotation."""
    extent = animation.disk_view_extent(n_vars, n_mass)
    colors = animation.disk_colors(n_vars, n_mass)
    m = n_mass.ravel()
    sizes = np.where(m > 10 * np.median(m), 60.0, 4.0)
    steps = (np.asarray(fractions) * (n_vars.shape[3] - 1)).astype(int)

    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 4.4), facecolor="black")
    for ax, k in zip(axes, steps):
        ax.set_facecolor("black")
        ax.scatter(n_vars[:, 0, 0, k], n_vars[:, 0, 1, k], s=sizes, c=colors, linewidths=0)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {k * dt:.2f}", color="white")
    fig.suptitle("Face-on view, colour = initial angle", color="white")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor="black")
        print(f"  Disk snapshots saved to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ============================================================================
# 1. INITIAL SYSTEM CONFIGURATION
# ============================================================================


def plot_initial_configuration(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    dt: float,
    time_steps: int,
    scenario_name: str = "",
    integrator: str = "",
    G: float = 1.0,
    tolerance: float = 0.05,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (16, 7)  # Wider figure for better spacing
) -> plt.Figure:
    """
    Plot 1: Initial system configuration with 3D positions, velocity vectors,
    mass distribution, and simulation parameters.
    
    Features clean, spacious layout with:
    - Left: 3D positions with velocity vectors (60% width)
    - Right top: Clean parameter table with clear formatting
    - Right bottom: Mass distribution with better visibility
    """
    fig = plt.figure(figsize=figsize)

    # Create grid layout with better proportions
    # Left: 3D plot (60%), Right: Info panel (40%)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.3)
    
    # ========== LEFT: 3D Initial Positions with Velocity Vectors ==========
    ax_left = fig.add_subplot(gs[0, 0], projection='3d')
    
    # Extract initial positions and velocities
    positions = n_vars[:, 0, :, 0]  # [n_bodies, 3]
    momenta = n_vars[:, 1, :, 0]    # [n_bodies, 3]
    velocities = momenta / n_mass[:, np.newaxis]  # v = p/m
    
    # Color by mass with better colormap
    norm = plt.Normalize(vmin=np.min(n_mass), vmax=np.max(n_mass))
    colors = plt.cm.plasma(norm(n_mass))
    
    # Plot bodies as spheres (size proportional to mass)
    sizes = 100 + 300 * (n_mass / np.max(n_mass))  # Larger for visibility
    scatter = ax_left.scatter(
        positions[:, 0], positions[:, 1], positions[:, 2],
        c=n_mass, cmap='plasma', s=sizes, alpha=0.9,
        edgecolors='black', linewidth=1.5
    )
    
    # Add velocity vectors as arrows with better scaling
    pos_range = np.max(positions, axis=0) - np.min(positions, axis=0)
    max_pos_range = np.max(pos_range)
    vel_magnitudes = np.linalg.norm(velocities, axis=1)
    max_vel = np.max(vel_magnitudes)
    
    # Scale arrows to be 30% of position range for visibility
    arrow_scale = 0.3 * max_pos_range / max_vel if max_vel > 0 else 1.0
    
    # arrows and labels per body are unreadable (and slow) for many bodies
    labelled = range(len(n_mass)) if len(n_mass) <= MANY_BODIES else range(0)
    for i in labelled:
        # Draw velocity vector
        ax_left.quiver(
            positions[i, 0], positions[i, 1], positions[i, 2],
            velocities[i, 0] * arrow_scale, 
            velocities[i, 1] * arrow_scale, 
            velocities[i, 2] * arrow_scale,
            color=colors[i], alpha=0.9, linewidth=2.5, 
            arrow_length_ratio=0.25, pivot='tail'
        )

        vel_mag = np.linalg.norm(velocities[i])
        # Position the text at the tip of the arrow
        label_pos = positions[i] + (velocities[i] * arrow_scale * 1.1)
        ax_left.text(
            label_pos[0], label_pos[1], label_pos[2],
            f'{vel_mag:.2f}', 
            color=colors[i], 
            fontweight='bold', 
            fontsize=9,
            ha='center',
            va='bottom'
        )
    
    # Add body labels with better positioning
    for i in labelled:
        ax_left.text(
            positions[i, 0], positions[i, 1], positions[i, 2],
            f'  B{i + 1}', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
        )
    
    # Styling
    ax_left.set_xlabel('X', fontweight='bold', fontsize=12)
    ax_left.set_ylabel('Y', fontweight='bold', fontsize=12)
    ax_left.set_zlabel('Z', fontweight='bold', fontsize=12)
    ax_left.set_title('Initial Configuration: Positions & Velocity Vectors', 
                     fontweight='bold', fontsize=14, pad=20)
    
    # Add colorbar for masses
    cbar = fig.colorbar(scatter, ax=ax_left, shrink=0.6, pad=0.15, aspect=20)
    cbar.set_label('Mass', fontweight='bold', fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    
    # Set equal aspect ratio with padding
    max_range = np.max([
        np.max(positions[:, 0]) - np.min(positions[:, 0]),
        np.max(positions[:, 1]) - np.min(positions[:, 1]),
        np.max(positions[:, 2]) - np.min(positions[:, 2])
    ]) / 2.0
    
    mid_x = (np.max(positions[:, 0]) + np.min(positions[:, 0])) / 2
    mid_y = (np.max(positions[:, 1]) + np.min(positions[:, 1])) / 2
    mid_z = (np.max(positions[:, 2]) + np.min(positions[:, 2])) / 2
    
    # Add 20% padding
    padding = max_range * 0.2
    ax_left.set_xlim(mid_x - max_range - padding, mid_x + max_range + padding)
    ax_left.set_ylim(mid_y - max_range - padding, mid_y + max_range + padding)
    ax_left.set_zlim(mid_z - max_range - padding, mid_z + max_range + padding)

    # ========== RIGHT: Clean Information Panel ==========
    # Create two subpanels with better spacing
    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.4)
    
    # ----- RIGHT TOP: Parameter Table (Clean, Spacious) -----
    ax_params = fig.add_subplot(gs_right[0, 0])
    ax_params.axis('off')
    
    # Create a clean table using matplotlib's table function
    param_data = [
        ["Parameter", "Value"],
        ["Scenario", scenario_name if len(scenario_name) < 20 else scenario_name[:18] + '...'],
        ["Integrator", integrator],
        ["Strategy", FORCE_CALCULATOR],
        ["Number of bodies", f"{len(n_mass)}"],
        ["Time steps", f"{time_steps}"],
        ["dt", f"{dt:.2e}"],
        ["Total time", f"{time_steps * dt:.2e}"],
        ["G", f"{G}"],
        ["Tolerance", f"{tolerance:.2e}"]
    ]
    
    # Create table with better formatting
    table = ax_params.table(
        cellText=param_data[1:],  # Data rows
        colLabels=param_data[0],   # Header row
        cellLoc='left',
        loc='center',
        colWidths=[0.5, 0.5]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)  # Taller rows for readability
    
    # Style header row
    for i in range(2):
        cell = table[0, i]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white', fontsize=12)
        cell.set_height(0.12)
    
    # Style data rows
    for i in range(1, len(param_data)):
        for j in range(2):
            cell = table[i, j]
            cell.set_facecolor('#F2F2F2' if i % 2 == 0 else 'white')
            cell.set_edgecolor('gray')
            cell.set_height(0.1)
    
    ax_params.set_title('Simulation Parameters', fontweight='bold', fontsize=14, pad=20)
    
    # ----- RIGHT BOTTOM: Mass Distribution (Larger, Clearer) -----
    ax_mass = fig.add_subplot(gs_right[1, 0])
    
    if len(n_mass) < 10:
        # Create more visible bar chart
        bars = ax_mass.bar(
            np.arange(len(n_mass)) + 1,
            n_mass,
            color=plt.cm.plasma(norm(n_mass)),
            edgecolor='black', 
            linewidth=1.5,
            width=0.6,
        )

        ax_mass.set_xlabel('Body Index', fontweight='bold', fontsize=12)
        ax_mass.set_ylabel('Mass (log scale)', fontweight='bold', fontsize=12)
        ax_mass.set_yscale('log')
        ax_mass.set_ylim(np.min(n_mass) * 0.1, np.max(n_mass) * 5e3)
        ax_mass.set_title('Mass Distribution', fontweight='bold', fontsize=14, pad=15)
        ax_mass.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax_mass.set_axisbelow(True)

        # Add mass values on top of bars with better positioning
        for i, (bar, mass) in enumerate(zip(bars, n_mass)):
            height = bar.get_height()
            ax_mass.text(
                bar.get_x() + bar.get_width()/2.,
                height * 2,
                f'{mass:.2e}',
                ha='center',
                va='bottom',
                fontsize=9,
                fontweight='bold',
                rotation=90,
            )
    else:
        # Create mass histogram
        ax_mass.hist(n_mass, bins = 20,
            #density=True, histtype='barstacked',
            facecolor=plt.cm.plasma(norm(n_mass))
        )
        # Customize mass plot
        ax_mass.set_xlabel('Mass', fontweight='bold', fontsize=12)
        ax_mass.set_ylabel('Body Count', fontweight='bold', fontsize=12)
        ax_mass.set_ylim(0, np.max(n_mass) * 1.3)  # Add space above bars for labels
        ax_mass.set_title('Mass Distribution', fontweight='bold', fontsize=14, pad=15)
        ax_mass.set_axisbelow(True)
    
    # Main title
    plt.suptitle(
        f'N-Body Simulation: {scenario_name}', 
        fontsize=18, 
        fontweight='bold', 
    )
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Initial configuration saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


# ============================================================================
# 2. ANIMATION
# ============================================================================

# Note: Animation is handled by animation.py
# This function integrates it into the same interface
# ============================================================================
# 3. TRAJECTORY + AVERAGE POSITION ANALYSIS
# ============================================================================

def viewing_plane(n_vars):
    """
    Coordinate plane to draw the orbits in, and a label. Uses the principal axes of the motion
    (as the animation does), so planar motion is found in any orientation.
    """
    basis, labels, planar = animation.plane_of_motion(n_vars[:, 0])
    if planar and labels[0] in "xyz":
        plane = labels[0] + labels[1]
        return plane, f"2D motion ({plane[0]}-{plane[1]} plane)"
    # tilted plane or 3D: the two coordinates with the largest spread
    spread = np.ptp(n_vars[:, 0], axis=(0, 2))
    keep = sorted(np.argsort(spread)[-2:])
    plane = "xyz"[keep[0]] + "xyz"[keep[1]]
    return plane, "2D motion (tilted plane)" if planar else "3D motion"


def plot_trajectory_and_averages(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    dt: float,
    time_steps: int,
    plane: str = 'xz',  # Default to XZ plane for 2D motion
    period_estimate: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (14, 8)
) -> plt.Figure:
    """
    Plot 3: Combined trajectory plot and average position analysis.
    
    Features:
    - High-quality trajectory plot in the chosen plane
    - Average position (x, y, z) over time
    - Automatic period detection for zoomed view
    - Body labels and color coding
    
    Parameters
    ----------
    n_vars : np.ndarray
        Simulation data
    n_mass : np.ndarray
        Masses for each body
    dt : float
        Time step size
    time_steps : int
        Number of time steps
    plane : str
        Which plane to plot: 'xy', 'xz', 'yz' (default 'xz')
    period_estimate : float, optional
        Estimated orbital period for zoomed view. If None, attempts to detect.
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    
    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    fig = plt.figure(figsize=figsize)
    
    # Create grid: left side trajectory, right side position analysis
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 0.8], height_ratios=[1, 1],
                          hspace=0.3, wspace=0.3)
    
    # ========== LEFT TOP: High-quality Trajectory Plot ==========
    ax_traj = fig.add_subplot(gs[:, 0])  # Span both rows
    
    # Map plane to dimensions
    dim_map = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    if plane not in dim_map:
        plane = 'xz'  # Default
        dim1, dim2 = 0, 2
    else:
        dim1, dim2 = dim_map[plane]
    
    positions = n_vars[:, 0, :, :]
    dim_names = ['x', 'y', 'z']
    
    # Color by body
    colors = plt.cm.tab10(np.arange(len(n_mass)) / max(len(n_mass), 1))
    
    # Plot trajectories with high quality
    for i in range(len(n_mass)):
        x = positions[i, dim1, :]
        y = positions[i, dim2, :]
        
        # Main trajectory with gradient alpha
        ax_traj.plot(x, y, color=colors[i], alpha=0.8, linewidth=1.5,
                    label=f'Body {i + 1}')
        
        # Mark start and end
        ax_traj.plot(x[0], y[0], 'o', color=colors[i], markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5)
        ax_traj.plot(x[-1], y[-1], 's', color=colors[i], markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5)
    
    # Styling
    ax_traj.set_xlabel(f'{dim_names[dim1].upper()} Position', fontweight='bold')
    ax_traj.set_ylabel(f'{dim_names[dim2].upper()} Position', fontweight='bold')
    ax_traj.set_title(f'Orbital Trajectories ({plane.upper()} plane)', 
                     fontweight='bold', fontsize=12)
    ax_traj.set_aspect('equal', adjustable='datalim')
    ax_traj.grid(True, alpha=0.3)

    if len(n_mass) < 5:
        ax_traj.legend(loc='best', fontsize=9)
    
    # ========== RIGHT TOP: Average X Position over Time ==========
    ax_avg_x = fig.add_subplot(gs[0, 1])
    time = np.arange(time_steps) * dt
    
    # Determine time window for display
    if period_estimate is None:
        
        # Assumes the main body is at the last index (heliocentric)
        period_estimate = determine_window_for_display(n_vars[:, 0, :, :], dt, body_index = -1) 

    display_mask = time <= period_estimate * 2 if period_estimate is not None else np.full_like(time, True, dtype = bool)
    display_time = time[display_mask]
    
    for i in range(len(n_mass)):
        x_pos = positions[i, 0, display_mask]  # <-- Apply the mask to positions
        ax_avg_x.plot(display_time, x_pos, color=colors[i], alpha=0.7, label=f'Body {i + 1}')

    ax_avg_x.set_xlabel('Time', fontweight='bold')
    ax_avg_x.set_ylabel('X Position', fontweight='bold')
    ax_avg_x.set_title('X Position vs Time', fontweight='bold')
    ax_avg_x.grid(True, alpha=0.3)
    if period_estimate:
        ax_avg_x.axvspan(0, period_estimate, alpha=0.2, color='green', label='Estimated period')
        if len(n_mass) < 5:
            ax_avg_x.legend(loc='upper right', fontsize=8)
    
    # ========== RIGHT BOTTOM: Average Y and Z Position ==========
    ax_avg_yz = fig.add_subplot(gs[1, 1])
    
    # Plot Y positions (dashed)
    for i in range(len(n_mass)):
        y_pos = positions[i, 1, display_mask]
        ax_avg_yz.plot(display_time, y_pos, '--', color=colors[i], alpha=0.7,
                      label=f'Y{i + 1}')
    
    # Plot Z positions (solid)
    for i in range(len(n_mass)):
        z_pos = positions[i, 2, display_mask]
        ax_avg_yz.plot(display_time, z_pos, '-', color=colors[i], alpha=0.7,
                      label=f'Z{i + 1}')
    
    ax_avg_yz.set_xlabel('Time', fontweight='bold')
    ax_avg_yz.set_ylabel('Y/Z Position', fontweight='bold')
    ax_avg_yz.set_title('Y (dashed) and Z (solid) Positions', fontweight='bold')
    ax_avg_yz.grid(True, alpha=0.3)
    
    if period_estimate:
        ax_avg_yz.axvspan(0, period_estimate, alpha=0.2, color='green')
    
    # Add info box about motion
    motion_text = viewing_plane(n_vars)[1]
    ax_traj.text(0.02, 0.98, motion_text, transform=ax_traj.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Orbital Analysis: Trajectories & Position Evolution', 
                fontsize=14, fontweight='bold')
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Trajectory analysis saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def estimate_orbital_period(
    positions: np.ndarray,
    dt: float,
    body_index: int = 0
) -> Optional[float]:
    """
    Estimate orbital period from position data using autocorrelation.
    
    Parameters
    ----------
    positions : np.ndarray
        Position data of shape [n_bodies, 3, time_steps]
    dt : float
        Time step size
    body_index : int
        Which body to analyze (usually the primary)
    
    Returns
    -------
    float or None
        Estimated period in time units, or None if detection fails
    """
    try:
        from scipy import signal
        
        # Use a single coordinate axis (X-axis) for full-cycle period detection
        pos_x = positions[body_index, 0, :] 
        
        # Autocorrelation
        correlation = signal.correlate(pos_x - np.mean(pos_x), pos_x - np.mean(pos_x), mode='same')
        correlation = correlation[len(correlation)//2:]  # Keep positive lags
        
        # Find peaks
        peaks, _ = signal.find_peaks(correlation, height=0.3*np.max(correlation))
        
        if len(peaks) > 0:
            # First peak after zero lag is the period
            period_steps = peaks[0]
            return period_steps * dt
    except ImportError:
        pass
    
    return None

def determine_window_for_display(n_vars: np.ndarray, dt: float, body_index: int) -> float:
    
    # Assumes the main body is at the last index
    period_estimate = estimate_orbital_period(n_vars, dt, body_index = body_index) 

    # In case the there is not enough information to determine a global period
    if period_estimate is None and body_index > 0:
        print('The time interval is not sufficient to show a full period for the entire system.')
        print('Trying to determine the orbital period using the next body')
        period_estimate = determine_window_for_display(n_vars, dt, body_index = body_index - 1)

    return period_estimate


# ============================================================================
# 4. PHASE SPACE PLOT
# ============================================================================

def plot_phase_space_analysis(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    dt: float,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (12, 10),
    bodies_per_fig: int = BODIES_PHASE_SPACE
) -> None:
    """
    Plot 4: Phase space analysis (position vs velocity) for each body.
    
    Shows the Hamiltonian phase space for active dimensions only.
    Start and end points are marked for trajectory tracking.
    
    Parameters
    ----------
    n_vars : np.ndarray
        Simulation data
    n_mass : np.ndarray
        Masses for each body
    dt : float
        Time step size
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    bodies_per_fig : int
        Number of bodies to be displayed in one plot
    
    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    positions = n_vars[:, 0, :, :]
    
    # Detect active dimensions (non-constant)
    active_dims = []
    dim_names = ['x', 'y', 'z']
    for dim in range(3):
        variation = np.max(positions[:, dim, :]) - np.min(positions[:, dim, :])
        if variation > 1e-10:
            active_dims.append(dim)
    
    n_bodies = len(n_mass)
    n_active = len(active_dims)

    def phase_space(n_bodies:int, n_active:int, figsize:tuple, squeeze:bool=False, 
                    constrained_layout:bool=True, save_index:str=None, save_path:str=save_path, show:bool=True,
                    starting_body:int = 0):
        # Create subplot grid
        fig, axes = plt.subplots(n_bodies, n_active, figsize=figsize, squeeze=squeeze, constrained_layout=constrained_layout)
        
        time = np.arange(n_vars.shape[3]) * dt
        body_array = np.array(range(starting_body, starting_body + n_bodies))

        exit_number = n_mass.shape[0]

        for fig_idx, body_idx in enumerate(body_array):

            if body_idx == exit_number: break

            for ax_idx, dim_idx in enumerate(active_dims):
                ax = axes[fig_idx, ax_idx]
                
                # Extract position and velocity
                pos = n_vars[body_idx, 0, dim_idx, :]
                vel = n_vars[body_idx, 1, dim_idx, :] / n_mass[body_idx]
                
                # Plot phase space trajectory with time coloring
                points = ax.scatter(pos, vel, c=time, cmap='viridis', 
                                s=5, alpha=0.6, edgecolors='none')
                
                # Mark start and end
                ax.plot(pos[0], vel[0], 'go', markersize=8, 
                    markeredgecolor='black', markeredgewidth=0.5, label='Start')
                ax.plot(pos[-1], vel[-1], 'ro', markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5, label='End')
                
                # Labels
                if fig_idx == n_bodies - 1:
                    ax.set_xlabel(f'Position ({dim_names[dim_idx]})', fontweight='bold')
                if ax_idx == 0:
                    ax.set_ylabel(f'Body {body_idx + 1}\nVelocity', fontweight='bold')
                
                ax.grid(True, alpha=0.3)
                
        cbar = fig.colorbar(points, ax=axes, shrink=0.9, pad=0.03)
        cbar.set_label('Time', fontweight='bold')
        plt.suptitle('Phase Space: Position vs Velocity', fontsize=14, fontweight='bold')
        
        if save_path:
            
            if save_index is None:
                save_path = Path(save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"  Phase space plot saved to: {save_path}")
            else:
                save_path = save_path.parents[0] / '04_phase_space' / f'04_phase_space_{save_index}.png'
                save_path.parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"  Phase space plot saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)


    if n_bodies < bodies_per_fig:
        phase_space(n_bodies, n_active, figsize, squeeze=False, constrained_layout=True, save_index=None, save_path=save_path, show=show)
    else:
        # Calculate the number of plots needed
        n_plots = n_bodies // bodies_per_fig
        residual = n_bodies % bodies_per_fig

        n_plots += 1 if residual != 0 else 0

        fill_n = len(str(n_plots))

        bodies_array = np.array([bodies_per_fig for i in range(n_plots)])
        #bodies_array[-1] = residual if residual != 0 else bodies_per_fig

        show = show
        for index, bodies in enumerate(bodies_array):

            index_txt = str(index).zfill(fill_n)
            phase_space(bodies, n_active, figsize, squeeze=False, constrained_layout=True, 
                        save_index=index_txt, show=show, starting_body=index * bodies_per_fig)

            show = False
    
    return None


# ============================================================================
# 5. CONSERVATION LAWS
# ============================================================================

def plot_conservation_laws(
    hamiltonian: np.ndarray,
    kinetic_energy: np.ndarray,
    potential_energy: np.ndarray,
    dt: float,
    jacobian_determinants: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """
    Plot 5: Conservation laws - Energy and Phase Space Volume.
    
    Top panel: Energy conservation (T, U, H)
    Bottom panel: Phase space volume conservation (Liouville's theorem)
    
    Parameters
    ----------
    hamiltonian : np.ndarray
        Total energy at each time step
    kinetic_energy : np.ndarray
        Kinetic energy at each time step
    potential_energy : np.ndarray
        Potential energy at each time step
    dt : float
        Time step size
    jacobian_determinants : np.ndarray, optional
        Jacobian determinants at each time step (for symplectic integrators)
    save_path : str or Path, optional
        Path to save figure
    show : bool
        Whether to display the plot
    figsize : tuple
        Figure size
    
    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, 
                                   gridspec_kw={'height_ratios': [1, 1]})
    
    time = np.arange(len(hamiltonian)) * dt
    
    # ========== TOP: Energy Conservation ==========
    ax1.plot(time, kinetic_energy, 'b-', label='Kinetic Energy (T)', 
            alpha=0.8, linewidth=1.5)
    ax1.plot(time, potential_energy, 'r-', label='Potential Energy (U)', 
            alpha=0.8, linewidth=1.5)
    ax1.plot(time, hamiltonian, 'k-', label='Total Energy (H = T + U)', 
            linewidth=2)
    
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    
    # Energy conservation error
    if len(hamiltonian) > 1 and hamiltonian[0] != 0:
        rel_error = np.abs((hamiltonian - hamiltonian[0]) / hamiltonian[0])
        max_error = np.max(rel_error)
        mean_error = np.mean(rel_error)
        
        error_text = (f"Energy Conservation:\n"
                     f"Max error: {max_error:.2e}\n"
                     f"Mean error: {mean_error:.2e}")
        
        ax1.text(0.98, 0.98, error_text, transform=ax1.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    ax1.set_ylabel('Energy', fontweight='bold')
    ax1.set_title('Conservation of Energy', fontweight='bold', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    if jacobian_determinants is not None:
        deviation = np.cumprod(jacobian_determinants) - 1
        ax2.plot(time, deviation, 'g-', linewidth=2)
        ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
        error_text = f"Jacobian Determinant Conservation:\nMax error: {np.max(np.abs(deviation)):.2e}"
        ax2.text(0.98, 0.98, error_text, transform=ax2.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    else:
        ax2.text(0.5, 0.5, "No Jacobian determinants in this run",
                 ha='center', va='center', transform=ax2.transAxes)

    ax2.set_ylabel(rf'$\prod \det(J_i) - 1$', fontweight='bold')
    ax2.set_title('Conservation of Phase Space Volume (Liouville)',
                    fontweight='bold', fontsize=12)
    
    ax2.set_xlabel('Time', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Conservation Laws', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Conservation laws plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig

def create_visualizations(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    hamiltonian: np.ndarray,
    kinetic_energy: np.ndarray,
    potential_energy: np.ndarray,
    jacobian_determinants: Optional[np.ndarray],
    dt: float,
    time_steps: int,
    run_name: str = "demo_run",
    chosen_integrator: str = "Velocity_Verlet",
    G: float = 1.0,
    tolerance: float = 0.05,
    show_plots: bool = True,
    animate: bool = True,
    body_names: Optional[list] = None,
    subtitle: str = "",
) -> None:
    """
    Create all five plots (and the animation) for one run.
    """
    many_bodies = len(n_mass) > MANY_BODIES

    plot_output_dir = PLOT_DIR / run_name
    plot_output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Initial system configuration")
    plot_initial_configuration(
        n_vars=n_vars,
        n_mass=n_mass,
        dt=dt,
        time_steps=time_steps,
        scenario_name=run_name.replace('-', ' ').title(),
        integrator=chosen_integrator,
        G=G,
        tolerance=tolerance,
        save_path=plot_output_dir / "01_initial_configuration.png",
        show=show_plots,
    )

    if animate:
        print("\n[2/5] Animation")
        animation_file = ANIMATION_DIR / f"anim_{run_name}.mp4"
        ANIMATION_DIR.mkdir(parents=True, exist_ok=True)
        # same number of frames whatever the run length or save_every
        stride = max(1, round(n_vars.shape[3] / ANIMATION_FRAMES))
        args = dict(n_vars=n_vars[:, :, :, ::stride], n_mass=n_mass, dt=dt * stride,
                    title=animation.pretty_name(run_name), subtitle=subtitle,
                    hamiltonian=None if hamiltonian is None else hamiltonian[::stride], fps=FPS,
                    show=show_plots)
        if many_bodies:
            animate_fn = animation.animate_many_bodies
        else:
            animate_fn = animation.animate_few_bodies
            args.update(body_names=body_names, trail_frames=TRAIL_STEPS)
        try:
            animate_fn(save_path=animation_file, **args)
        except ValueError as e:
            # no ffmpeg installed, pillow can only write gif
            print(f"  MP4 export failed ({e}), writing a GIF instead")
            animate_fn(save_path=animation_file.with_suffix('.gif'), **args)
    else:
        print("\n[2/5] Animation skipped")

    if many_bodies:
        print("\n[3/5] Disk snapshots")
        plot_disk_snapshots(n_vars, n_mass, dt, save_path=plot_output_dir / "03_disk_snapshots.png",
                            show=show_plots)
    else:
        print("\n[3/5] Trajectories and positions")
        plot_plane = viewing_plane(n_vars)[0]
        plot_trajectory_and_averages(
            n_vars=n_vars,
            n_mass=n_mass,
            dt=dt,
            time_steps=time_steps,
            plane=plot_plane,
            save_path=plot_output_dir / "03_trajectory_analysis.png",
            show=show_plots,
        )

    print("\n[4/5] Phase space")
    # one figure per BODIES_PHASE_SPACE bodies; for many bodies only the first figure
    shown = slice(BODIES_PHASE_SPACE) if many_bodies else slice(None)
    plot_phase_space_analysis(
        n_vars=n_vars[shown],
        n_mass=n_mass[shown],
        dt=dt,
        save_path=plot_output_dir / "04_phase_space.png",
        show=show_plots,
    )

    print("\n[5/5] Conservation laws")
    plot_conservation_laws(
        hamiltonian=hamiltonian,
        kinetic_energy=kinetic_energy,
        potential_energy=potential_energy,
        dt=dt,
        jacobian_determinants=jacobian_determinants,
        save_path=plot_output_dir / "05_conservation_laws.png",
        show=show_plots,
    )

    print(f"\nFigures saved to {plot_output_dir}")


__all__ = [
    'create_visualizations',
    'estimate_orbital_period',
    'plot_conservation_laws',
    'plot_initial_configuration',
    'plot_phase_space_analysis',
    'plot_trajectory_and_averages',
]
