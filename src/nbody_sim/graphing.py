"""
Figures for one run, in the order create_visualizations writes them:
1. initial positions, velocities, parameters and masses
2. animation (animation.py)
3. orbits and x, y, z against time; 3b a moon around its planet at true scale, if there is one
4. phase space (position against velocity)
5. energy and phase-space volume
Systems with many bodies (galaxies) get disk snapshots instead of 3.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy import signal

from nbody_sim import animation
from nbody_sim.config import (
    ANIMATION_DIR,
    ANIMATION_FRAMES,
    BODIES_PHASE_SPACE,
    FORCE_CALCULATOR,
    FPS,
    PLOT_DIR,
    TRAIL_STEPS,
)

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
    """Initial positions with velocity arrows (3D), the run parameters and the masses."""
    fig = plt.figure(figsize=figsize)

    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.3)

    ax_left = fig.add_subplot(gs[0, 0], projection='3d')

    positions = n_vars[:, 0, :, 0]  # [n_bodies, 3]
    momenta = n_vars[:, 1, :, 0]    # [n_bodies, 3]
    velocities = momenta / n_mass[:, np.newaxis]  # v = p/m

    norm = plt.Normalize(vmin=np.min(n_mass), vmax=np.max(n_mass))
    colors = plt.cm.plasma(norm(n_mass))

    sizes = 100 + 300 * (n_mass / np.max(n_mass))  # Larger for visibility
    scatter = ax_left.scatter(
        positions[:, 0], positions[:, 1], positions[:, 2],
        c=n_mass, cmap='plasma', s=sizes, alpha=0.9,
        edgecolors='black', linewidth=1.5
    )

    pos_range = np.max(positions, axis=0) - np.min(positions, axis=0)
    max_pos_range = np.max(pos_range)
    vel_magnitudes = np.linalg.norm(velocities, axis=1)
    max_vel = np.max(vel_magnitudes)

    # Scale arrows to be 30% of position range for visibility
    arrow_scale = 0.3 * max_pos_range / max_vel if max_vel > 0 else 1.0

    # arrows and labels per body are unreadable (and slow) for many bodies
    labelled = range(len(n_mass)) if len(n_mass) <= MANY_BODIES else range(0)
    for i in labelled:
        ax_left.quiver(
            positions[i, 0], positions[i, 1], positions[i, 2],
            velocities[i, 0] * arrow_scale,
            velocities[i, 1] * arrow_scale,
            velocities[i, 2] * arrow_scale,
            color=colors[i], alpha=0.9, linewidth=2.5,
            arrow_length_ratio=0.25, pivot='tail'
        )

        vel_mag = np.linalg.norm(velocities[i])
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

    for i in labelled:
        ax_left.text(
            positions[i, 0], positions[i, 1], positions[i, 2],
            f'  B{i + 1}', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
        )

    ax_left.set_xlabel('X', fontweight='bold', fontsize=12)
    ax_left.set_ylabel('Y', fontweight='bold', fontsize=12)
    ax_left.set_zlabel('Z', fontweight='bold', fontsize=12)
    ax_left.set_title('Initial Configuration: Positions & Velocity Vectors',
                     fontweight='bold', fontsize=14, pad=20)

    cbar = fig.colorbar(scatter, ax=ax_left, shrink=0.6, pad=0.15, aspect=20)
    cbar.set_label('Mass', fontweight='bold', fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    max_range = np.max([
        np.max(positions[:, 0]) - np.min(positions[:, 0]),
        np.max(positions[:, 1]) - np.min(positions[:, 1]),
        np.max(positions[:, 2]) - np.min(positions[:, 2])
    ]) / 2.0

    mid_x = (np.max(positions[:, 0]) + np.min(positions[:, 0])) / 2
    mid_y = (np.max(positions[:, 1]) + np.min(positions[:, 1])) / 2
    mid_z = (np.max(positions[:, 2]) + np.min(positions[:, 2])) / 2

    padding = max_range * 0.2
    ax_left.set_xlim(mid_x - max_range - padding, mid_x + max_range + padding)
    ax_left.set_ylim(mid_y - max_range - padding, mid_y + max_range + padding)
    ax_left.set_zlim(mid_z - max_range - padding, mid_z + max_range + padding)

    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.4)

    ax_params = fig.add_subplot(gs_right[0, 0])
    ax_params.axis('off')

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

    table = ax_params.table(
        cellText=param_data[1:],  # Data rows
        colLabels=param_data[0],   # Header row
        cellLoc='left',
        loc='center',
        colWidths=[0.5, 0.5]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)  # Taller rows for readability

    for i in range(2):
        cell = table[0, i]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white', fontsize=12)
        cell.set_height(0.12)

    for i in range(1, len(param_data)):
        for j in range(2):
            cell = table[i, j]
            cell.set_facecolor('#F2F2F2' if i % 2 == 0 else 'white')
            cell.set_edgecolor('gray')
            cell.set_height(0.1)

    ax_params.set_title('Simulation Parameters', fontweight='bold', fontsize=14, pad=20)

    ax_mass = fig.add_subplot(gs_right[1, 0])

    if len(n_mass) < 10:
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

        for bar, mass in zip(bars, n_mass):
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
        ax_mass.hist(n_mass, bins = 20,
            facecolor=plt.cm.plasma(norm(n_mass))
        )
        ax_mass.set_xlabel('Mass', fontweight='bold', fontsize=12)
        ax_mass.set_ylabel('Body Count', fontweight='bold', fontsize=12)
        ax_mass.set_ylim(0, np.max(n_mass) * 1.3)  # Add space above bars for labels
        ax_mass.set_title('Mass Distribution', fontweight='bold', fontsize=14, pad=15)
        ax_mass.set_axisbelow(True)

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


def plot_satellite_orbit(n_vars, n_mass, dt, body_names=None, save_path=None, show=True):
    """
    A moon around its planet at true scale (it is too close to the planet to see in the orbit plot):
    left the orbit relative to the planet, coloured by time, right the moon-planet distance over time.
    Nothing is drawn if the system has no moon (animation.find_satellite). Returns the figure or None.
    """
    view = animation.satellite_view(n_vars, n_mass, body_names)
    if view is None:
        return None
    moon, host = view["moon"], view["host"]
    xy = view["xy"]
    t = np.arange(xy.shape[1]) * dt
    distance = np.linalg.norm(n_vars[moon, 0] - n_vars[host, 0], axis=0)
    names = [n.title() for n in body_names] if body_names else [f'Body {i + 1}' for i in range(len(n_mass))]
    colors = plt.cm.tab10(np.arange(len(n_mass)) % 10)

    fig, (ax_orbit, ax_dist) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})
    # line coloured by time: the orbit turns slowly (perturbed by the star), colour shows when
    segments = np.stack([xy[:, :-1].T, xy[:, 1:].T], axis=1)
    points = LineCollection(segments, cmap="viridis", linewidths=0.6 if view["turns"] > 5 else 1.8)
    points.set_array(t[:-1])
    ax_orbit.add_collection(points)
    ax_orbit.plot(0, 0, 'o', color=colors[host], markersize=10, markeredgecolor='black', markeredgewidth=0.5,
                  label=names[host])
    ax_orbit.plot(xy[0, 0], xy[1, 0], 'o', color=colors[moon], markersize=7, markeredgecolor='black',
                  markeredgewidth=0.5, label=f'{names[moon]} at start')
    r = 1.15 * np.abs(xy).max()
    ax_orbit.set_xlim(-r, r)
    ax_orbit.set_ylim(-r, r)
    ax_orbit.set_aspect('equal')
    ax_orbit.set_xlabel('position in the orbit plane, relative to ' + names[host], fontweight='bold')
    ax_orbit.set_ylabel('position in the orbit plane', fontweight='bold')
    ax_orbit.set_title(f'{view["label"]}', fontweight='bold')
    ax_orbit.legend(loc='upper right', fontsize=8)
    ax_orbit.grid(True, alpha=0.3)
    fig.colorbar(points, ax=ax_orbit, label='time', shrink=0.8)

    ax_dist.plot(t, distance, color=colors[moon], lw=1)
    ax_dist.set_xlabel('Time', fontweight='bold')
    ax_dist.set_ylabel(f'distance {names[moon]} - {names[host]}', fontweight='bold')
    turns = view["turns"]  # angle turned around the planet / 2 pi
    period = (f"orbital period {t[-1] / turns:.4g} ({turns:.1f} orbits)" if turns >= 1
              else f"{turns:.2f} of an orbit in this run")
    ax_dist.set_title(f'Distance over time: {distance.min():.4g} to {distance.max():.4g}, {period}',
                      fontweight='bold', fontsize=10)
    ax_dist.grid(True, alpha=0.3)
    fig.suptitle(f'{view["label"]} at true scale', fontsize=14, fontweight='bold')
    fig.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Moon orbit saved to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_trajectory_and_averages(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    dt: float,
    time_steps: int,
    plane: str = 'xz',  # Default to XZ plane for 2D motion
    period_estimate: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (14, 8),
    body_names: Optional[list] = None,
) -> plt.Figure:
    """
    Orbits in one coordinate plane (left) and x(t), y(t), z(t) of every body (right). The time
    panels show about two periods of the last body (period_estimate, found by autocorrelation if None).
    """
    fig = plt.figure(figsize=figsize)

    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 0.8], height_ratios=[1, 1],
                          hspace=0.3, wspace=0.3)

    ax_traj = fig.add_subplot(gs[:, 0])  # Span both rows

    dim_map = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    if plane not in dim_map:
        plane = 'xz'  # Default
        dim1, dim2 = 0, 2
    else:
        dim1, dim2 = dim_map[plane]

    positions = n_vars[:, 0, :, :]
    dim_names = ['x', 'y', 'z']

    colors = plt.cm.tab10(np.arange(len(n_mass)) % 10)
    names =[n.title() for n in body_names] if body_names else [f'Body {i + 1}' for i in range(len(n_mass))]
    # heavier bodies drawn on top, so a planet is not hidden under its moon's line
    z = 2 + np.argsort(np.argsort(np.ravel(n_mass))) / len(n_mass)

    for i in range(len(n_mass)):
        x = positions[i, dim1, :]
        y = positions[i, dim2, :]

        ax_traj.plot(x, y, color=colors[i], alpha=0.8, linewidth=1.5,
                    label=names[i], zorder=z[i])

        ax_traj.plot(x[0], y[0], 'o', color=colors[i], markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5)
        ax_traj.plot(x[-1], y[-1], 's', color=colors[i], markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5)

    ax_traj.set_xlabel(f'{dim_names[dim1].upper()} Position', fontweight='bold')
    ax_traj.set_ylabel(f'{dim_names[dim2].upper()} Position', fontweight='bold')
    ax_traj.set_title(f'Orbital Trajectories ({plane.upper()} plane)',
                     fontweight='bold', fontsize=12)
    ax_traj.set_aspect('equal', adjustable='datalim')
    ax_traj.grid(True, alpha=0.3)

    if len(n_mass) <= 10:
        ax_traj.legend(loc='upper right', fontsize=9)

    ax_avg_x = fig.add_subplot(gs[0, 1])
    time = np.arange(time_steps) * dt

    if period_estimate is None:

        # Assumes the main body is at the last index (heliocentric)
        # the last body is usually the outermost one, with the longest period
        period_estimate = determine_window_for_display(n_vars[:, 0, :, :], dt, body_index=len(n_mass) - 1)

    display_mask = time <= period_estimate * 2 if period_estimate is not None else np.full_like(time, True, dtype = bool)
    display_time = time[display_mask]

    for i in range(len(n_mass)):
        x_pos = positions[i, 0, display_mask]  # <-- Apply the mask to positions
        ax_avg_x.plot(display_time, x_pos, color=colors[i], alpha=0.7, label=names[i], zorder=z[i])

    ax_avg_x.set_xlabel('Time', fontweight='bold')
    ax_avg_x.set_ylabel('X Position', fontweight='bold')
    ax_avg_x.set_title('X Position vs Time', fontweight='bold')
    ax_avg_x.grid(True, alpha=0.3)
    if period_estimate:
        ax_avg_x.axvspan(0, period_estimate, alpha=0.2, color='green', label='Estimated period')
        if len(n_mass) < 5:
            ax_avg_x.legend(loc='upper right', fontsize=8)

    ax_avg_yz = fig.add_subplot(gs[1, 1])

    for i in range(len(n_mass)):
        y_pos = positions[i, 1, display_mask]
        ax_avg_yz.plot(display_time, y_pos, '--', color=colors[i], alpha=0.7,
                      label=f'Y{i + 1}', zorder=z[i])

    for i in range(len(n_mass)):
        z_pos = positions[i, 2, display_mask]
        ax_avg_yz.plot(display_time, z_pos, '-', color=colors[i], alpha=0.7,
                      label=f'Z{i + 1}', zorder=z[i])

    ax_avg_yz.set_xlabel('Time', fontweight='bold')
    ax_avg_yz.set_ylabel('Y/Z Position', fontweight='bold')
    ax_avg_yz.set_title('Y (dashed) and Z (solid) Positions', fontweight='bold')
    ax_avg_yz.grid(True, alpha=0.3)

    if period_estimate:
        ax_avg_yz.axvspan(0, period_estimate, alpha=0.2, color='green')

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
    """Period of body_index from the autocorrelation of its x coordinate (first peak after zero lag), or None."""
    pos_x = positions[body_index, 0, :]
    correlation = signal.correlate(pos_x - np.mean(pos_x), pos_x - np.mean(pos_x), mode='same')
    correlation = correlation[len(correlation) // 2:]  # positive lags
    peaks, _ = signal.find_peaks(correlation, height=0.3 * np.max(correlation))
    return peaks[0] * dt if len(peaks) > 0 else None


def determine_window_for_display(n_vars: np.ndarray, dt: float, body_index: int) -> float:
    """Period of body_index, or of the bodies before it if the run is too short to find one."""
    period_estimate = estimate_orbital_period(n_vars, dt, body_index=body_index)
    if period_estimate is None and body_index > 0:
        print('The time interval is not sufficient to show a full period for the entire system.')
        print('Trying to determine the orbital period using the next body')
        period_estimate = determine_window_for_display(n_vars, dt, body_index = body_index - 1)

    return period_estimate


def plot_phase_space_analysis(
    n_vars: np.ndarray,
    n_mass: np.ndarray,
    dt: float,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    figsize: Tuple[int, int] = (12, 10),
    bodies_per_fig: int = BODIES_PHASE_SPACE
) -> None:
    """Position against velocity of each body, for the coordinates that change; bodies_per_fig bodies per figure."""
    positions = n_vars[:, 0, :, :]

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
        fig, axes = plt.subplots(n_bodies, n_active, figsize=figsize, squeeze=squeeze, constrained_layout=constrained_layout)

        time = np.arange(n_vars.shape[3]) * dt
        body_array = np.array(range(starting_body, starting_body + n_bodies))

        exit_number = n_mass.shape[0]

        for fig_idx, body_idx in enumerate(body_array):

            if body_idx == exit_number:
                break

            for ax_idx, dim_idx in enumerate(active_dims):
                ax = axes[fig_idx, ax_idx]

                pos = n_vars[body_idx, 0, dim_idx, :]
                vel = n_vars[body_idx, 1, dim_idx, :] / n_mass[body_idx]

                points = ax.scatter(pos, vel, c=time, cmap='viridis',
                                s=5, alpha=0.6, edgecolors='none')

                ax.plot(pos[0], vel[0], 'go', markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5, label='Start')
                ax.plot(pos[-1], vel[-1], 'ro', markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5, label='End')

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
        n_plots = n_bodies // bodies_per_fig
        residual = n_bodies % bodies_per_fig

        n_plots += 1 if residual != 0 else 0

        fill_n = len(str(n_plots))

        bodies_array = np.full(n_plots, bodies_per_fig)
        for index, bodies in enumerate(bodies_array):

            index_txt = str(index).zfill(fill_n)
            phase_space(bodies, n_active, figsize, squeeze=False, constrained_layout=True,
                        save_index=index_txt, show=show, starting_body=index * bodies_per_fig)

            show = False

    return None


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
    Kinetic, potential and total energy with the relative energy error, and the phase-space volume
    (product of the one-step Jacobian determinants, 1 for a symplectic integrator) if given.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                   gridspec_kw={'height_ratios': [1, 1]})

    time = np.arange(len(hamiltonian)) * dt

    ax1.plot(time, kinetic_energy, 'b-', label='Kinetic Energy (T)',
            alpha=0.8, linewidth=1.5)
    ax1.plot(time, potential_energy, 'r-', label='Potential Energy (U)',
            alpha=0.8, linewidth=1.5)
    ax1.plot(time, hamiltonian, 'k-', label='Total Energy (H = T + U)',
            linewidth=2)

    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)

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

    ax2.set_ylabel(r'$\prod \det(J_i) - 1$', fontweight='bold')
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
            args.update(body_names=body_names, trail_frames=TRAIL_STEPS, satellite_stride=stride,
                        satellite=animation.satellite_view(n_vars, n_mass, body_names))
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
            body_names=body_names,
            save_path=plot_output_dir / "03_trajectory_analysis.png",
            show=show_plots,
        )
        plot_satellite_orbit(n_vars, n_mass, dt, body_names, save_path=plot_output_dir / "03b_moon_orbit.png",
                             show=show_plots)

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
    'plot_satellite_orbit',
    'plot_trajectory_and_averages',
]
