"""
Animations of simulation results.

animate_few_bodies:  orbits with fading trails. Planar systems are drawn flat,
                     3D systems with a slowly turning camera.
animate_many_bodies: face-on and edge-on view for disks, no trails.
Both are drawn in the centre-of-mass frame and can show the energy error below.
"""
import re

import matplotlib.animation as mpl_animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from tqdm import tqdm

from nbody_sim.config import SHOW_PROGRESS_BAR

BACKGROUND = "#0b0d17"
FOREGROUND = "0.75"
PALETTE = ["#ffd166", "#4cc9f0", "#f72585", "#80ed99", "#ff9f1c", "#b388ff",
           "#90e0ef", "#e9ff70", "#ff6b6b", "#c0fdfb"]


def pretty_name(name):
    words = name.replace("_", " ").replace("-", " ").split()
    text = " ".join(w[:1].upper() + w[1:] for w in words)  # not .title(): "3planets" would become "3Planets"
    return re.sub(r"(\d{4}) (\d{2}) (\d{2})", r"\1-\2-\3", text)  # keep dates


def body_colors(n_mass):
    """Distinct bright colours; a dominant body (star) is gold."""
    m = n_mass.ravel()
    colors = [PALETTE[(i + 1) % len(PALETTE)] for i in range(len(m))]
    heaviest = np.argmax(m)
    if len(m) > 1 and m[heaviest] > 10 * np.median(np.delete(m, heaviest)):
        colors[heaviest] = PALETTE[0]
    elif len(m) <= len(PALETTE):
        colors = PALETTE[:len(m)]
    return colors


def body_sizes(n_mass, smallest=25.0, largest=260.0):
    """
    Marker area. Masses within a factor 1000: as for equal density, radius ~ m^(1/3) (area ~ m^(2/3)), so a
    body of half the mass is drawn with 0.79 times the radius. Wider ranges (a star with planets) would make
    the light bodies invisible, so there the area grows with log mass instead.
    """
    m = np.asarray(n_mass, dtype=float).ravel()
    if m.max() / m.min() < 1 + 1e-12:
        return np.full(m.shape, 70.0)  # equal masses
    if m.max() / m.min() <= 1e3:
        return np.maximum(smallest, largest * (m / m.max()) ** (2 / 3))
    logm = np.log10(m)
    return smallest + (largest - smallest) * (logm - logm.min()) / np.ptp(logm)


def com_positions(n_vars, n_mass):
    """
    Positions (N, 3, T) relative to the centre of mass. If the total momentum changes
    (external forces, e.g. frozen bodies) that frame is not inertial, so positions stay as they are.
    """
    m = n_mass.ravel()
    q = n_vars[:, 0]
    total_p = n_vars[:, 1].sum(axis=0)
    scale = np.abs(n_vars[:, 1]).sum(axis=0).max() + 1e-300
    if np.ptp(total_p, axis=1).max() > 1e-6 * scale:
        return q
    return q - np.einsum("i,ijt->jt", m, q)[None] / m.sum()


def plane_of_motion(q, flatness=0.05):
    """
    Basis (2, 3) of the plane the bodies move in, axis labels, and whether the motion is planar.
    Uses the principal axes of all positions; if the plane is a coordinate plane its axes are kept.
    """
    points = q.transpose(0, 2, 1).reshape(-1, 3)
    _, s, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    planar = s[2] <= flatness * s[0]
    normal = vt[2]
    k = np.argmax(np.abs(normal))
    if abs(normal[k]) > 0.99:
        keep = [i for i in range(3) if i != k]
        basis = np.eye(3)[keep]
        labels = ["xyz"[i] for i in keep]
    else:
        basis = vt[:2]
        labels = ["in-plane 1", "in-plane 2"]
    return basis, labels, planar


def find_satellite(n_vars, n_mass):
    """
    First (moon, host) pair: the moon's nearest body is heavier, but light compared to the heaviest, and the
    moon stays inside its Hill radius a (m_host / 3 m_central)^(1/3), where the host's pull beats the
    tide of the central body. None if there is no such pair.
    """
    m = n_mass.ravel()
    q = n_vars[:, 0]
    central = np.argmax(m)
    for i in np.argsort(m):
        if i == central:
            continue
        d = np.linalg.norm(q - q[i], axis=1).mean(axis=1)
        d[i] = np.inf
        host = int(np.argmin(d))
        # the Hill radius only means something if the host is much lighter than the central body
        if host != central and m[i] < m[host] < 0.1 * m[central]:
            a = np.linalg.norm(q[host] - q[central], axis=0).mean()
            hill = a * (m[host] / (3 * m[central])) ** (1 / 3)
            if np.linalg.norm(q[i] - q[host], axis=0).max() < hill:
                return int(i), host
    return None


def satellite_view(n_vars, n_mass, body_names=None):
    """
    Data for a zoomed panel of a moon around its host, or None: positions relative to the host
    in the moon's orbit plane (2, T), samples per moon orbit, label and the two body indices.
    """
    pair = find_satellite(n_vars, n_mass)
    if pair is None:
        return None
    moon, host = pair
    rel = n_vars[moon, 0] - n_vars[host, 0]                       # (3, T)
    basis, _, _ = plane_of_motion(rel[None], flatness=1.0)
    xy = basis @ rel
    turns = abs(np.unwrap(np.arctan2(xy[1], xy[0]))[-1] - np.arctan2(xy[1], xy[0])[0]) / (2 * np.pi)
    per_orbit = int(rel.shape[1] / turns) if turns >= 1 else rel.shape[1]
    names = body_names or [f"body {k + 1}" for k in range(len(n_mass))]
    return {"xy": xy, "per_orbit": per_orbit, "turns": turns, "moon": moon, "host": host,
            "label": f"{names[moon].title()} around {names[host].title()}"}


def emptiest_corner(ax, points, size=0.3, avoid=("upper right",)):
    """
    Inset box [x0, y0, w, h] in axes coordinates for the corner of ax with the fewest of the data
    points (2, M) under it, so the inset does not hide orbits. Corners in `avoid` (legend) come last.
    """
    ax.apply_aspect()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    u = (points[0] - x0) / (x1 - x0)
    v = (points[1] - y0) / (y1 - y0)
    pad = 0.02
    corners = {"lower left": (pad, pad), "lower right": (1 - pad - size, pad),
               "upper left": (pad, 1 - pad - size), "upper right": (1 - pad - size, 1 - pad - size)}

    def covered(name):
        a, b = corners[name]
        inside = np.count_nonzero((u > a) & (u < a + size) & (v > b) & (v < b + size))
        return (name in avoid, inside)

    a, b = corners[min(corners, key=covered)]
    return [a, b, size, size]


def _satellite_panel(ax, view, colors, sizes, stride, main_extent):
    """Draws the moon around its host into ax; returns a function that draws frame i."""
    _style_axis(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    xy = view["xy"]
    r = 1.25 * np.abs(xy).max()
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")
    ax.text(0.5, 0.97, f"{view['label']}, zoom x{main_extent / r:.0f}", transform=ax.transAxes, ha="center",
            va="top", color=FOREGROUND, fontsize=7)
    ax.scatter([0], [0], s=sizes[view["host"]], c=[colors[view["host"]]], zorder=3)
    trail, = ax.plot([], [], color=colors[view["moon"]], lw=1.2, alpha=0.8)
    dot = ax.scatter([xy[0, 0]], [xy[1, 0]], s=max(sizes[view["moon"]], 20), c=[colors[view["moon"]]], zorder=4)

    def update(i):
        k = min(i * stride, xy.shape[1] - 1)
        start = max(0, k - view["per_orbit"])
        trail.set_data(xy[0, start:k + 1], xy[1, start:k + 1])
        dot.set_offsets([xy[:, k]])
        return trail, dot

    return update


def _style_axis(ax):
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=FOREGROUND, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("0.25")
    ax.xaxis.label.set_color(FOREGROUND)
    ax.yaxis.label.set_color(FOREGROUND)


def _energy_panel(fig, rect, t, hamiltonian):
    """Relative energy error over time; returns a function that moves the cursor to frame i."""
    ax = fig.add_axes(rect)
    _style_axis(ax)
    err = np.abs(hamiltonian - hamiltonian[0]) / max(abs(hamiltonian[0]), 1e-300) + 1e-17
    ax.semilogy(t, err, color="0.35", lw=0.8)
    done, = ax.semilogy([], [], color="#4cc9f0", lw=1.2)
    dot, = ax.semilogy([], [], "o", color="#4cc9f0", ms=4)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel(r"$|\Delta E / E_0|$", fontsize=9)
    ax.set_xlabel("t", fontsize=9)

    def update(i):
        done.set_data(t[:i + 1], err[:i + 1])
        dot.set_data([t[i]], [err[i]])
        return done, dot

    return update


def _titles(fig, title, subtitle):
    fig.text(0.5, 0.965, title, ha="center", va="top", color="white", fontsize=15, weight="bold")
    if subtitle:
        fig.text(0.5, 0.925, subtitle, ha="center", va="top", color=FOREGROUND, fontsize=9)


def _save(ani, fig, save_path, fps, show, n_frames):
    if save_path is not None:
        # rendering can take minutes for many bodies, so show how far it is
        bar = tqdm(total=n_frames, desc="  rendering frames", unit="frame") if SHOW_PROGRESS_BAR else None
        ani.save(save_path, writer="ffmpeg", fps=fps, dpi=120, savefig_kwargs={"facecolor": BACKGROUND},
                 progress_callback=(lambda i, n: bar.update(1)) if bar else None)
        if bar:
            bar.close()
    if show:
        plt.show()  # plays the animation in a window
    plt.close(fig)


def _fading_colors(rgba, n_segments, max_alpha):
    """Colours for n_segments trail pieces, transparent at the tail and max_alpha at the body."""
    colors = np.tile(rgba, (n_segments, 1))
    colors[:, 3] = max_alpha * np.linspace(0.0, 1.0, n_segments) ** 1.5
    return colors


def animate_few_bodies(n_vars, n_mass, dt, save_path, title="N-Body Simulation", subtitle="",
                       body_names=None, hamiltonian=None, trail_frames=200, fps=20, show=False,
                       satellite=None, satellite_stride=1):
    """
    n_vars are the frames to show (N, 2, 3, F), dt the time between frames.
    hamiltonian (F,) adds the energy error panel. show opens a window after saving.
    satellite (from satellite_view, may use finer data with satellite_stride samples per frame)
    adds a zoomed panel of a moon around its planet, which is too close to see at full scale.
    """
    q = com_positions(n_vars, n_mass)
    n_bodies, _, n_frames = q.shape
    basis, labels, planar = plane_of_motion(q)
    r = np.linalg.norm(q, axis=1)
    extent = 1.15 * np.percentile(r, 99.5) if np.any(r > 0) else 1.0
    colors = body_colors(n_mass)
    sizes = body_sizes(n_mass)
    t = np.arange(n_frames) * dt

    fig = plt.figure(figsize=(8, 9.2 if hamiltonian is not None else 8), facecolor=BACKGROUND)
    main_rect = [0.1, 0.27, 0.8, 0.62] if hamiltonian is not None else [0.08, 0.06, 0.84, 0.83]
    if planar:
        ax = fig.add_axes(main_rect)
        _style_axis(ax)
        xy = np.einsum("kj,ijt->ikt", basis, q)  # (N, 2, F)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        # wide faint line under a thin bright one gives a glowing trail
        halos = [ax.add_collection(LineCollection([], linewidths=6, capstyle="round")) for _ in range(n_bodies)]
        trails = [ax.add_collection(LineCollection([], linewidths=1.6, capstyle="round")) for _ in range(n_bodies)]
        glow = ax.scatter(xy[:, 0, 0], xy[:, 1, 0], s=sizes * 5, c=colors, alpha=0.15, linewidths=0)
        core = ax.scatter(xy[:, 0, 0], xy[:, 1, 0], s=sizes, c=colors, linewidths=0, zorder=3)
        coords = xy
    else:
        ax = fig.add_axes(main_rect, projection="3d")
        ax.set_facecolor(BACKGROUND)
        ax.set_axis_off()
        for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            set_lim(-extent, extent)
        ax.set_box_aspect((1, 1, 1))
        halos = [ax.add_collection(Line3DCollection([], linewidths=6)) for _ in range(n_bodies)]
        trails = [ax.add_collection(Line3DCollection([], linewidths=1.6)) for _ in range(n_bodies)]
        glow = ax.scatter(*q[:, :, 0].T, s=sizes * 5, c=colors, alpha=0.15, linewidths=0, depthshade=False)
        core = ax.scatter(*q[:, :, 0].T, s=sizes, c=colors, linewidths=0, depthshade=False)
        coords = q

    if body_names is not None or n_bodies <= 8:
        names = [n.title() for n in body_names] if body_names is not None else [f"Body {i + 1}" for i in range(n_bodies)]
        for name, color in zip(names, colors):
            ax.plot([], [], "o", color=color, label=name, ms=6)
        legend = ax.legend(loc="upper right", fontsize=8, frameon=True, labelcolor=FOREGROUND)
        legend.get_frame().set_facecolor(BACKGROUND)
        legend.get_frame().set_edgecolor("0.3")

    _titles(fig, title, subtitle)
    clock = fig.text(0.1, 0.9, "", color=FOREGROUND, family="monospace", fontsize=10)
    energy = _energy_panel(fig, [0.1, 0.06, 0.8, 0.14], t, hamiltonian) if hamiltonian is not None else None
    inset = None
    if satellite is not None:
        if planar:
            box = ax.inset_axes(emptiest_corner(ax, coords.transpose(1, 0, 2).reshape(2, -1)))
        else:
            x0, y0, w, _ = main_rect
            box = fig.add_axes([x0, y0, 0.26 * w, 0.26 * w * 8 / fig.get_figheight()])
        inset = _satellite_panel(box, satellite, colors, sizes, satellite_stride, extent)
    rgba = [np.array(plt.matplotlib.colors.to_rgba(c)) for c in colors]
    view_azim = ax.azim if not planar else None

    def update(i):
        start = max(0, i - trail_frames)
        for n in range(n_bodies):
            pts = coords[n, :, start:i + 1].T
            segments = np.stack([pts[:-1], pts[1:]], axis=1)
            trails[n].set_segments(segments)
            trails[n].set_color(_fading_colors(rgba[n], len(segments), 0.95))
            halos[n].set_segments(segments)
            halos[n].set_color(_fading_colors(rgba[n], len(segments), 0.18))
        if planar:
            core.set_offsets(coords[:, :, i])
            glow.set_offsets(coords[:, :, i])
        else:
            core._offsets3d = tuple(coords[:, :, i].T)
            glow._offsets3d = tuple(coords[:, :, i].T)
            ax.view_init(elev=25, azim=view_azim + 40 * i / max(n_frames - 1, 1))
        clock.set_text(f"t = {t[i]:.2f}")
        if energy is not None:
            energy(i)
        if inset is not None:
            inset(i)
        return trails, halos, core, glow, clock

    ani = mpl_animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps)
    _save(ani, fig, save_path, fps, show, n_frames)


def disk_view_extent(n_vars, n_mass):
    """Plot half-width from the initial distances to the median position (99th percentile)."""
    q0 = n_vars[:, 0, :, 0]
    return 1.2 * np.percentile(np.linalg.norm(q0 - np.median(q0, axis=0), axis=1), 99)


def disk_colors(n_vars, n_mass):
    """Colour each body by its initial angle around the heaviest body."""
    centre = n_vars[np.argmax(n_mass), 0, :, 0]
    angle = np.arctan2(n_vars[:, 0, 1, 0] - centre[1], n_vars[:, 0, 0, 0] - centre[0])
    colors = plt.colormaps["hsv"]((angle + np.pi) / (2 * np.pi))
    m = n_mass.ravel()
    colors[m > 10 * np.median(m)] = (1.0, 1.0, 1.0, 1.0)  # heavy bodies in white
    return colors


def animate_many_bodies(n_vars, n_mass, dt, save_path, title="N-Body Simulation", subtitle="",
                        hamiltonian=None, fps=20, trail_frames=None, show=False):
    """
    Face-on and edge-on view for systems with many bodies, with short fading streaks.
    By default the streak length keeps about 30000 line segments per frame (12 frames at 2500 stars).
    """
    m = n_mass.ravel()
    if trail_frames is None:
        trail_frames = int(np.clip(30000 // len(m), 3, 12))
    q = com_positions(n_vars, n_mass)
    extent = disk_view_extent(n_vars, n_mass)
    colors = disk_colors(n_vars, n_mass)
    sizes = np.where(m > 10 * np.median(m), 70.0, 7.0)
    t = np.arange(q.shape[2]) * dt

    fig = plt.figure(figsize=(7, 10.2 if hamiltonian is not None else 9), facecolor=BACKGROUND)
    top_rect, side_rect = ([0.12, 0.38, 0.8, 0.52], [0.12, 0.24, 0.8, 0.12]) if hamiltonian is not None \
        else ([0.1, 0.25, 0.84, 0.64], [0.1, 0.06, 0.84, 0.16])
    ax_top = fig.add_axes(top_rect)
    ax_side = fig.add_axes(side_rect)
    for ax, ylabel in [(ax_top, "y"), (ax_side, "z")]:
        _style_axis(ax)
        ax.set_xlim(-extent, extent)
        ax.set_ylabel(ylabel)
        ax.set_aspect("equal")
    ax_top.set_ylim(-extent, extent)
    ax_top.tick_params(labelbottom=False)
    ax_side.set_ylim(-extent / 5, extent / 5)
    ax_side.set_xlabel("x")

    streaks = ax_top.add_collection(LineCollection([], linewidths=1.2, capstyle="round"))
    glow = ax_top.scatter(q[:, 0, 0], q[:, 1, 0], s=sizes * 4, c=colors, alpha=0.12, linewidths=0)
    top = ax_top.scatter(q[:, 0, 0], q[:, 1, 0], s=sizes, c=colors, linewidths=0)
    side = ax_side.scatter(q[:, 0, 0], q[:, 2, 0], s=sizes, c=colors, linewidths=0)

    _titles(fig, title, subtitle)
    clock = fig.text(0.12, 0.905, "", color=FOREGROUND, family="monospace", fontsize=10)
    fig.text(0.92, 0.905, "colour = initial angle", color=FOREGROUND, fontsize=8, ha="right")
    energy = _energy_panel(fig, [0.12, 0.05, 0.8, 0.11], t, hamiltonian) if hamiltonian is not None else None

    def update(i):
        start = max(0, i - trail_frames)
        if i > start:
            pts = q[:, :2, start:i + 1].transpose(0, 2, 1)  # (N, L, 2)
            segments = np.stack([pts[:, :-1], pts[:, 1:]], axis=2).reshape(-1, 2, 2)
            n_seg = i - start
            alpha = 0.7 * np.linspace(0.0, 1.0, n_seg) ** 1.5
            seg_colors = np.repeat(colors, n_seg, axis=0)
            seg_colors[:, 3] = np.tile(alpha, len(colors))
            streaks.set_segments(segments)
            streaks.set_color(seg_colors)
        top.set_offsets(q[:, :2, i])
        glow.set_offsets(q[:, :2, i])
        side.set_offsets(q[:, ::2, i])
        clock.set_text(f"t = {t[i]:.2f}")
        if energy is not None:
            energy(i)
        return streaks, top, glow, side, clock

    ani = mpl_animation.FuncAnimation(fig, update, frames=q.shape[2], interval=1000 / fps)
    _save(ani, fig, save_path, fps, show, q.shape[2])
