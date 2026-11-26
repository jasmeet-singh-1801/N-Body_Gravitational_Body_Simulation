"""
P3M (particle-particle particle-mesh) without periodic boundaries.

The Newtonian potential -G m / r is split with the error function:
    long range   -G m erf(alpha r) / r    smooth, computed on a grid with FFTs
    short range  -G m erfc(alpha r) / r   decays fast, summed directly over pairs with r < r_cut
Long range: masses are assigned to the grid (cloud in cell), convolved with the long-range Green's
function on a grid of twice the size (zero padding gives open boundaries, the cloud-in-cell smoothing
is divided out), differentiated with central differences and interpolated back to the bodies. Short range: cell lists with cells of side r_cut.
r_cut is a few grid cells and alpha r_cut is chosen so that erfc(alpha r_cut) is negligible.
"""
import math
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy.special import erf

from nbody_sim.config import (
    DEFAULT_INTEGRATOR_ARGS,
    GRID_SIZE,
    P3M_ALPHA_RCUT,
    P3M_CUTOFF_CELLS,
    P3M_GRID_SIZES,
    SHOW_P3M_3D_GRID,
    G,
)


def auto_grid_size(n):
    """
    Grid that grows with N. A sphere of P3M_CUTOFF_CELLS cells holds about 905 N / ng^3 bodies
    (uniform case), so ng = 1.65 N^(1/3) keeps it near 200 and the pair part near O(N).
    """
    target = 1.65 * n ** (1 / 3)
    return next((s for s in P3M_GRID_SIZES if s >= target), P3M_GRID_SIZES[-1])


def compute_accelerations_p3m(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float = G,
    grid_size: int | None = GRID_SIZE,  # accuracy increases with grid_size; None: auto_grid_size(N)
    tolerance: float = DEFAULT_INTEGRATOR_ARGS['tolerance'],
    domain_padding: float = 0.1,
    r_cut: float | None = None,
    alpha: float | None = None,
):
    """
    positions: (N, 3), masses: (N,). r_cut and alpha default to P3M_CUTOFF_CELLS grid cells
    and alpha = P3M_ALPHA_RCUT / r_cut.
    """
    pos = np.asarray(positions, dtype=float)
    m = np.asarray(masses, dtype=float)
    if pos.shape[0] == 0:
        return np.zeros((0, 3), dtype=float)
    if grid_size is None:
        grid_size = auto_grid_size(pos.shape[0])

    # --- 1) cubic domain around all bodies, with padding ---
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    size = (hi - lo).max() * (1 + 2 * domain_padding) + 1e-12
    h = size / grid_size
    pos0 = np.ascontiguousarray(pos - (0.5 * (lo + hi) - 0.5 * size))  # in [0, size]

    if r_cut is None:
        r_cut = P3M_CUTOFF_CELLS * h
    if alpha is None:
        alpha = P3M_ALPHA_RCUT / r_cut

    # --- 2) cloud-in-cell mass assignment ---
    rho = cic_deposit(pos0, m, grid_size, h)
    if SHOW_P3M_3D_GRID:
        plot_volume(rho, 'rho')

    # --- 3) long-range potential, open boundaries by zero padding ---
    phi = poisson_open_boundary_fft(rho, G=G, h=h, alpha=alpha)
    if SHOW_P3M_3D_GRID:
        plot_volume(phi, 'phi')

    # --- 4) acceleration on the grid, 5) interpolated back to the bodies ---
    a_grid = np.ascontiguousarray(np.stack(gradient_central(phi, h=h), axis=-1))
    acc = cic_interpolate(a_grid, pos0, grid_size, h)

    # --- 6) short-range pairs ---
    return acc + short_range_pp_acceleration(pos0, m, G, tolerance, r_cut, alpha)


@njit(cache=True)
def _cic_cell(x, h, ng):
    g = x / h
    i = min(max(math.floor(g), 0), ng - 2)  # i + 1 must exist
    return i, g - i


@njit(cache=True)
def cic_deposit(pos0, masses, ng, h):
    """Cloud-in-cell: each mass is shared between the 8 grid points around it."""
    rho = np.zeros((ng, ng, ng))
    for p in range(pos0.shape[0]):
        i, tx = _cic_cell(pos0[p, 0], h, ng)
        j, ty = _cic_cell(pos0[p, 1], h, ng)
        k, tz = _cic_cell(pos0[p, 2], h, ng)
        for di, wx in ((0, 1 - tx), (1, tx)):
            for dj, wy in ((0, 1 - ty), (1, ty)):
                for dk, wz in ((0, 1 - tz), (1, tz)):
                    rho[i + di, j + dj, k + dk] += masses[p] * wx * wy * wz
    return rho


@njit(cache=True)
def cic_interpolate(a_grid, pos0, ng, h):
    """Grid acceleration (ng, ng, ng, 3) at the bodies, with the same weights as the deposit."""
    acc = np.zeros((pos0.shape[0], 3))
    for p in range(pos0.shape[0]):
        i, tx = _cic_cell(pos0[p, 0], h, ng)
        j, ty = _cic_cell(pos0[p, 1], h, ng)
        k, tz = _cic_cell(pos0[p, 2], h, ng)
        for di, wx in ((0, 1 - tx), (1, tx)):
            for dj, wy in ((0, 1 - ty), (1, ty)):
                for dk, wz in ((0, 1 - tz), (1, tz)):
                    w = wx * wy * wz
                    for c in range(3):
                        acc[p, c] += a_grid[i + di, j + dj, k + dk, c] * w
    return acc


def poisson_open_boundary_fft(rho, G, h, alpha):
    """
    Long-range potential phi = sum_j m_j K(r_ij) with K(r) = -G erf(alpha r) / r, by FFT convolution
    on a grid of twice the size, so that the periodic images of the FFT do not overlap (open boundary).
    """
    ng = rho.shape[0]
    rho_pad = np.zeros((2 * ng,) * 3)
    rho_pad[:ng, :ng, :ng] = rho

    d = np.arange(2 * ng)
    d = np.where(d <= ng, d, d - 2 * ng) * h  # distance to the origin, wrapped
    r = np.sqrt(d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = -G * erf(alpha * r) / r
    K[0, 0, 0] = -G * 2 * alpha / np.sqrt(np.pi)  # limit of erf(alpha r) / r for r -> 0

    # cloud in cell smooths twice (deposit and interpolation); dividing by its window W(k)^2 undoes that
    f = np.fft.fftfreq(2 * ng)
    f_last = np.fft.rfftfreq(2 * ng)
    W = (np.sinc(f)[:, None, None] * np.sinc(f)[None, :, None] * np.sinc(f_last)[None, None, :]) ** 2

    axes = (0, 1, 2)
    phi_pad = np.fft.irfftn(np.fft.rfftn(rho_pad, axes=axes) * np.fft.rfftn(K, axes=axes) / W**2,
                            s=rho_pad.shape, axes=axes)
    return phi_pad[:ng, :ng, :ng]


def gradient_central(phi, h):
    """-grad phi with central differences, one-sided at the boundaries."""
    return tuple(-np.gradient(phi, h, axis=k) for k in range(3))


@njit(parallel=True, cache=True)
def _short_range(pos0, masses, G, tolerance, r_cut, alpha, order, cell_start, cell_count, nc):
    """Short-range acceleration -grad(-G m erfc(alpha r) / r) from the 27 neighbouring cells."""
    n = pos0.shape[0]
    acc = np.zeros((n, 3))
    two_alpha_sqrt_pi = 2 * alpha / math.sqrt(math.pi)
    r_cut2 = r_cut * r_cut
    for i in prange(n):
        cx = min(int(pos0[i, 0] / r_cut), nc - 1)
        cy = min(int(pos0[i, 1] / r_cut), nc - 1)
        cz = min(int(pos0[i, 2] / r_cut), nc - 1)
        ax = 0.0
        ay = 0.0
        az = 0.0
        for ox in range(max(cx - 1, 0), min(cx + 2, nc)):
            for oy in range(max(cy - 1, 0), min(cy + 2, nc)):
                for oz in range(max(cz - 1, 0), min(cz + 2, nc)):
                    cell = (ox * nc + oy) * nc + oz
                    for s in range(cell_start[cell], cell_start[cell] + cell_count[cell]):
                        j = order[s]
                        if j == i:
                            continue
                        dx = pos0[j, 0] - pos0[i, 0]
                        dy = pos0[j, 1] - pos0[i, 1]
                        dz = pos0[j, 2] - pos0[i, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 > r_cut2:
                            continue
                        r = max(math.sqrt(r2), tolerance)
                        # |force| / m_i = G m_j (erfc(a r) / r^2 + 2a / sqrt(pi) exp(-a^2 r^2) / r)
                        f = G * masses[j] * (math.erfc(alpha * r) / (r * r)
                                             + two_alpha_sqrt_pi * math.exp(-alpha * alpha * r * r) / r) / r
                        ax += f * dx
                        ay += f * dy
                        az += f * dz
        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
    return acc


def short_range_pp_acceleration(pos0, masses, G, tolerance, r_cut, alpha):
    """Pairs closer than r_cut, found with cell lists of side r_cut (bodies sorted by cell)."""
    nc = max(1, int(pos0.max() / r_cut) + 1)
    cell_xyz = np.minimum((pos0 / r_cut).astype(np.int64), nc - 1)
    cell = (cell_xyz[:, 0] * nc + cell_xyz[:, 1]) * nc + cell_xyz[:, 2]
    order = np.argsort(cell, kind="stable")
    cell_count = np.bincount(cell, minlength=nc**3)
    cell_start = np.concatenate([[0], np.cumsum(cell_count)[:-1]])
    return _short_range(pos0, masses, float(G), float(tolerance), float(r_cut), float(alpha),
                        order, cell_start, cell_count, nc)


def plot_volume(volume, title: str = ''):
    N = volume.shape[0]
    volume = np.abs(volume)
    volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume))
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    space = np.array([*product(range(N), range(N), range(N))])  # all grid points
    scat = ax.scatter(space[:, 0], space[:, 1], space[:, 2], s=volume * 50)
    fig.colorbar(scat, ax=ax)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.suptitle(f'Grid Density of {title}', fontsize=14, fontweight='bold')
    plt.show()


def calculate_forces(positions, masses, G=G, tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], grid_size=GRID_SIZE,
                     softening=0.0, **kwargs):
    """
    Calculate gravitational accelerations with P3M; kwargs: domain_padding, r_cut, alpha.
    """
    if softening:
        raise NotImplementedError("p3m does not support softening yet")
    if masses.ndim == 2:
        masses = masses.flatten()

    return compute_accelerations_p3m(positions, masses, G=G, grid_size=grid_size, tolerance=tolerance, **kwargs)
