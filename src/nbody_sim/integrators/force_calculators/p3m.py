import numpy as np
try:
    from scipy.special import erf, erfc  # fastest if scipy exists
except Exception:
    from math import erf, erfc
    erf = np.vectorize(erf)
    erfc = np.vectorize(erfc)
import matplotlib.pyplot as plt
from itertools import product
from nbody_sim.config import SHOW_P3M_3D_GRID, DEBUG_P3M, ALPHA, CUTOFF, GRID_SIZE, DEFAULT_INTEGRATOR_ARGS, G

def compute_accelerations_p3m(
    positions: np.ndarray,
    masses: np.ndarray,
    G:float=G,
    grid_size:int=GRID_SIZE, # accuracy increases with grid_size
    tolerance:float=DEFAULT_INTEGRATOR_ARGS['tolerance'],
    domain_padding:float=0.1,
    r_cut:float=CUTOFF, 
    alpha:float=ALPHA,        
):
    """
    PM-only (mesh) acceleration using open-boundary convolution via zero-padding.

    positions: (N,3)
    masses: (N,)
    """
    pos = np.asarray(positions, dtype=float)
    m = np.asarray(masses, dtype=float)
    N = pos.shape[0]
    if N == 0:
        return np.zeros((0, 3), dtype=float)
    
    if DEBUG_P3M: print('Pos:', pos.shape)

    # --- 1) Build domain ---
    h = np.array(([0.0,0.0,0.0]))
    pos0 = np.zeros_like(pos)
    for idx in range(3):
        pmin = np.min(pos[:, idx])
        pmax = np.max(pos[:, idx])
        extent = pmax - pmin
        pad = domain_padding * (extent + 1e-12)
        pmin = pmin - pad
        pmax = pmax + pad
        extent = pmax - pmin

        # Grid spacing (use cubic cells based on max extent)
        L = float(np.max(extent))
        h[idx] = L / grid_size

        # Shift positions into [0, L] domain
        pos0[:, idx] = pos[:, idx] - pmin  # (N,3)

    if r_cut is None:
     r_cut = 3.0 * np.max(h)

    if alpha is None:
        alpha = 1.0 / (1000.0 * np.max(h))
 

    # --- 2) CIC mass assignment ---
    rho = cic_deposit(pos0, m, grid_size, h)  # (Ng,Ng,Ng)

    if SHOW_P3M_3D_GRID: plot_volume(rho, 'rho')

    # --- 3) Open-boundary potential via FFT convolution (zero padding) ---
    phi = poisson_open_boundary_fft(rho, G=G, h=h, tolerance=tolerance, alpha=alpha)  # (Ng,Ng,Ng)

    if SHOW_P3M_3D_GRID: plot_volume(phi, 'phi')

    # --- 4) Acceleration on grid (central differences) ---
    ax, ay, az = gradient_central(phi, h=h)
    if SHOW_P3M_3D_GRID: plot_volume(ax, 'ax')
    if SHOW_P3M_3D_GRID: plot_volume(ay, 'ay')
    if SHOW_P3M_3D_GRID: plot_volume(az, 'az')
    a_grid = np.stack([ax, ay, az], axis=-1)  # (Ng,Ng,Ng,3)

    # --- 5) Interpolate acceleration back to particles ---
    acc = cic_interpolate(a_grid, pos0, grid_size, h)  # (N,3)
    a_pp_near = short_range_pp_acceleration(pos0,m,G=G,tolerance=tolerance,r_cut=r_cut,alpha=alpha)
    
    if DEBUG_P3M:
        print('Accel PM:')
        print(acc)
        print('Accel PP:')
        print(a_pp_near)

    acc = acc + a_pp_near
    return acc


def cic_deposit(pos0, masses, Ng, h):
    """Cloud-in-Cell deposit masses to a Ng^3 grid. pos0 in [0, L] coordinates."""
    rho = np.zeros((Ng, Ng, Ng), dtype=float)

    # fractional index in grid units
    gx = pos0[:, 0] / h[0]
    gy = pos0[:, 1] / h[1]
    gz = pos0[:, 2] / h[2]

    i0 = np.floor(gx).astype(int)
    j0 = np.floor(gy).astype(int)
    k0 = np.floor(gz).astype(int)

    # Clamp to valid range [0, Ng-2] so i0+1 exists
    i0 = np.clip(i0, 0, Ng - 2)
    j0 = np.clip(j0, 0, Ng - 2)
    k0 = np.clip(k0, 0, Ng - 2)

    tx = gx - i0
    ty = gy - j0
    tz = gz - k0

    # Weights for the 8 corners
    w000 = (1 - tx) * (1 - ty) * (1 - tz)
    w100 = tx * (1 - ty) * (1 - tz)
    w010 = (1 - tx) * ty * (1 - tz)
    w001 = (1 - tx) * (1 - ty) * tz
    w110 = tx * ty * (1 - tz)
    w101 = tx * (1 - ty) * tz
    w011 = (1 - tx) * ty * tz
    w111 = tx * ty * tz

    for idx in range(pos0.shape[0]):
        i, j, k = i0[idx], j0[idx], k0[idx]
        mm = masses[idx]
        rho[i,   j,   k  ] += mm * w000[idx]
        rho[i+1, j,   k  ] += mm * w100[idx]
        rho[i,   j+1, k  ] += mm * w010[idx]
        rho[i,   j,   k+1] += mm * w001[idx]
        rho[i+1, j+1, k  ] += mm * w110[idx]
        rho[i+1, j,   k+1] += mm * w101[idx]
        rho[i,   j+1, k+1] += mm * w011[idx]
        rho[i+1, j+1, k+1] += mm * w111[idx]

    if DEBUG_P3M:
        print('Sum Rho:')
        print(np.sum(rho))

    return rho


def poisson_open_boundary_fft(rho, G, h, tolerance, alpha):
    """
    Open-boundary potential by convolution with softened Green's function using zero-padding (doubling).
    """
    Ng = rho.shape[0]
    Ng2 = 2 * Ng

    # pad rho to 2N
    rho_pad = np.zeros((Ng2, Ng2, Ng2), dtype=float)
    rho_pad[:Ng, :Ng, :Ng] = rho

    # build kernel on 2N grid, centered at (0,0,0) for FFT convolution
    # distances in physical units with minimum-image NOT used (open boundary handled by padding)
    x = np.arange(Ng2)
    y = np.arange(Ng2)
    z = np.arange(Ng2)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # shift coordinates so that [0] is zero-distance and increasing is positive distance;
    # for convolution via FFT, we want kernel with origin at (0,0,0)
    dx = np.where(X <= Ng, X, X - Ng2) * h[0]
    dy = np.where(Y <= Ng, Y, Y - Ng2) * h[1]
    dz = np.where(Z <= Ng, Z, Z - Ng2) * h[2]
    r2 = dx*dx + dy*dy + dz*dz 

    if DEBUG_P3M:
        print(r2.shape)
        print(np.min(r2))
        print(np.max(r2))

    r2[r2 < tolerance] = tolerance

    if DEBUG_P3M:
        print(r2.shape)
        print(np.min(r2))
        print(np.max(r2)) 

    if SHOW_P3M_3D_GRID: plot_volume(r2, 'r2')

    r = np.sqrt(r2)
    K = -G * erf(alpha * r) / r
    K[0, 0, 0] = 0.0

    if SHOW_P3M_3D_GRID: plot_volume(K, 'K')

    rho_k = np.fft.fftn(rho_pad)
    K_k = np.fft.fftn(K)
    phi_pad = np.fft.ifftn(rho_k * K_k).real

    # extract physical domain
    phi = phi_pad[:Ng, :Ng, :Ng]
    return phi


def plot_volume(volume, title:str = ''):

    N = volume.shape[0]
    volume = np.abs(volume) 
    min_volume = np.min(volume)
    max_volume = np.max(volume)
    volume = (volume - min_volume) / (max_volume - min_volume)

    # norm = colors.Normalize(
    #         vmin=np.min(volume),
    #         vmax=np.max(volume),
    #         clip=False,
    #     )
    # color_map = plt.colormaps["plasma"]
    # n_colors = color_map(norm(volume))

    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection="3d")
    space = np.array([*product(range(N), range(N), range(N))]) # all possible triplets of numbers from 0 to N-1
    scat = ax.scatter(space[:,0], space[:,1], space[:,2], s=volume * 50) # , c=space/N
    fig.colorbar(scat, ax=ax)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.suptitle(f'Grid Density of {title}', fontsize=14, fontweight='bold')
    
    plt.show()


def gradient_central(phi, h):
    """Central differences, with one-sided at boundaries."""
    ax = np.zeros_like(phi)
    ay = np.zeros_like(phi)
    az = np.zeros_like(phi)

    # x
    ax[1:-1, :, :] = -(phi[2:, :, :] - phi[:-2, :, :]) / (2 * h[0])
    ax[0, :, :] = -(phi[1, :, :] - phi[0, :, :]) / h[0]
    ax[-1, :, :] = -(phi[-1, :, :] - phi[-2, :, :]) / h[0]

    # y
    ay[:, 1:-1, :] = -(phi[:, 2:, :] - phi[:, :-2, :]) / (2 * h[1])
    ay[:, 0, :] = -(phi[:, 1, :] - phi[:, 0, :]) / h[1]
    ay[:, -1, :] = -(phi[:, -1, :] - phi[:, -2, :]) / h[1]

    # z
    az[:, :, 1:-1] = -(phi[:, :, 2:] - phi[:, :, :-2]) / (2 * h[2])
    az[:, :, 0] = -(phi[:, :, 1] - phi[:, :, 0]) / h[2]
    az[:, :, -1] = -(phi[:, :, -1] - phi[:, :, -2]) / h[2]

    return ax, ay, az


def cic_interpolate(a_grid, pos0, Ng, h):
    """CIC interpolate grid acceleration (Ng,Ng,Ng,3) to particles."""
    acc = np.zeros((pos0.shape[0], 3), dtype=float)

    gx = pos0[:, 0] / h[0]
    gy = pos0[:, 1] / h[1]
    gz = pos0[:, 2] / h[2]

    i0 = np.floor(gx).astype(int)
    j0 = np.floor(gy).astype(int)
    k0 = np.floor(gz).astype(int)

    i0 = np.clip(i0, 0, Ng - 2)
    j0 = np.clip(j0, 0, Ng - 2)
    k0 = np.clip(k0, 0, Ng - 2)

    tx = gx - i0
    ty = gy - j0
    tz = gz - k0


    w000 = (1 - tx) * (1 - ty) * (1 - tz)
    w100 = tx * (1 - ty) * (1 - tz)
    w010 = (1 - tx) * ty * (1 - tz)
    w001 = (1 - tx) * (1 - ty) * tz
    w110 = tx * ty * (1 - tz)
    w101 = tx * (1 - ty) * tz
    w011 = (1 - tx) * ty * tz
    w111 = tx * ty * tz

    for idx in range(pos0.shape[0]):
        i, j, k = i0[idx], j0[idx], k0[idx]
        acc[idx] = (
            a_grid[i,   j,   k  ] * w000[idx] +
            a_grid[i+1, j,   k  ] * w100[idx] +
            a_grid[i,   j+1, k  ] * w010[idx] +
            a_grid[i,   j,   k+1] * w001[idx] +
            a_grid[i+1, j+1, k  ] * w110[idx] +
            a_grid[i+1, j,   k+1] * w101[idx] +
            a_grid[i,   j+1, k+1] * w011[idx] +
            a_grid[i+1, j+1, k+1] * w111[idx]
        )

    if DEBUG_P3M:
        print('Acceleration: ')
        print(acc)

    return acc

def build_cell_list(pos0, cell_size):
    """
    Build a linked-cell list for positions in pos0 (N,3).
    Returns:
        cell_index: (N,3) integer cell coords
        cells: dict mapping (cx,cy,cz) -> list of particle indices
    """
    c = np.floor(pos0 / cell_size).astype(int)
    cells = {}
    for idx in range(pos0.shape[0]):
        key = (int(c[idx, 0]), int(c[idx, 1]), int(c[idx, 2]))
        cells.setdefault(key, []).append(idx)
    return c, cells

def short_range_pp_acceleration(pos0, masses, G, tolerance, r_cut, alpha):
    """
    Compute near-field PP acceleration using cell lists (short-range part with erfc splitting).
    """
    N = pos0.shape[0]
    acc = np.zeros((N, 3), dtype=float)

    cell_size = r_cut
    c_idx, cells = build_cell_list(pos0, cell_size)

    neigh_offsets = [(dx, dy, dz)
                     for dx in (-1, 0, 1)
                     for dy in (-1, 0, 1)
                     for dz in (-1, 0, 1)]

    for i in range(N):
        cx, cy, cz = c_idx[i]
        ri = pos0[i]

        for dx, dy, dz in neigh_offsets:
            key = (cx + dx, cy + dy, cz + dz)
            js = cells.get(key)

            if not js:
                continue

            for j in js:
                if j == i:
                    continue

                diff = pos0[j] - ri
                dist = np.linalg.norm(diff)
                dist = np.where(dist < tolerance, tolerance, dist)

                if dist > r_cut:
                    continue

                inv_r3 = 1.0 / np.power(dist, 3)
                w = erfc(alpha * dist)

                acc[i] += G * masses[j] * diff * (inv_r3 * w)

    return acc


def calculate_forces(positions, masses, G=G, tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], grid_size=GRID_SIZE, softening=0.0, **kwargs):
    """
    Calculate gravitational forces using P3M method.
    """
    if softening:
        raise NotImplementedError("p3m does not support softening yet")
    if masses.ndim == 2:
        masses = masses.flatten()

    return compute_accelerations_p3m(positions, masses, G=G, grid_size=grid_size, tolerance=tolerance, **kwargs)