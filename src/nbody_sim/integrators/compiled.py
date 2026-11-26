"""
Velocity Verlet with the direct sum, the whole time loop compiled with Numba.

For few bodies the Python loop of Integrator.run costs about 15 us per step against 2 us for the
force itself, so compiling only the force does not help there. This runs the same arithmetic in the
same order as VelocityVerlet.step with the numba force calculator, so the results are identical.
Used for fewer than PARALLEL_MIN_BODIES bodies; above that the force dominates and the parallel
force calculator is used through the normal Python loop.
"""
import numpy as np
from numba import njit
from tqdm import tqdm

from .force_calculators.numba_jit import _accel_on


@njit(cache=True)
def _forces(pos, masses, G, tolerance, eps2, frozen, out):
    for i in range(pos.shape[0]):
        if frozen[i]:
            out[i, 0] = 0.0
            out[i, 1] = 0.0
            out[i, 2] = 0.0
        else:
            out[i, 0], out[i, 1], out[i, 2] = _accel_on(i, pos, masses, G, tolerance, eps2)


@njit(cache=True)
def _advance(n_vars, masses, first, last, save_every, dt, G, tolerance, softening, frozen, pos, mom, acc):
    """Fill the stored columns first+1 ... last; pos, mom and acc carry the state between calls."""
    n = pos.shape[0]
    eps2 = softening**2
    acc_next = np.empty_like(acc)
    for col in range(first + 1, last + 1):
        for _ in range(save_every):
            pos_next = np.empty_like(pos)
            vel_half = np.empty_like(pos)
            for i in range(n):
                for c in range(3):
                    vel_half[i, c] = mom[i, c] / masses[i] + 0.5 * acc[i, c] * dt
                    pos_next[i, c] = pos[i, c] + vel_half[i, c] * dt
            _forces(pos_next, masses, G, tolerance, eps2, frozen, acc_next)
            for i in range(n):
                if frozen[i]:
                    continue  # keeps its state
                for c in range(3):
                    pos[i, c] = pos_next[i, c]
                    mom[i, c] = (vel_half[i, c] + 0.5 * acc_next[i, c] * dt) * masses[i]
                    acc[i, c] = acc_next[i, c]
        n_vars[:, 0, :, col] = pos
        n_vars[:, 1, :, col] = mom


def verlet_direct(n_vars, masses, time_steps, dt, G, tolerance, softening=0.0, frozen_bodies=None,
                  save_every=1, show_progress=False):
    """Same interface and result as VelocityVerlet().run with the numba direct sum."""
    m = np.ascontiguousarray(np.asarray(masses, dtype=np.float64).ravel())
    frozen = np.zeros(len(m), dtype=np.bool_)
    if frozen_bodies:
        frozen[list(frozen_bodies)] = True
    pos = np.ascontiguousarray(n_vars[:, 0, :, 0], dtype=np.float64)
    mom = np.ascontiguousarray(n_vars[:, 1, :, 0], dtype=np.float64)
    acc = np.empty_like(pos)
    _forces(pos, m, float(G), float(tolerance), float(softening) ** 2, frozen, acc)

    # chunks of about 1 % of the run, so a progress bar can be shown
    chunk = max(1, (time_steps - 1) // 100)
    bar = tqdm(total=time_steps - 1, desc="Velocity Verlet (compiled)") if show_progress else None
    for first in range(0, time_steps - 1, chunk):
        last = min(first + chunk, time_steps - 1)
        _advance(n_vars, m, first, last, save_every, float(dt), float(G), float(tolerance),
                 float(softening), frozen, pos, mom, acc)
        if bar:
            bar.update(last - first)
    if bar:
        bar.close()
    return n_vars
