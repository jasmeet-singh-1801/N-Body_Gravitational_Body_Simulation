"""
Direct summation compiled with Numba, parallel over the bodies.

Each body's acceleration is summed over all others in index order, so the result does not depend
on the number of threads, and it is bit-for-bit the same as the earlier serial version.
Plain scalars instead of small arrays per pair: no memory allocation inside the double loop.
"""
import numpy as np
from numba import njit, prange

NUMBA_AVAILABLE = True  # numba is a required dependency; kept for scripts that check it


PARALLEL_MIN_BODIES = 500  # below this, starting threads costs more than they save


@njit(cache=True)
def _accel_on(i, positions, masses, G, tolerance, eps2):
    """Acceleration of body i, summed over all other bodies in index order."""
    xi = positions[i, 0]
    yi = positions[i, 1]
    zi = positions[i, 2]
    ax = 0.0
    ay = 0.0
    az = 0.0
    for j in range(positions.shape[0]):
        if i != j:
            dx = positions[j, 0] - xi
            dy = positions[j, 1] - yi
            dz = positions[j, 2] - zi

            dist = np.sqrt(dx**2 + dy**2 + dz**2 + eps2)
            dist = max(dist, tolerance)

            factor = G * masses[j] / (dist**3)
            ax += factor * dx
            ay += factor * dy
            az += factor * dz
    return ax, ay, az


@njit(cache=True)
def _forces_serial(positions, masses, G, tolerance, softening):
    accel = np.zeros_like(positions)
    for i in range(positions.shape[0]):
        accel[i, 0], accel[i, 1], accel[i, 2] = _accel_on(i, positions, masses, G, tolerance, softening**2)
    return accel


@njit(parallel=True, cache=True)
def _forces_parallel(positions, masses, G, tolerance, softening):
    accel = np.zeros_like(positions)
    for i in prange(positions.shape[0]):
        accel[i, 0], accel[i, 1], accel[i, 2] = _accel_on(i, positions, masses, G, tolerance, softening**2)
    return accel


def calculate_forces(positions, masses, G=1.0, tolerance=1e-10, softening=0.0):
    """
    Calculate gravitational accelerations using Numba JIT compilation, on all threads.
    """
    if masses.ndim == 2:
        masses = masses.flatten()

    kernel = _forces_parallel if len(masses) >= PARALLEL_MIN_BODIES else _forces_serial
    return kernel(np.ascontiguousarray(positions, dtype=np.float64),
                  np.ascontiguousarray(masses, dtype=np.float64),
                  float(G), float(tolerance), float(softening))
