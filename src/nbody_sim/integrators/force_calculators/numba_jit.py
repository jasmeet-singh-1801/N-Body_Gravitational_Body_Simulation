import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(func):
        return func


@njit
def _calculate_forces(positions, masses, G, tolerance, softening):
    N = positions.shape[0]
    accel = np.zeros_like(positions)

    for i in range(N):
        for j in range(N):
            if i != j:
                diff = positions[j] - positions[i]

                dist = np.sqrt(diff[0]**2 + diff[1]**2 + diff[2]**2 + softening**2)
                if dist < tolerance:
                    dist = tolerance

                factor = G * masses[j] / (dist**3)
                accel[i, 0] += factor * diff[0]
                accel[i, 1] += factor * diff[1]
                accel[i, 2] += factor * diff[2]

    return accel


def calculate_forces(positions, masses, G=1.0, tolerance=1e-10, softening=0.0):
    """
    Calculate gravitational accelerations using Numba JIT compilation.
    """
    if not NUMBA_AVAILABLE:
        raise ImportError(
            "Numba is not installed. Install with: pip install numba"
        )

    if masses.ndim == 2:
        masses = masses.flatten()

    return _calculate_forces(positions, masses, G, tolerance, float(softening))
