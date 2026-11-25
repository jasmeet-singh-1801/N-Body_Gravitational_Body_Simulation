import numpy as np


def calculate_forces(positions, masses, G=1.0, tolerance=1e-10):
    """
    Calculate gravitational accelerations using vectorized numpy operations for efficiency.
    """
    if masses.ndim == 1:
        masses = masses.reshape(-1, 1)

    diff = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]  # (N, N, 3)
    dist = np.linalg.norm(diff, axis=-1)  # (N, N)

    dist = np.where(dist < tolerance, tolerance, dist)

    accel = np.sum(
        ((G * masses.T) / np.power(dist, 3))[:, :, np.newaxis] * diff,
        axis=1
    )

    return accel
