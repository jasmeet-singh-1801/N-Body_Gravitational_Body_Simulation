import numpy as np


def calculate_forces(positions, masses, G=1.0, tolerance=1e-10, softening=0.0):
    """Direct summation in plain Python loops; slow, kept as a readable reference."""
    N = positions.shape[0]
    accel = np.zeros_like(positions)

    if masses.ndim == 2:
        masses = masses.flatten()

    for i in range(N):
        for j in range(N):
            if i != j:
                diff = positions[j] - positions[i]

                dist = np.sqrt(diff[0]**2 + diff[1]**2 + diff[2]**2 + softening * softening)
                dist = max(dist, tolerance)

                accel[i] += G * masses[j] * diff / (dist**3)

    return accel
