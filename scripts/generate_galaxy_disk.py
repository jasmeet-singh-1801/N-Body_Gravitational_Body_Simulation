import json
from pathlib import Path
import numpy as np


def sample_exponential_disk_radii(rng, n, R_d, R_max):
    """
    Sample radii from an exponential surface density disk ~ exp(-r/R_d),
    truncated at R_max.
    Uses inverse CDF for the 2D exponential disk: p(r) ~ r * exp(-r/R_d).
    CDF: 1 - exp(-r/R_d) * (1 + r/R_d)
    """
    u = rng.uniform(0.0, 1.0, size=n)

    # Invert CDF numerically (simple Newton) for stability
    r = -R_d * np.log(1 - u + 1e-15)  # good initial guess
    r = np.clip(r, 0.0, R_max)

    for _ in range(8):
        x = r / R_d
        cdf = 1.0 - np.exp(-x) * (1.0 + x)
        pdf = (r / (R_d * R_d)) * np.exp(-x)  # derivative of CDF
        r = r - (cdf - u) / (pdf + 1e-12)
        r = np.clip(r, 0.0, R_max)

    return r


def enclosed_mass_exponential_disk(r, M_disk, R_d):
    """
    Cumulative mass for exponential disk (2D surface density):
    M(<r) = M_disk * (1 - exp(-x) * (1 + x)), x = r/R_d
    """
    x = r / R_d
    return M_disk * (1.0 - np.exp(-x) * (1.0 + x))


def generate_galaxy_disk_scenario(
    seed=0,
    n_stars=200,
    M_central=50.0,
    M_disk_total=5.0,
    R_d=1.0,
    R_max=5.0,
    z_sigma=0.02,
    v_dispersion=0.02,
    G=1.0,
):
    rng = np.random.default_rng(seed)

    # Star masses (equal mass for simplicity)
    m_star = M_disk_total / n_stars
    masses = [M_central] + [m_star] * n_stars

    # Positions
    r = sample_exponential_disk_radii(rng, n_stars, R_d=R_d, R_max=R_max)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = rng.normal(0.0, z_sigma, size=n_stars)

    positions = [[0.0, 0.0, 0.0]]  # central mass
    positions += np.stack([x, y, z], axis=1).tolist()

    # Velocities (circular + small dispersion), tangential direction
    # Use enclosed mass: central + disk enclosed
    M_enc = M_central + enclosed_mass_exponential_disk(r, M_disk_total, R_d=R_d)
    v_circ = np.sqrt(G * M_enc / (r + 1e-6))

    # Tangential unit vectors: (-sin, cos)
    vx = -v_circ * np.sin(theta)
    vy =  v_circ * np.cos(theta)
    vz = rng.normal(0.0, v_dispersion, size=n_stars)

    # Add small random dispersion in-plane too
    vx += rng.normal(0.0, v_dispersion, size=n_stars)
    vy += rng.normal(0.0, v_dispersion, size=n_stars)

    # Central mass initially at rest
    velocities = [[0.0, 0.0, 0.0]]
    velocities += np.stack([vx, vy, vz], axis=1).tolist()

    # Convert velocities -> momenta p = m v
    momenta = [[0.0, 0.0, 0.0]]  # central
    for i in range(n_stars):
        momenta.append((m_star * np.array(velocities[i + 1])).tolist())

    scenario = {
        "number_of_bodies": 1 + n_stars,
        "masses": masses,
        "initial_positions": positions,
        "initial_momenta": momenta,
    }
    return scenario


if __name__ == "__main__":
    scenario_name = "disk-galaxy-sparse"

    scenario = generate_galaxy_disk_scenario(
        seed=0,
        n_stars=500,
        M_central=50.0,
        M_disk_total=5.0,
        R_d=1.0,
        R_max=5.0,
        z_sigma=0.02,
        v_dispersion=0.02,
        G=1.0,
    )

    out_path = Path("assets/galaxy_disk_scenario.json")
    out_path.parent.mkdir(exist_ok=True)

    with open(out_path, "w") as f:
        json.dump({scenario_name: scenario}, f, indent=2)

    print(f"Saved scenario '{scenario_name}' to {out_path}")
