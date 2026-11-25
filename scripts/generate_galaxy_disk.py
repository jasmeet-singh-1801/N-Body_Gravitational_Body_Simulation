"""
Initial conditions for a thin exponential disk around a central mass, in the
spirit of Kuijken & Dubinski (1995), simplified:

- surface density  Sigma(R) = Sigma_0 exp(-R / R_d)  for R_min < R < R_max
- rotation from the softened central mass plus the exact thin-disk curve (Freeman 1970)
- random velocities from the Toomre parameter Q, so the disk is locally stable
- everything shifted to the centre-of-mass frame

Usage: python scripts/generate_galaxy_disk.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import i0, i1, k0, k1


def exponential_disk_cdf(r, R_d):
    x = r / R_d
    return 1.0 - np.exp(-x) * (1.0 + x)


def sample_radii(rng, n, R_d, R_min, R_max):
    # inverse cdf on a fine table, restricted to [R_min, R_max]
    r_tab = np.linspace(R_min, R_max, 10_000)
    cdf = exponential_disk_cdf(r_tab, R_d)
    u = rng.uniform(cdf[0], cdf[-1], n)
    return np.interp(u, cdf, r_tab)


def circular_velocity(r, M_central, M_disk, R_d, R_min, R_max, softening, G=1.0):
    # central mass with plummer softening
    v2_central = G * M_central * r**2 / (r**2 + softening**2) ** 1.5
    # thin exponential disk (Freeman 1970), Sigma_0 set by the mass inside [R_min, R_max]
    sigma_0 = M_disk / (2 * np.pi * R_d**2 * (exponential_disk_cdf(R_max, R_d) - exponential_disk_cdf(R_min, R_d)))
    y = r / (2 * R_d)
    v2_disk = 4 * np.pi * G * sigma_0 * R_d * y**2 * (i0(y) * k0(y) - i1(y) * k1(y))
    return np.sqrt(v2_central + v2_disk), sigma_0


def generate_galaxy_disk_scenario(
    seed=0,
    n_stars=200,
    M_central=50.0,
    M_disk_total=5.0,
    R_d=1.0,
    R_min=0.5,
    R_max=5.0,
    z_scale=0.05,
    toomre_q=1.5,
    softening=0.05,
    dt=2e-3,
    t_end=10.0,
    G=1.0,
):
    rng = np.random.default_rng(seed)
    m_star = M_disk_total / n_stars

    R = sample_radii(rng, n_stars, R_d, R_min, R_max)
    phi = rng.uniform(0.0, 2 * np.pi, n_stars)
    z = rng.normal(0.0, z_scale, n_stars)

    v_c, sigma_0 = circular_velocity(R, M_central, M_disk_total, R_d, R_min, R_max, softening, G)

    # epicyclic frequency kappa^2 = 2 (v/R) (v/R + dv/dR)
    dR = 1e-4
    v_plus, _ = circular_velocity(R + dR, M_central, M_disk_total, R_d, R_min, R_max, softening, G)
    v_minus, _ = circular_velocity(R - dR, M_central, M_disk_total, R_d, R_min, R_max, softening, G)
    omega = v_c / R
    kappa = np.sqrt(2 * omega * (omega + (v_plus - v_minus) / (2 * dR)))

    # toomre: Q = sigma_R kappa / (3.36 G Sigma); epicycle ratio sigma_phi / sigma_R = kappa / (2 omega)
    sigma_R = toomre_q * 3.36 * G * sigma_0 * np.exp(-R / R_d) / kappa
    sigma_phi = sigma_R * kappa / (2 * omega)
    # vertical: oscillation in the (dominant) central potential
    nu = np.sqrt(G * M_central / (R**2 + softening**2) ** 1.5)
    sigma_z = nu * z_scale

    v_R = rng.normal(0.0, sigma_R)
    v_phi = v_c + rng.normal(0.0, sigma_phi)
    v_z = rng.normal(0.0, sigma_z)

    pos = np.column_stack([R * np.cos(phi), R * np.sin(phi), z])
    vel = np.column_stack([
        v_R * np.cos(phi) - v_phi * np.sin(phi),
        v_R * np.sin(phi) + v_phi * np.cos(phi),
        v_z,
    ])

    masses = np.concatenate([[M_central], np.full(n_stars, m_star)])
    pos = np.vstack([[0.0, 0.0, 0.0], pos])
    vel = np.vstack([[0.0, 0.0, 0.0], vel])

    # centre-of-mass frame: no drift, zero total momentum
    pos -= masses @ pos / masses.sum()
    vel -= masses @ vel / masses.sum()

    params = {
        "seed": seed, "n_stars": n_stars, "M_central": M_central, "M_disk_total": M_disk_total,
        "R_d": R_d, "R_min": R_min, "R_max": R_max, "z_scale": z_scale, "toomre_q": toomre_q,
    }
    return {
        "number_of_bodies": 1 + n_stars,
        "masses": masses.tolist(),
        "initial_positions": pos.tolist(),
        "initial_momenta": (masses[:, None] * vel).tolist(),
        "integrator_args": {
            "dt": dt,
            "time_steps": round(t_end / dt) + 1,
            "tolerance": 1e-12,
            "softening": softening,
        },
        "generator": params,
    }


if __name__ == "__main__":
    out_path = Path("assets/galaxy_disk_scenario.json")
    scenario = generate_galaxy_disk_scenario()
    with open(out_path, "w") as f:
        json.dump({"scenarios": {"disk-galaxy-sparse": scenario}}, f, indent=2)
    print(f"Saved scenario 'disk-galaxy-sparse' to {out_path}")
