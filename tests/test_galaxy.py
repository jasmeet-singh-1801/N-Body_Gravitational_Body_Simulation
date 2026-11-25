import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from nbody_sim import graphing, scenarios
from nbody_sim.simulation import (
    propagate_state,
    total_energy,
    velocity_verlet_integrator,
)

matplotlib.use("Agg")

_spec = importlib.util.spec_from_file_location(
    "generate_galaxy_disk", Path(__file__).resolve().parents[1] / "scripts" / "generate_galaxy_disk.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def galaxy():
    s = gen.generate_galaxy_disk_scenario(seed=1, n_stars=150)
    m = np.array(s["masses"])
    q = np.array(s["initial_positions"])
    v = np.array(s["initial_momenta"]) / m[:, None]
    return s, m, q, v


def test_centre_of_mass_frame(galaxy):
    _, m, q, v = galaxy
    assert np.allclose(m @ q, 0.0, atol=1e-12)
    assert np.allclose(m @ v, 0.0, atol=1e-12)


def test_radii_and_thickness(galaxy):
    s, _, q, _ = galaxy
    p = s["generator"]
    R = np.linalg.norm(q[1:, :2] - q[0, :2], axis=1)
    assert R.min() >= p["R_min"] - 1e-3 and R.max() <= p["R_max"] + 1e-3
    assert q[1:, 2].std() == pytest.approx(p["z_scale"], rel=0.3)


def test_radii_follow_exponential_profile():
    rng = np.random.default_rng(0)
    R = gen.sample_radii(rng, 200_000, R_d=1.0, R_min=0.5, R_max=5.0)
    # mean of r exp(-r) on [0.5, 5], by quadrature
    r = np.linspace(0.5, 5.0, 100_001)
    w = r * np.exp(-r)
    assert R.mean() == pytest.approx(np.sum(r * w) / np.sum(w), rel=5e-3)


def test_freeman_disk_looks_like_point_mass_far_away():
    v, _ = gen.circular_velocity(np.array([200.0]), M_central=0.0, M_disk=5.0, R_d=1.0,
                                 R_min=0.0, R_max=1e4, softening=0.0)
    assert v[0] ** 2 * 200.0 == pytest.approx(5.0, rel=1e-3)


def test_rotation_is_mostly_circular(galaxy):
    _, _, q, v = galaxy
    R = np.linalg.norm(q[1:, :2], axis=1)
    v_phi = (q[1:, 0] * v[1:, 1] - q[1:, 1] * v[1:, 0]) / R
    v_R = (q[1:, 0] * v[1:, 0] + q[1:, 1] * v[1:, 1]) / R
    assert np.all(v_phi > 0)  # everything rotates the same way
    assert np.abs(v_R).mean() < 0.1 * v_phi.mean()


def test_scenario_file_is_loadable_and_has_run_settings():
    n_vars, m, args = scenarios.consult_scenario("disk-galaxy-sparse")
    assert n_vars.shape[0] == len(m) == 201
    assert args["softening"] > 0 and args["dt"] <= 2e-3


def test_short_run_stays_a_disk(galaxy):
    s, m, q, v = galaxy
    args = s["integrator_args"]
    steps = 500  # t = 1, three inner orbits
    n_vars = np.zeros((len(m), 2, 3, steps))
    n_vars[:, 0, :, 0] = q
    n_vars[:, 1, :, 0] = m[:, None] * v
    out = velocity_verlet_integrator(n_vars, m, steps, dt=args["dt"], G=1.0, tolerance=1e-12,
                                     show_progress=False, force_calculator="vectorized",
                                     softening=args["softening"])
    h, _, _ = total_energy(out, m, steps, G=1.0, softening=args["softening"])
    assert np.abs(h - h[0]).max() / abs(h[0]) < 1e-4
    R = np.linalg.norm(out[1:, 0, :2, -1] - out[0, 0, :2, -1], axis=1)
    assert R.max() < 2 * s["generator"]["R_max"]
    assert out[1:, 0, 2, -1].std() < 3 * s["generator"]["z_scale"]


def test_jacobian_skipped_for_many_bodies(galaxy):
    _, m, q, v = galaxy
    n_vars = np.zeros((len(m), 2, 3, 3))
    n_vars[:, 0, :, 0] = q
    n_vars[:, 1, :, 0] = m[:, None] * v
    res = propagate_state(n_vars, m, dt=1e-3, G=1.0, tolerance=1e-12, save_results=False,
                          skip_jacobian=False, softening=0.05)
    assert res["jacobian_determinants"] is None


def test_many_body_plots(galaxy, tmp_path, monkeypatch):
    _, m, q, v = galaxy
    n_vars = np.zeros((len(m), 2, 3, 40))
    n_vars[:, 0, :, :] = q[:, :, None]
    n_vars[:, 1, :, :] = (m[:, None] * v)[:, :, None]
    h = np.ones(40)
    monkeypatch.setattr(graphing, "PLOT_DIR", tmp_path / "plots")
    monkeypatch.setattr(graphing, "ANIMATION_DIR", tmp_path / "anim")
    graphing.create_visualizations(
        n_vars=n_vars, n_mass=m, hamiltonian=h, kinetic_energy=h, potential_energy=h,
        jacobian_determinants=None, dt=0.01, time_steps=40, run_name="gal",
        show_plots=False, animate=True,
    )
    assert (tmp_path / "plots" / "gal" / "03_disk_snapshots.png").exists()
    assert not (tmp_path / "plots" / "gal" / "03_trajectory_analysis.png").exists()
    assert list((tmp_path / "anim").glob("anim_gal.*"))


def test_view_extent_ignores_escapers(galaxy):
    _, m, q, _ = galaxy
    n_vars = np.zeros((len(m), 2, 3, 1))
    n_vars[:, 0, :, 0] = q
    before = graphing.animation.disk_view_extent(n_vars, m)
    n_vars[1, 0, 0, 0] = 1e4  # one star far away
    assert graphing.animation.disk_view_extent(n_vars, m) == pytest.approx(before, rel=0.05)
