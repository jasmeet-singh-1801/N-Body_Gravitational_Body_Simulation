import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from nbody_sim import animation, graphing, simulation, utils  # noqa: E402
from nbody_sim.analytics.three_body import EquilateralTriangleSolution  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run():
    masses = np.array([1.0, 1.0, 1.0])
    truth = EquilateralTriangleSolution().generate_analytical_trajectory(masses, 1.0, 1.0, 200, 1e-2)
    n_vars = np.zeros_like(truth)
    n_vars[..., 0] = truth[..., 0]
    n_vars = simulation.velocity_verlet_integrator(
        n_vars, masses, time_steps=200, dt=1e-2, show_progress=False, force_calculator="vectorized"
    )
    h, k, p = simulation.total_energy(n_vars, masses, 200)
    return dict(n_vars=n_vars, n_mass=masses, hamiltonian=h, kinetic_energy=k, potential_energy=p, dt=1e-2)


def test_create_visualizations_writes_all_figures(run, tmp_path, monkeypatch):
    monkeypatch.setattr(graphing, "PLOT_DIR", tmp_path)

    graphing.create_visualizations(
        **run,
        jacobian_determinants=np.ones(200),
        time_steps=200,
        run_name="smoke",
        show_plots=False,
        animate=False,
    )

    written = sorted(p.name for p in (tmp_path / "smoke").iterdir())
    assert written == [
        "01_initial_configuration.png",
        "03_trajectory_analysis.png",
        "04_phase_space.png",
        "05_conservation_laws.png",
    ]


def test_conservation_plot_without_jacobian(run, tmp_path):
    graphing.plot_conservation_laws(
        run["hamiltonian"], run["kinetic_energy"], run["potential_energy"], run["dt"],
        jacobian_determinants=None, save_path=tmp_path / "c.png", show=False,
    )
    assert (tmp_path / "c.png").exists()


def test_few_body_animation(run, tmp_path):
    # small 3-body run: planar, names, energy panel
    frames = run["n_vars"][..., ::20]
    path = tmp_path / "a.gif"
    animation.animate_few_bodies(frames, run["n_mass"], run["dt"] * 20, path, title="test",
                                 body_names=["a", "b", "c"], hamiltonian=run["hamiltonian"][::20])
    assert path.exists()


def test_planar_systems_are_detected():
    t = np.linspace(0, 2 * np.pi, 50)
    circle = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)])[None]
    _, labels, planar = animation.plane_of_motion(circle)
    assert planar and labels == ["x", "y"]
    tilted = np.stack([np.cos(t), np.sin(t) * 0.7, np.sin(t) * 0.7])[None]
    assert animation.plane_of_motion(tilted)[2]  # planar, but not a coordinate plane
    helix = np.stack([np.cos(t), np.sin(t), t])[None]
    assert not animation.plane_of_motion(helix)[2]


def test_star_is_gold_and_biggest():
    m = np.array([1.0, 3e-6, 1e-6, 1e-3])
    assert animation.body_colors(m)[0] == animation.PALETTE[0]
    assert np.argmax(animation.body_sizes(m)) == 0


def test_visualize_npz_script_respects_no_animate(run, tmp_path):
    utils.save_results_npz(
        out_dir=tmp_path / "outputs", run_scenario="smoke", integrator="velocity-verlet",
        force_calculator="vectorized", dt=run["dt"], G=1.0, tolerance=1e-12,
        n_mass=run["n_mass"], n_vars=run["n_vars"], hamiltonian=run["hamiltonian"],
        kinetic_energy=run["kinetic_energy"], potential_energy=run["potential_energy"],
    )
    npz = next((tmp_path / "outputs" / "results").glob("*.npz"))

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "visualize_npz.py"), str(npz), "--no-show", "--no-animate"],
        cwd=tmp_path, capture_output=True, text=True, env={"MPLBACKEND": "Agg", "PATH": ""},
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "outputs" / "plots" / "smoke_velocity_verlet_vectorized" / "05_conservation_laws.png").exists()
    assert not (tmp_path / "outputs" / "animations").exists()


def _star_planet_moon(moon_distance, planet_mass=1e-3, steps=400):
    # star at rest, planet on a circle at r = 1, moon on a circle around the planet
    m = np.array([1.0, planet_mass, 1e-6])
    n_vars = np.zeros((3, 2, 3, steps))
    n_vars[1, 0, 0, 0] = 1.0
    n_vars[1, 1, 1, 0] = m[1] * 1.0
    n_vars[2, 0, 0, 0] = 1.0 + moon_distance
    n_vars[2, 1, 1, 0] = m[2] * (1.0 + np.sqrt(planet_mass / moon_distance))
    p, q = utils.to_com_frame(m, n_vars[:, 0, :, 0], n_vars[:, 1, :, 0])
    n_vars[:, 0, :, 0], n_vars[:, 1, :, 0] = p, q
    return simulation.velocity_verlet_integrator(n_vars, m, steps, dt=2e-4, show_progress=False,
                                                 force_calculator="vectorized"), m


def test_moon_is_found_inside_hill_radius():
    # hill radius of the planet (1e-3 / 3)^(1/3) = 0.069
    out, m = _star_planet_moon(0.02)
    assert animation.find_satellite(out, m) == (2, 1)
    view = animation.satellite_view(out, m, ["sun", "planet", "moon"])
    assert view["label"] == "Moon around Planet"
    assert np.allclose(np.linalg.norm(view["xy"], axis=0), 0.02, rtol=0.05)


def test_no_moon_outside_hill_radius_or_without_hierarchy(run):
    out, m = _star_planet_moon(0.15)
    assert animation.find_satellite(out, m) is None
    assert animation.find_satellite(run["n_vars"], run["n_mass"]) is None  # three equal masses


def test_animation_with_moon_panel(tmp_path):
    out, m = _star_planet_moon(0.02)
    path = tmp_path / "moon.gif"
    animation.animate_few_bodies(out[..., ::40], m, 2e-4 * 40, path, satellite=animation.satellite_view(out, m),
                                 satellite_stride=40)
    assert path.exists()


def test_moon_orbit_figure(run, tmp_path):
    out, m = _star_planet_moon(0.02)
    fig = graphing.plot_satellite_orbit(out, m, 2e-4, ["sun", "planet", "moon"], save_path=tmp_path / "m.png", show=False)
    assert fig is not None and (tmp_path / "m.png").exists()
    # no moon: no figure
    assert graphing.plot_satellite_orbit(run["n_vars"], run["n_mass"], run["dt"], show=False) is None
