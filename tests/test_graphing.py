import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from nbody_sim import animation, graphing, simulation, utils  # noqa: E402
from nbody_sim.analytics.three_body import EquilaterTriangleSolution  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run():
    masses = np.array([1.0, 1.0, 1.0])
    truth = EquilaterTriangleSolution().generate_analytical_trajectory(masses, 1.0, 1.0, 200, 1e-2)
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
