import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nbody_sim import scenarios, simulation
from nbody_sim.integrators import functions
from nbody_sim.integrators.registry import FORCE_CALCULATORS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_script(tmp_path, *args):
    (tmp_path / "assets").symlink_to(REPO_ROOT / "assets")
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_simulation.py"), *args],
        cwd=tmp_path, capture_output=True, text=True, env={"MPLBACKEND": "Agg", "PATH": ""},
    )


def test_list_scenarios():
    names = scenarios.list_scenarios()
    assert {"figure-8", "euler-collinear", "disk-galaxy-200", "random"} <= set(names)


def test_unknown_scenario_raises():
    with pytest.raises(ValueError, match="figure-8"):
        scenarios.consult_scenario("no-such-scenario")


def test_consult_scenario_does_not_share_args():
    _, _, a = scenarios.consult_scenario("figure-8")
    a["dt"] = -1.0
    _, _, b = scenarios.consult_scenario("figure-8")
    assert b["dt"] != -1.0


def test_random_scenario_setup():
    n_vars, m, args = scenarios.setup_initial_conditions("random")
    assert "time_steps" not in args
    assert n_vars.shape[0] == len(m)


@pytest.mark.parametrize("integrator", ["velocity-verlet", "symplectic-euler"])
@pytest.mark.parametrize("force", ["loop-based", "numba"])
def test_propagate_state_uses_chosen_integrator_and_force(integrator, force, monkeypatch):
    calls = []
    real = FORCE_CALCULATORS[force]

    def spy(*a, **k):
        calls.append(force)
        return real(*a, **k)

    monkeypatch.setitem(FORCE_CALCULATORS, force, spy)
    # verlet with the numba direct sum and few bodies runs the compiled loop instead
    real_compiled = functions.verlet_direct

    def compiled_spy(*a, **k):
        calls.append("compiled")
        return real_compiled(*a, **k)

    monkeypatch.setattr(functions, "verlet_direct", compiled_spy)
    n_vars, m, args = scenarios.consult_scenario("figure-8")
    n_vars = n_vars[..., :50].copy()
    kw = {"dt": args["dt"], "G": 1.0, "tolerance": args["tolerance"], "save_results": False, "skip_jacobian": True}
    res = simulation.propagate_state(n_vars, m, integrator_name=integrator, force_calculator=force, **kw)
    ref = simulation.INTEGRATORS[integrator]["func"](
        n_vars.copy(), m, 50, dt=args["dt"], G=1.0, tolerance=args["tolerance"],
        show_progress=False, force_calculator="vectorized")
    expected = "compiled" if (force, integrator) == ("numba", "velocity-verlet") else force
    assert calls and set(calls) == {expected}  # the chosen calculator was really used
    assert np.allclose(res["n_vars"], ref, rtol=1e-10, atol=1e-12)


def test_script_list(tmp_path):
    result = _run_script(tmp_path, "--list")
    assert result.returncode == 0, result.stderr
    assert "figure-8" in result.stdout and "symplectic-euler" in result.stdout


def test_script_runs_with_options(tmp_path):
    result = _run_script(tmp_path, "-s", "figure-8", "-i", "symplectic-euler", "-f", "numba",
                         "--steps", "40", "--dt", "0.005", "--softening", "0.01", "--no-jacobian", "--no-plots")
    assert result.returncode == 0, result.stderr
    data = np.load(tmp_path / "outputs" / "results" / "figure_8_symplectic_euler_numba.npz")
    assert str(data["integrator"]) == "symplectic-euler"
    assert str(data["force_calculator"]) == "numba"
    assert data["n_vars"].shape[-1] == 40
    assert float(data["dt"]) == 0.005
    assert float(data["softening"]) == 0.01


def test_script_rejects_unknown_integrator(tmp_path):
    result = _run_script(tmp_path, "-i", "rk4")
    assert result.returncode != 0 and "invalid choice" in result.stderr


def test_scenario_summaries():
    rows = {r["name"]: r for r in scenarios.scenario_summaries()}
    assert set(rows) == set(scenarios.list_scenarios())
    # same 5 years in two files with different length units
    assert "5.0 years" in rows["inner-planets-2024-02-01"]["notes"]
    assert "5.0 years" in rows["outer-planets-2026-03-01"]["notes"]
    assert rows["figure-8"]["t_end"] == pytest.approx(6.3259)
    assert "fixed bodies" in rows["two-fixed-centres"]["notes"]


def test_script_list_is_grouped(tmp_path):
    out = _run_script(tmp_path, "--list").stdout
    assert "SCENARIOS" in out and "INTEGRATORS" in out and "FORCE CALCULATORS" in out
    assert "Solar system from JPL Horizons" in out


def test_check_scenarios_script(tmp_path):
    (tmp_path / "assets").symlink_to(REPO_ROOT / "assets")
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_scenarios.py"), "figure-8", "two-fixed-centres"],
        cwd=tmp_path, capture_output=True, text=True, env={"MPLBACKEND": "Agg", "PATH": ""},
    )
    assert result.returncode == 0, result.stderr
    rows = (tmp_path / "outputs" / "checks" / "scenarios.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[1].startswith("figure-8")


@pytest.mark.parametrize("option, value", [("--steps", "0"), ("--steps", "1"), ("--dt", "0"), ("--dt", "-0.01"),
                                           ("--dt", "nan"), ("--softening", "-1"), ("--save-every", "0")])
def test_impossible_option_is_refused(tmp_path, option, value):
    out = _run_script(tmp_path, "-s", "figure-8", f"{option}={value}", "--no-show", "--no-plots", "--no-jacobian")
    assert out.returncode == 2
    assert option in out.stderr and "Traceback" not in out.stderr
    assert not (tmp_path / "outputs").exists()


def test_unknown_scenario_on_the_command_line(tmp_path):
    out = _run_script(tmp_path, "-s", "no-such-scenario")
    assert out.returncode == 2
    assert "figure-8" in out.stderr and "Traceback" not in out.stderr
