import json

import numpy as np
import pytest

from nbody_sim import config, scenarios
from nbody_sim.simulation import (
    propagate_state,
    symplectic_euler_integrator,
    velocity_verlet_integrator,
)

PERIODIC = ["figure-8", "butterfly-1", "broucke-r1", "dragonfly"]
RAW = json.loads((config.ASSETS_DIR / "initial_scenarios.json").read_text())["scenarios"]


@pytest.mark.parametrize("name", PERIODIC + ["skinny-pineapple"])
def test_zero_total_momentum(name):
    # broucke-r1 and dragonfly had sign typos that gave a net momentum
    assert np.abs(np.sum(RAW[name]["initial_momenta"], axis=0)).max() < 1e-9


@pytest.mark.parametrize("name", PERIODIC)
def test_run_is_one_period(name):
    a = RAW[name]["integrator_args"]
    t_end = (a["time_steps"] - 1) * a["dt"] * a["save_every"]
    assert t_end == pytest.approx(RAW[name]["period"], rel=1e-9)


@pytest.mark.parametrize("name", ["figure-8", "broucke-r1"])
def test_orbit_closes_after_one_period(name):
    n_vars, m, a = scenarios.consult_scenario(name)
    out = velocity_verlet_integrator(n_vars, m, n_vars.shape[-1], G=1.0, show_progress=False,
                                     force_calculator="vectorized", **a)
    x = out.reshape(-1, out.shape[-1])
    assert np.linalg.norm(x[:, -1] - x[:, 0]) / np.linalg.norm(x[:, 0]) < 1e-3


@pytest.mark.parametrize("integrator", [velocity_verlet_integrator, symplectic_euler_integrator])
def test_save_every_stores_every_nth_step(integrator):
    n_vars, m, _ = scenarios.consult_scenario("figure-8")
    kw = {"dt": 0.01, "G": 1.0, "tolerance": 1e-12, "show_progress": False, "force_calculator": "vectorized"}
    full = np.zeros(n_vars.shape[:3] + (301,))
    full[..., 0] = n_vars[..., 0]
    full = integrator(full, m, 301, **kw)
    sub = np.zeros(n_vars.shape[:3] + (31,))
    sub[..., 0] = n_vars[..., 0]
    sub = integrator(sub, m, 31, save_every=10, **kw)
    assert np.array_equal(sub, full[..., ::10])


def test_jacobian_with_save_every_and_budget(monkeypatch):
    n_vars, m, _ = scenarios.consult_scenario("figure-8")
    nv = n_vars[..., :21].copy()
    kw = {"dt": 0.001, "G": 1.0, "tolerance": 1e-12, "save_results": False, "skip_jacobian": False}
    res = propagate_state(nv, m, save_every=5, **kw)
    assert np.abs(np.cumprod(res["jacobian_determinants"]) - 1).max() < 1e-8
    monkeypatch.setattr(config, "JACOBIAN_MAX_WORK", 100)
    assert propagate_state(nv, m, save_every=5, **kw)["jacobian_determinants"] is None


def test_saved_dt_is_time_between_stored_states(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    n_vars, m, _ = scenarios.consult_scenario("figure-8")
    propagate_state(n_vars[..., :11].copy(), m, dt=0.001, G=1.0, tolerance=1e-12, save_every=4,
                    skip_jacobian=True, scenario="t")
    data = np.load(next((tmp_path / "results").glob("*.npz")))
    assert float(data["dt"]) == pytest.approx(0.004)
    assert int(data["save_every"]) == 4
    assert data["t"][-1] == pytest.approx(0.04)


def _all_scenarios():
    out = {}
    for path in sorted(config.ASSETS_DIR.glob("*.json")):
        for name, sc in json.loads(path.read_text())["scenarios"].items():
            if "initial_momenta" in sc and "frozen_bodies" not in sc:
                out[name] = sc
    return out


@pytest.mark.parametrize("name", sorted(_all_scenarios()))
def test_every_scenario_has_zero_total_momentum(name):
    # otherwise the whole system drifts (star-3planets-moon-opposite moved 0.09 per run before the fix)
    sc = _all_scenarios()[name]
    p = np.array(sc["initial_momenta"], float)
    assert np.linalg.norm(p.sum(axis=0)) < 1e-9 * np.abs(p).sum()
