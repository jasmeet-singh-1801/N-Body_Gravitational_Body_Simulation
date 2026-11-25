import json

import numpy as np
import pytest

from nbody_sim import config, scenarios
from nbody_sim.jpl_data import api
from nbody_sim.simulation import velocity_verlet_integrator
from nbody_sim.utils import to_com_frame

JPL_SCENARIOS = [name for path in sorted(config.ASSETS_DIR.glob("jpl_data_*.json"))
                 for name in json.loads(path.read_text())["scenarios"]]


def test_to_com_frame():
    rng = np.random.default_rng(0)
    m = rng.uniform(1, 5, 6)
    q, p = rng.standard_normal((6, 3)), rng.standard_normal((6, 3))
    q2, p2 = to_com_frame(m, q, p)
    assert np.allclose(m @ q2, 0.0)
    assert np.allclose(p2.sum(axis=0), 0.0)
    # relative positions and velocities are unchanged
    assert np.allclose(q2[1:] - q2[0], q[1:] - q[0])
    assert np.allclose(p2 / m[:, None] - p2[0] / m[0], p / m[:, None] - p[0] / m[0])


def test_build_scenario_is_in_com_frame(monkeypatch):
    # heliocentric fake data: sun at rest, one planet moving
    fake = {"sun": (2e30, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            "jupiter": (2e27, [7.8e11, 0.0, 0.0], [0.0, 2e27 * 1.3e4, 0.0])}
    monkeypatch.setattr(api, "fetch_body", lambda name, epoch: fake[name])
    sc = next(iter(api.build_scenario_jpl(["sun", "jupiter"], "2024-02-01").values()))
    m = np.array(sc["masses"])
    assert np.allclose(m @ np.array(sc["initial_positions"]), 0.0, atol=1e-15)
    assert np.allclose(np.sum(sc["initial_momenta"], axis=0), 0.0, atol=1e-15)


@pytest.mark.parametrize("name", JPL_SCENARIOS)
def test_saved_jpl_scenarios_do_not_drift(name):
    n_vars, m, args = scenarios.consult_scenario(name)
    steps = 200
    out = velocity_verlet_integrator(n_vars[..., :steps].copy(), m, steps, dt=args["dt"], G=1.0,
                                     tolerance=args["tolerance"], show_progress=False,
                                     force_calculator="vectorized")
    com = np.einsum("i,ijt->jt", m, out[:, 0]) / m.sum()
    assert np.abs(com).max() < 1e-12
