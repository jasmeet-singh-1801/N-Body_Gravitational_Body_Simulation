import numpy as np
import pytest

from nbody_sim.analytics.error_analysis import (
    kepler_checks,
    orbital_period,
    pericentre_times,
)
from nbody_sim.analytics.two_body import TwoBodySolution
from nbody_sim.simulation import velocity_verlet_integrator


def _orbit(dt, steps, analytic):
    # e = 0.82 ellipse, mu = 2, exact period 2 pi sqrt(a^3 / mu)
    n_vars = np.zeros((2, 2, 3, steps))
    n_vars[:, 0, 0, 0] = [0.5, -0.5]
    n_vars[:, 1, 1, 0] = [0.3, -0.3]
    m = np.ones(2)
    if analytic:
        out = TwoBodySolution().generate_analytical_trajectory(steps, dt, n_vars, m)
    else:
        out = velocity_verlet_integrator(n_vars, m, steps, dt=dt, G=1.0, tolerance=1e-12,
                                         show_progress=False, force_calculator="vectorized")
    return out[1, 0] - out[0, 0], out[1, 1] - out[0, 1]


def test_period_of_analytic_orbit():
    r, v = _orbit(0.005, 2000, analytic=True)
    c = kepler_checks(r, v, 2.0, 0.005)
    assert c["period"] == pytest.approx(2 * np.pi * np.sqrt(c["a"] ** 3 / 2.0), rel=1e-5)
    assert max(c["law1"], c["law2"], c["law3"]) < 1e-5


def test_period_is_not_doubled():
    # a sampled cosine: minima every 2 time units
    t = np.arange(0, 10, 0.01)
    assert orbital_period(2 + np.cos(np.pi * t), 0.01) == pytest.approx(2.0, rel=1e-4)


def test_pericentre_interpolated_between_samples():
    # minimum at t = 0.3337, between samples
    t = np.arange(0, 1, 0.1)
    assert pericentre_times((t - 0.3337) ** 2, 0.1)[0] == pytest.approx(0.3337, abs=1e-9)


def test_too_short_run_has_no_period():
    r, v = _orbit(0.01, 200, analytic=True)  # about 1.1 orbits
    c = kepler_checks(r, v, 2.0, 0.01)
    assert c["period"] is None and np.isnan(c["law3"])


def test_verlet_orbit_precesses():
    # verlet keeps areal velocity exactly, but the ellipse rotates at this dt
    r, v = _orbit(0.01, 500, analytic=False)
    c = kepler_checks(r, v, 2.0, 0.01)
    assert c["law2"] < 1e-12
    assert c["law3"] < 1e-3
    assert c["law1"] > 1e-2
