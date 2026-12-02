import numpy as np
import pytest

from nbody_sim import config, scenarios
from nbody_sim.analytics import stability
from nbody_sim.analytics.two_body import TwoBodySolution
from nbody_sim.integrators.compiled import verlet_direct
from nbody_sim.integrators.wisdom_holman import (
    from_democratic,
    kepler_drift,
    to_democratic,
    wisdom_holman_integrator,
)
from nbody_sim.simulation import total_energy


def _close(a, b, rel):
    # round-off grows with the speed (e = 0.9 has v = 4.4 at pericentre), so compare relative to size
    return np.allclose(a, b, rtol=0, atol=rel * max(np.linalg.norm(b), 1.0))


def _invariants(r, v, mu=1.0):
    h = np.cross(r, v)
    return 0.5 * v @ v - mu / np.linalg.norm(r), h, np.cross(v, h) / mu - r / np.linalg.norm(r)


@pytest.mark.parametrize("r, v", [([1, 0, 0], [0, 1, 0]),                     # circle
                                  ([0.1, 0, 0], [0, np.sqrt(19), 0]),          # e = 0.9
                                  ([1, 0.2, 0.3], [-0.2, 0.9, 0.4]),           # tilted ellipse
                                  ([1, 0, 0], [0, 1.6, 0.2])])                 # hyperbola
def test_kepler_drift_is_exact(r, v):
    r, v = np.array(r, float), np.array(v, float)
    a = r.copy(), v.copy()
    kepler_drift(*a, 1.0, 0.37)
    kepler_drift(*a, 1.0, 1.21)
    b = r.copy(), v.copy()
    kepler_drift(*b, 1.0, 1.58)
    assert _close(a[0], b[0], 1e-13) and _close(a[1], b[1], 1e-13)  # 2 drifts = 1 drift
    for x, y in zip(_invariants(r, v), _invariants(*b)):
        assert _close(x, y, 1e-13)                            # energy, angular momentum, eccentricity vector
    kepler_drift(*b, 1.0, -1.58)
    assert _close(b[0], r, 1e-13) and _close(b[1], v, 1e-13)  # and back


def test_kepler_drift_full_periods_of_eccentric_orbit():
    r, v = np.array([0.1, 0.0, 0.0]), np.array([0.0, np.sqrt(19), 0.0])  # e = 0.9, a = 1, period 2 pi
    kepler_drift(r, v, 1.0, 10 * 2 * np.pi)
    # after 63 time units, 3e-13 in time at the fastest point
    assert _close(r, [0.1, 0, 0], 1e-11) and _close(v, [0, np.sqrt(19), 0], 1e-11)


def test_democratic_coordinates_round_trip():
    rng = np.random.default_rng(0)
    m = np.array([1.0, 1e-3, 3e-4, 5e-5])
    q, p = rng.standard_normal((4, 3)), rng.standard_normal((4, 3)) * m[:, None]
    Q, P = to_democratic(q, p, m, 0)
    q2, p2 = from_democratic(Q, P, m, 0, m @ q / m.sum(), p.sum(0) / m.sum())
    assert np.allclose(q2, q, atol=1e-15) and np.allclose(p2, p, atol=1e-15)


def _star_planet(steps, dt):
    m = np.array([1.0, 1e-3])
    n_vars = np.zeros((2, 2, 3, steps))
    n_vars[1, 0, 0, 0] = 1.0
    n_vars[1, 1, 1, 0] = m[1] * 1.2  # eccentric orbit
    n_vars[0, 1, 1, 0] = -n_vars[1, 1, 1, 0]
    return n_vars, m


def test_two_body_far_better_than_verlet():
    steps, dt = 200, 0.05
    n_vars, m = _star_planet(steps, dt)
    exact = TwoBodySolution().generate_analytical_trajectory(steps, dt, n_vars.copy(), m)
    wh = wisdom_holman_integrator(n_vars.copy(), m, steps, dt)
    vv = verlet_direct(n_vars.copy(), m, steps, dt, 1.0, 1e-12)
    err = [np.abs(x[:, 0] - exact[:, 0]).max() for x in (wh, vv)]
    assert err[0] < 1e-4 and err[0] < err[1] / 50


def test_momentum_and_centre_of_mass_are_exact():
    m, state = _solar()
    n_vars = np.zeros(state.shape + (50,))
    n_vars[..., 0] = state
    n_vars[:, 1, :, 0] += m[:, None] * [1e-3, 0, 0]  # moving system
    out = wisdom_holman_integrator(n_vars, m, 50, 0.05, save_every=10)
    p = out[:, 1].sum(0)
    assert np.allclose(p, p[:, :1], atol=1e-17)
    com = np.einsum("i,ijt->jt", m, out[:, 0]) / m.sum()
    t = np.arange(50) * 0.5
    assert np.allclose(com, com[:, :1] + p[:, :1] / m.sum() * t, atol=1e-13)


def _solar():
    n_vars, m, _ = scenarios.consult_scenario("solar-system-2024-02-01")
    return stability.merge_bodies(m, n_vars[..., 0].copy(), 3, 4)  # earth-moon barycentre


UNIT_DAYS = 58.13156  # time unit of the JPL scenarios (length 1 AU, mass 1 sun)


def _mercury_precession(dt_days, years=1000, light_speed=None):
    # arcsec per century, angle of mercury's eccentricity vector in the reference plane
    m, state = _solar()
    unit_days = UNIT_DAYS
    every = round(10 * 365.25 / dt_days)
    n = years // 10 + 1
    n_vars = np.zeros(state.shape + (n,))
    n_vars[..., 0] = state
    out = wisdom_holman_integrator(n_vars, m, n, dt_days / unit_days, save_every=every, light_speed=light_speed)
    r = out[1, 0] - out[0, 0]
    v = out[1, 1] / m[1] - out[0, 1] / m[0]
    h = np.cross(r, v, axis=0)
    e = np.cross(v, h, axis=0) / (m[0] + m[1]) - r / np.linalg.norm(r, axis=0)
    angle = np.unwrap(np.arctan2(e[1], e[0]))
    return np.polyfit(np.arange(n) * 10, angle, 1)[0] * 100 * 206265, out, m


def test_mercury_precession_converges():
    # newtonian planetary part known to be about 532 arcsec per century; velocity verlet with
    # dt = 0.25 day gives -49000 (see stability study)
    rate4, _, _ = _mercury_precession(4)
    rate2, _, _ = _mercury_precession(2)
    assert abs(rate4 - rate2) < 1.0
    assert rate2 == pytest.approx(532, rel=0.03)


def test_relativity_adds_43_arcsec_per_century():
    # 6 pi G M / (c^2 a (1 - e^2)) per orbit: 42.98 arcsec per century for Mercury
    c = config.SPEED_OF_LIGHT * UNIT_DAYS * config.DAY / config.AU
    newton, _, _ = _mercury_precession(4)
    gr, out, m = _mercury_precession(4, light_speed=c)
    assert gr - newton == pytest.approx(42.98, rel=0.01)
    h, _, _ = total_energy(out, m, out.shape[-1])
    r2 = np.sum((out[1:, 0] - out[0, 0]) ** 2, axis=1)
    h = h - 3 * m[0] ** 2 / c**2 * np.sum(m[1:, None] / r2, axis=0)  # with the relativistic potential
    assert np.abs(h - h[0]).max() / abs(h[0]) < 1e-7


def test_energy_error_falls_as_dt_squared():
    errors = []
    for dt_days in (8, 4):
        _, out, m = _mercury_precession(dt_days, years=200)
        h, _, _ = total_energy(out, m, out.shape[-1])
        errors.append(np.abs(h - h[0]).max() / abs(h[0]))
    assert 3 < errors[0] / errors[1] < 5


def test_rejects_unsuitable_systems():
    n_vars, m = _star_planet(3, 0.01)
    with pytest.raises(ValueError, match="softening"):
        wisdom_holman_integrator(n_vars, m, 3, 0.01, softening=0.1)
    with pytest.raises(ValueError, match="frozen"):
        wisdom_holman_integrator(n_vars, m, 3, 0.01, frozen_bodies=[0])
    with pytest.raises(ValueError, match="dominant"):
        wisdom_holman_integrator(n_vars, np.array([1.0, 0.5]), 3, 0.01)


@pytest.mark.parametrize("r, v, dt", [([1, 0, 0], [0, 1, 0], 0.07),                      # circle
                                      ([0.1, 0, 0], [0, np.sqrt(19), 0], 0.3),            # e = 0.9
                                      ([1, 0.2, 0.3], [-0.2, 0.9, 0.4], 2.5),             # long drift
                                      ([1, 0, 0], [0, 1.6, 0.2], 1.3),                    # hyperbola
                                      ([0.387, 0.01, 0.02], [0.05, 1.6, 0.1], 0.004)])    # short step
def test_drift_tangent_matches_complex_step(r, v, dt):
    from nbody_sim.integrators.wisdom_holman import kepler_drift_tangent

    rng = np.random.default_rng(1)
    r, v = np.array(r, float), np.array(v, float)
    dr, dv = rng.standard_normal(3), rng.standard_normal(3)
    rc, vc = r + 1e-100j * dr, v + 1e-100j * dv
    kepler_drift(rc, vc, 1.0, dt)
    a, b = r.copy(), v.copy()
    kepler_drift_tangent(a, b, dr, dv, 1.0, dt)
    assert np.allclose(dr, rc.imag / 1e-100, rtol=0, atol=1e-13 * np.abs(dr).max())
    assert np.allclose(dv, vc.imag / 1e-100, rtol=0, atol=1e-13 * np.abs(dv).max())
    kepler_drift(r, v, 1.0, dt)
    assert np.array_equal(a, r) and np.array_equal(b, v)  # the orbit itself is unchanged


@pytest.mark.parametrize("gr", [0.0, 1e-3])  # the Sun gives 3e-8; 1e-3 makes the term large enough to test
def test_step_tangent_matches_complex_step(gr):
    from nbody_sim.integrators.wisdom_holman import _advance, _advance_tangent

    m, state = _solar()
    Q, P = to_democratic(state[:, 0], state[:, 1], m, 0)
    rng = np.random.default_rng(2)
    dQ, dP = rng.standard_normal(Q.shape), rng.standard_normal(P.shape) * m[1:, None]
    args = (m[1:], m[0], 1.0, 1e-20, 0.07, 200, gr)
    Qc, Pc = Q + 1e-100j * dQ, P + 1e-100j * dP
    _advance(Qc, Pc, *args)
    Qr, Pr = np.ascontiguousarray(Q.copy()), np.ascontiguousarray(P.copy())
    _advance(Qr, Pr, *args)
    Q, P, dQ, dP = (np.ascontiguousarray(x) for x in (Q, P, dQ, dP))
    _advance_tangent(Q, P, dQ, dP, *args)
    assert np.allclose(dQ, Qc.imag / 1e-100, rtol=0, atol=1e-11 * np.abs(dQ).max())
    assert np.allclose(dP, Pc.imag / 1e-100, rtol=0, atol=1e-11 * np.abs(dP).max())
    # the orbit is bit-for-bit the one without tangent (complex arithmetic rounds its real part differently)
    assert np.array_equal(Q, Qr) and np.array_equal(P, Pr)
