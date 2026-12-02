import numpy as np
import pytest

from nbody_sim import scenarios
from nbody_sim.analytics import stability
from nbody_sim.analytics.two_body import TwoBodySolution


def _solar():
    n_vars, m, _ = scenarios.consult_scenario("solar-system-2024-02-01")
    return m, n_vars[..., 0].copy()


def test_merge_keeps_mass_momentum_and_centre_of_mass():
    m, state = _solar()
    m2, s2 = stability.merge_bodies(m, state, 3, 4)  # earth and moon
    assert len(m2) == len(m) - 1
    assert m2.sum() == pytest.approx(m.sum(), rel=1e-15)
    assert np.allclose(s2[:, 1].sum(0), state[:, 1].sum(0), atol=1e-17)
    assert np.allclose(m2 @ s2[:, 0], m @ state[:, 0], atol=1e-17)


def test_perturbation_size_and_frame():
    m, state = _solar()
    out = stability.perturb(m, state, 1e-8, np.random.default_rng(0))
    shift = np.linalg.norm(out[:, 0] - state[:, 0], axis=1)
    # every planet moved by 1e-8 (plus the tiny shift back to the centre-of-mass frame)
    assert np.allclose(shift[1:], 1e-8, rtol=1e-3)
    assert np.allclose(m @ out[:, 0], 0.0, atol=1e-15)  # positions up to 30 AU
    assert np.allclose(out[:, 1], state[:, 1], atol=1e-17)  # momenta unchanged


def test_orbital_elements_of_exact_kepler_orbit_are_constant():
    n_vars = np.zeros((2, 2, 3, 400))
    n_vars[:, 0, 0, 0] = [0.5, -0.5]
    n_vars[:, 1, 1, 0] = [0.3, -0.3]
    out = TwoBodySolution().generate_analytical_trajectory(400, 0.01, n_vars, np.ones(2))
    a, e = stability.heliocentric_elements(out, np.ones(2))
    assert np.allclose(a[1], a[1, 0], rtol=1e-10) and np.allclose(e[1], 0.82, rtol=1e-8)
    assert np.isnan(a[0]).all()


@pytest.mark.parametrize("index, a_ref, e_ref", [(1, 0.387, 0.206), (2, 0.723, 0.007), (3, 1.000, 0.017),
                                                 (5, 1.524, 0.093), (6, 5.20, 0.048)])
def test_planet_elements_from_jpl_data(index, a_ref, e_ref):
    # textbook values of mercury, venus, earth, mars, jupiter (length unit 1 AU)
    m, state = _solar()
    a, e = stability.heliocentric_elements(state[..., None], m)
    assert a[index, 0] == pytest.approx(a_ref, rel=0.01)
    assert e[index, 0] == pytest.approx(e_ref, abs=0.005)


def _two_planets(a2, mu=1e-4):
    """Star with two planets of mass mu on circular orbits at a = 1 and a2."""
    from nbody_sim.utils import to_com_frame

    m = np.array([1.0, mu, mu])
    s = np.zeros((3, 2, 3))
    for i, (a, phase) in enumerate([(1.0, 0.0), (a2, 2.0)], start=1):
        v = np.sqrt((1 + mu) / a)
        s[i, 0] = a * np.cos(phase), a * np.sin(phase), 1e-3 * i
        s[i, 1, :2] = mu * v * np.array([-np.sin(phase), np.cos(phase)])
    s[:, 0], s[:, 1] = to_com_frame(m, s[:, 0], s[:, 1])
    return m, s


def _lyapunov(a2, integrator, dt):
    m, s = _two_planets(a2)
    dev = np.zeros_like(s)
    dev[1:, 0] = 1e-9 * np.random.default_rng(0).standard_normal((2, 3))
    return stability.lyapunov_benettin(m, s, dev, 800, round(10 / dt), dt, integrator=integrator)


@pytest.mark.parametrize("integrator, dt", [("wisdom-holman", 0.01), ("velocity-verlet", 0.005)])
def test_lyapunov_separates_chaotic_and_regular_orbits(integrator, dt):
    # planets at a = 1 and 1.10 (mass 1e-4) are chaotic, at 1 and 1.8 regular. Near the chaos boundary
    # (e.g. 1.12) single runs stick to regular islands for long times and the finite-time lambda
    # scatters between integrators, so a case well inside is used.
    lam_chaos, refs = _lyapunov(1.10, integrator, dt)
    lam_regular, _ = _lyapunov(1.8, integrator, dt)
    assert lam_chaos[-1] > 10 * lam_regular[-1]
    assert lam_regular[-1] / lam_regular[399] < 0.65  # regular: lambda ~ 1/t, halves when t doubles
    assert refs.shape == (801, 3, 2, 3)


def test_tangent_vector_matches_finite_differences():
    # imaginary part of a complex run = linearised flow; central differences agree to O(eps^2)
    from nbody_sim.integrators.wisdom_holman import _advance, to_democratic

    m, state = _solar()
    m, state = stability.merge_bodies(m, state, 3, 4)
    Q, P = to_democratic(state[:, 0], state[:, 1], m, 0)
    rng = np.random.default_rng(3)
    dQ, dP = rng.standard_normal(Q.shape), rng.standard_normal(P.shape) * m[1:, None]
    args = (m[1:], m[0], 1.0, 1e-20, 0.07, 100)
    Qc, Pc = Q + 1e-100j * dQ, P + 1e-100j * dP
    _advance(Qc, Pc, *args)
    eps = 1e-6
    out = []
    for sign in (1, -1):
        q, p = np.ascontiguousarray(Q + sign * eps * dQ), np.ascontiguousarray(P + sign * eps * dP)
        _advance(q, p, *args)
        out.append(q)
    fd = (out[0] - out[1]) / (2 * eps)
    assert np.abs(Qc.imag / 1e-100 - fd).max() < 1e-6 * np.abs(fd).max()


def test_single_planet_is_regular_with_tangent_vector():
    # sun and mercury only: the log sum must grow like ln t. (Two nearby orbits instead reach a log sum
    # of 40-45 after 100 kyr: round-off in a accumulates and the shear stretches it.)
    m, state = _solar()
    keep = [0, 1]
    m2, s2 = m[keep], state[keep].copy()
    dev = stability.perturb(m2, s2, 1e-8, np.random.default_rng(0)) - s2
    steps = round(1000 * 365.25 / 4)
    dt = 4 / 58.13156
    lam, _ = stability.lyapunov_variational(m2, s2, dev, 40, steps, dt)
    log_sum = lam * np.arange(1, 41) * steps * dt
    assert log_sum[-1] - log_sum[9] < 2.5  # ln(4) = 1.4 for regular growth


def test_resumed_run_is_identical(tmp_path):
    # interrupt after the first checkpoint, continue from it: bit for bit the same as one uninterrupted run
    m, s = _two_planets(1.8)
    dev = np.zeros_like(s)
    dev[1:, 0] = 1e-9
    args = (m, s, dev, 6, 50, 0.01)
    lam_full, refs_full = stability.lyapunov_variational(*args)
    ck = tmp_path / "run.npz"

    class Stop(Exception):
        pass

    def stop(done, lam):
        raise Stop

    with pytest.raises(Stop):
        stability.lyapunov_variational(*args, checkpoint=str(ck), checkpoint_every=2, progress=stop)
    assert ck.exists()
    lam, refs = stability.lyapunov_variational(*args, checkpoint=str(ck), checkpoint_every=2)
    assert np.array_equal(lam, lam_full) and np.array_equal(refs, refs_full)
    with pytest.raises(ValueError, match="other parameters"):
        stability.lyapunov_variational(m, s, dev, 7, 50, 0.01, checkpoint=str(ck))
