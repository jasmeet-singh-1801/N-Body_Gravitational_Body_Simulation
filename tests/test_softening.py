import numpy as np
import pytest

from nbody_sim.integrators.registry import get_force_calculator
from nbody_sim.simulation import (
    calculate_jacobian_determinant_in_time,
    propagate_state,
    total_energy,
    velocity_verlet_integrator,
)
from nbody_sim.utils import save_results_npz

DIRECT = ["vectorized", "loop-based", "numba"]


def _pair_accel(name, r, eps, m2=1.0, tol=1e-12):
    pos = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
    return get_force_calculator(name)(pos, np.array([1.0, m2]), G=1.0, tolerance=tol, softening=eps)


def _run(n_vars, m, dt, eps):
    steps = n_vars.shape[-1]
    return velocity_verlet_integrator(n_vars, m, steps, dt=dt, G=1.0, tolerance=1e-12,
                                      show_progress=False, force_calculator="vectorized", softening=eps)


def _rel_energy_error(out, m, eps):
    h, _, _ = total_energy(out, m, out.shape[-1], G=1.0, softening=eps)
    return np.abs(h - h[0]) / abs(h[0])


# --- force kernel ---

@pytest.mark.parametrize("name", DIRECT)
@pytest.mark.parametrize("r, eps", [(0.5, 0.3), (1e-3, 0.3), (50.0, 0.3), (1.0, 1e-6)])
def test_pair_force_matches_formula(name, r, eps):
    a = _pair_accel(name, r, eps, m2=2.0)
    assert a[0, 0] == pytest.approx(2.0 * r / (r**2 + eps**2) ** 1.5, rel=1e-12)
    assert a[1, 0] == pytest.approx(-a[0, 0] / 2.0, rel=1e-12)
    assert np.allclose(a[:, 1:], 0.0)


@pytest.mark.parametrize("name", DIRECT)
def test_zero_softening_is_unchanged(name):
    rng = np.random.default_rng(1)
    pos, m = rng.standard_normal((20, 3)), rng.uniform(0.5, 2.0, 20)
    calc = get_force_calculator(name)
    assert np.array_equal(calc(pos, m, 1.0, 1e-12), calc(pos, m, 1.0, 1e-12, softening=0.0))


def test_direct_calculators_agree():
    rng = np.random.default_rng(2)
    pos, m = rng.standard_normal((30, 3)), rng.uniform(0.5, 2.0, 30)
    ref = get_force_calculator("vectorized")(pos, m, 1.0, 1e-12, softening=0.1)
    for name in DIRECT[1:]:
        assert np.allclose(get_force_calculator(name)(pos, m, 1.0, 1e-12, softening=0.1), ref, rtol=1e-12)


def test_integer_softening_works():
    for name in DIRECT:
        assert _pair_accel(name, 0.5, 1)[0, 0] == _pair_accel(name, 0.5, 1.0)[0, 0]


def test_tends_to_newton_as_eps_goes_to_zero():
    # a_soft / a_newton = (1 + eps^2/r^2)^(-3/2) ~ 1 - 1.5 eps^2 at r = 1
    for eps in [1e-1, 1e-2, 1e-3]:
        assert 1.0 - _pair_accel("vectorized", 1.0, eps)[0, 0] == pytest.approx(1.5 * eps**2, rel=0.02)


def test_force_is_bounded_with_peak_at_eps_over_sqrt2():
    eps = 0.2
    r = np.linspace(1e-4, 1.0, 2001)
    a = np.array([_pair_accel("vectorized", x, eps)[0, 0] for x in r])
    assert r[np.argmax(a)] == pytest.approx(eps / np.sqrt(2), abs=1e-3)
    assert a.max() == pytest.approx(2 / (3 * np.sqrt(3)) / eps**2, rel=1e-5)


def test_harmonic_core_for_small_r():
    # for r << eps the force is linear in r: a = G m r / eps^3
    eps = 1.0
    for r in [1e-4, 1e-6]:
        assert _pair_accel("vectorized", r, eps)[0, 0] == pytest.approx(r / eps**3, rel=1e-6)


@pytest.mark.parametrize("name", DIRECT)
def test_coincident_bodies_stay_finite(name):
    pos = np.zeros((2, 3))
    m = np.ones(2)
    a = get_force_calculator(name)(pos, m, 1.0, 1e-12, softening=0.1)
    assert np.array_equal(a, np.zeros((2, 3)))
    n_vars = np.zeros((2, 2, 3, 1))
    _, _, p = total_energy(n_vars, m, 1, G=1.0, softening=0.1)
    assert p[0] == pytest.approx(-1.0 / 0.1)


@pytest.mark.parametrize("name", DIRECT)
def test_huge_softening_gives_zero_force(name):
    with np.errstate(over="ignore"):
        a = _pair_accel(name, 1.0, 1e160)
    assert np.all(np.isfinite(a)) and np.all(a == 0.0)


@pytest.mark.parametrize("scale", [1e-90, 1e-6, 1.0, 1e6, 1e90])
def test_scale_invariance(scale):
    # positions and eps scaled by L -> accelerations scale by 1/L^2.
    # beyond ~1e+-100 dist**3 leaves the float range (also without softening)
    a = _pair_accel("vectorized", scale, 0.5 * scale, tol=1e-300)
    assert a[0, 0] * scale**2 == pytest.approx(1.25**-1.5, rel=1e-12)


def test_momentum_and_symmetry():
    rng = np.random.default_rng(4)
    pos, m = rng.standard_normal((40, 3)), rng.uniform(0.5, 2.0, 40)
    calc = get_force_calculator("vectorized")
    a = calc(pos, m, 1.0, 1e-12, softening=0.3)
    # newton's third law: no net force
    assert np.allclose((m[:, None] * a).sum(axis=0), 0.0, atol=1e-12)
    # translation invariant, rotation equivariant
    assert np.allclose(calc(pos + 7.0, m, 1.0, 1e-12, softening=0.3), a, atol=1e-12)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    assert np.allclose(calc(pos @ q.T, m, 1.0, 1e-12, softening=0.3), a @ q.T, atol=1e-12)


def test_p3m_rejects_softening():
    pos, m = np.random.default_rng(3).standard_normal((10, 3)), np.ones(10)
    with pytest.raises(NotImplementedError):
        get_force_calculator("p3m")(pos, m, 1.0, 1e-12, softening=0.1)


@pytest.mark.parametrize("eps", [-0.1, np.nan, np.inf])
def test_invalid_softening_rejected(eps):
    with pytest.raises(ValueError):
        _run(np.zeros((2, 2, 3, 3)), np.ones(2), 1e-3, eps)


# --- dynamics ---

def _head_on(eps, dt, t_end=4.0):
    # two unit masses released from rest at x = -1, 1
    n_vars = np.zeros((2, 2, 3, int(t_end / dt) + 1))
    n_vars[:, 0, 0, 0] = [-1.0, 1.0]
    m = np.ones(2)
    out = _run(n_vars, m, dt, eps)
    return out, _rel_energy_error(out, m, eps)


def test_softened_head_on_collision():
    out, err = _head_on(0.1, 1e-3)
    _, err_half = _head_on(0.1, 5e-4)
    assert np.abs(out[1, 0, 0] - out[0, 0, 0]).min() < 0.05  # they pass through each other
    assert abs(out[0, 0, 0, -1]) < 1.0  # and stay bound
    assert err[-1] < 1e-6  # error during the pass is temporary
    assert err.max() / err_half.max() == pytest.approx(4, rel=0.1)  # 2nd order


def test_unsoftened_head_on_collision_breaks_energy():
    out, err = _head_on(0.0, 1e-3)
    assert err[-1] > 1.0
    assert abs(out[0, 0, 0, -1]) > 10.0  # flung apart


def test_time_step_limit():
    # core crossing time t_eps = sqrt(eps^3 / (G M)); dt has to resolve it
    eps = 0.1
    t_eps = np.sqrt(eps**3 / 2.0)
    _, ok = _head_on(eps, 0.1 * t_eps, t_end=3.0)
    _, broken = _head_on(eps, 1.0 * t_eps, t_end=3.0)
    assert ok.max() < 0.05
    assert broken.max() > 1.0


def test_large_softening_gives_harmonic_oscillation():
    # eps >> separation: relative motion is harmonic with period 2 pi sqrt(eps^3 / (G M))
    eps = 10.0
    period = 2 * np.pi * np.sqrt(eps**3 / 2.0)
    n_vars = np.zeros((2, 2, 3, 4001))
    n_vars[:, 0, 0, 0] = [-0.01, 0.01]
    out = _run(n_vars, np.ones(2), period / 2000, eps)
    x = out[1, 0, 0]
    assert x[1000] == pytest.approx(-0.01, rel=1e-6)  # half period
    assert x[2000] == pytest.approx(0.01, rel=1e-6)
    assert x[4000] == pytest.approx(0.01, rel=1e-6)


def test_time_reversible():
    out, _ = _head_on(0.1, 1e-3, t_end=1.0)
    back = np.zeros_like(out)
    back[:, 0, :, 0] = out[:, 0, :, -1]
    back[:, 1, :, 0] = -out[:, 1, :, -1]
    back = _run(back, np.ones(2), 1e-3, 0.1)
    assert np.allclose(back[:, 0, :, -1], out[:, 0, :, 0], atol=1e-9)


def test_cold_collapse_many_bodies():
    rng = np.random.default_rng(0)
    n = 64
    m = np.full(n, 1.0 / n)
    n_vars = np.zeros((n, 2, 3, 1001))
    n_vars[:, 0, :, 0] = rng.uniform(-1.0, 1.0, (n, 3))
    out = _run(n_vars, m, 1e-3, 0.05)
    assert np.all(np.isfinite(out))
    assert _rel_energy_error(out, m, 0.05).max() < 1e-3
    assert np.abs(out[:, 1].sum(axis=0)).max() < 1e-12


def test_phase_space_volume_preserved():
    # the softened flow is still hamiltonian, so liouville holds
    init = np.zeros((2, 2, 3))
    init[:, 0, 0] = [-0.1, 0.1]
    init[:, 1, 1] = [0.2, -0.2]
    det = calculate_jacobian_determinant_in_time(
        velocity_verlet_integrator, n_bodies=2, time_steps=50, dt=1e-3, initial_state=init,
        masses=np.ones(2), force_calculator="vectorized", softening=0.1)
    assert np.allclose(det, 1.0, atol=1e-4)


# --- plumbing ---

def test_propagate_state_uses_softening():
    n_vars = np.zeros((2, 2, 3, 500))
    n_vars[:, 0, 0, 0] = [-0.05, 0.05]
    m = np.ones(2)
    res = propagate_state(n_vars, m, dt=1e-3, G=1.0, tolerance=1e-12, force_calculator="vectorized",
                          save_results=False, skip_jacobian=True, softening=0.2)
    expected = _run(n_vars.copy(), m, 1e-3, 0.2)
    assert np.array_equal(res["n_vars"], expected)
    h, _, _ = total_energy(expected, m, 500, G=1.0, softening=0.2)
    assert np.array_equal(res["hamiltonian"], h)


def test_softening_saved_in_npz(tmp_path):
    save_results_npz(out_dir=tmp_path, run_scenario="s", integrator="i", force_calculator="f",
                     dt=0.1, G=1.0, tolerance=1e-12, softening=0.25,
                     n_mass=np.ones(2), n_vars=np.zeros((2, 2, 3, 2)))
    data = np.load(next((tmp_path / "results").glob("*.npz")))
    assert float(data["softening"]) == 0.25
