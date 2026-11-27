import numpy as np
import pytest

from nbody_sim import scenarios
from nbody_sim.simulation import (
    calculate_jacobian_determinant_in_time,
    explicit_euler_integrator,
    symplectic_euler_integrator,
    velocity_verlet_integrator,
)


def _dets(integrator, name="figure-8", steps=300, dt=0.01, **kw):
    # fixed dt, so the tests do not depend on the run settings in the scenario files
    n_vars, m, args = scenarios.consult_scenario(name)
    return calculate_jacobian_determinant_in_time(
        integrator, len(m), steps, dt, initial_state=n_vars[..., 0], masses=m,
        tolerance=args["tolerance"], force_calculator="vectorized", **kw)


@pytest.mark.parametrize("integrator", [velocity_verlet_integrator, symplectic_euler_integrator])
@pytest.mark.parametrize("name", ["figure-8", "star-3planets-moon", "euler-collinear"])
def test_symplectic_integrators_preserve_volume(integrator, name):
    assert np.abs(np.cumprod(_dets(integrator, name)) - 1).max() < 1e-7


def test_central_much_better_than_forward():
    central = np.abs(np.cumprod(_dets(velocity_verlet_integrator)) - 1).max()
    forward = np.abs(np.cumprod(_dets(velocity_verlet_integrator, perturbation=1e-8, central=False)) - 1).max()
    assert central < forward / 100


def test_result_does_not_depend_on_step_size():
    a = np.cumprod(_dets(explicit_euler_integrator, perturbation=1e-4))
    b = np.cumprod(_dets(explicit_euler_integrator, perturbation=1e-6))
    assert np.allclose(a, b, rtol=1e-7)


def _tidal(q1, q2, m1, m2):
    # d F_1 / d q_2 for F_1 = G m1 m2 (q2 - q1) / r^3, G = 1
    r = q2 - q1
    d = np.linalg.norm(r)
    return m1 * m2 * (np.eye(3) / d**3 - 3 * np.outer(r, r) / d**5)


def test_explicit_euler_matches_analytic_jacobian():
    # explicit euler: q' = q + dt p / m, p' = p + dt F(q)
    # jacobian [[I, dt M^-1], [dt K, I]] with K = dF/dq
    m = np.array([1.0, 0.5])
    q1, q2 = np.array([0.0, 0.0, 0.0]), np.array([0.7, 0.2, -0.1])
    p1, p2 = np.array([0.1, 0.3, 0.0]), np.array([-0.2, 0.1, 0.05])
    dt = 0.05

    T = _tidal(q1, q2, *m)
    K = np.block([[-T, T], [T, -T]])
    Minv = np.diag(np.repeat(1 / m, 3))
    I6 = np.eye(6)
    expected = np.linalg.det(np.block([[I6, dt * Minv], [dt * K, I6]]))

    state = np.stack([np.stack([q1, p1]), np.stack([q2, p2])])
    det = calculate_jacobian_determinant_in_time(
        explicit_euler_integrator, 2, 2, dt, initial_state=state, masses=m, force_calculator="vectorized")
    assert abs(expected - 1) > 1e-4  # explicit euler really changes the volume
    assert det[1] == pytest.approx(expected, rel=1e-10)


def test_explicit_euler_volume_drift_is_detected():
    drift = np.abs(np.cumprod(_dets(explicit_euler_integrator, steps=1000)) - 1).max()
    assert drift > 1e-4
