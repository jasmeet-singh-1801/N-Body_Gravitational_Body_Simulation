import numpy as np
import pytest

from nbody_sim import animation, scenarios
from nbody_sim.analytics import TwoFixedCentersSolution
from nbody_sim.integrators.core import VelocityVerlet
from nbody_sim.integrators.force_calculators import vectorized
from nbody_sim.simulation import (
    calculate_jacobian_determinant_in_time,
    explicit_euler_integrator,
    symplectic_euler_integrator,
    total_energy,
    velocity_verlet_integrator,
)

M = np.array([10.0, 10.0, 1.0])


def _two_centres(dt, t_end, integrator=velocity_verlet_integrator):
    # tilted orbit around both centres at x = -1, 1; stays at least 0.6 away from them
    steps = round(t_end / dt) + 1
    n_vars = np.zeros((3, 2, 3, steps))
    n_vars[:, 0, :, 0] = [[-1, 0, 0], [1, 0, 0], [3, 0, 0]]
    n_vars[2, 1, :, 0] = [0, 2.4, 0.8]
    return integrator(n_vars, M, steps, dt=dt, G=1.0, tolerance=1e-12, show_progress=False,
                      force_calculator="vectorized", frozen_bodies=[0, 1])


def _errors(out, dt):
    h, _, _ = total_energy(out, M, out.shape[-1])
    euler = np.array([TwoFixedCentersSolution().calculate_euler_integral(out, M, 1.0, 1.0, k)
                      for k in range(out.shape[-1])])
    return np.abs(h - h[0]).max() / abs(h[0]), np.abs(euler - euler[0]).max() / abs(euler[0])


@pytest.mark.parametrize("integrator", [velocity_verlet_integrator, symplectic_euler_integrator,
                                        explicit_euler_integrator])
def test_frozen_bodies_keep_their_state(integrator):
    out = _two_centres(0.01, 2.0, integrator)
    assert np.array_equal(out[:2], np.repeat(out[:2, ..., :1], out.shape[-1], axis=-1))
    assert np.ptp(out[2, 0], axis=1).max() > 1.0  # the free body moves


def test_energy_and_euler_integral_converge_second_order():
    e1, i1 = _errors(_two_centres(0.01, 10.0), 0.01)
    e2, i2 = _errors(_two_centres(0.005, 10.0), 0.005)
    assert e1 < 1e-3 and i1 < 1e-3
    assert e1 / e2 == pytest.approx(4, rel=0.15)
    assert i1 / i2 == pytest.approx(4, rel=0.15)


def test_single_fixed_centre_gives_kepler_period():
    # circular orbit around a fixed mass: period 2 pi sqrt(r^3 / (G M)), not G (M + m)
    m = np.array([4.0, 1.0])
    period = 2 * np.pi / np.sqrt(4.0)
    dt = period / 2000
    n_vars = np.zeros((2, 2, 3, 2001))
    n_vars[1, 0, 0, 0] = 1.0
    n_vars[1, 1, 1, 0] = 2.0  # v = sqrt(G M / r)
    out = velocity_verlet_integrator(n_vars, m, 2001, dt=dt, G=1.0, tolerance=1e-12,
                                     show_progress=False, force_calculator="vectorized", frozen_bodies=[0])
    assert np.allclose(out[1, 0, :, -1], [1.0, 0.0, 0.0], atol=1e-4)  # verlet phase error ~2e-5


def test_scenario_file_uses_frozen_bodies():
    n_vars, m, args = scenarios.consult_scenario("two-fixed-centres")
    assert args["frozen_bodies"] == [0, 1]
    out = velocity_verlet_integrator(n_vars[..., :1000].copy(), m, 1000, show_progress=False,
                                     G=1.0, force_calculator="vectorized", **args)
    e, i = _errors(out, args["dt"])
    assert e < 1e-3 and i < 1e-3


def test_phase_space_volume_with_frozen_bodies():
    n_vars, m, args = scenarios.consult_scenario("two-fixed-centres")
    det = calculate_jacobian_determinant_in_time(
        velocity_verlet_integrator, 3, 200, args["dt"], initial_state=n_vars[..., 0], masses=m,
        force_calculator="vectorized", frozen_bodies=[0, 1])
    assert np.abs(np.cumprod(det) - 1).max() < 1e-6


def test_verlet_still_one_force_call_per_step():
    calls = []

    def kernel(pos, masses, **kw):
        calls.append(1)
        return vectorized.calculate_forces(pos, masses, **kw)

    n_vars = np.zeros((3, 2, 3, 101))
    n_vars[:, 0, :, 0] = [[-1, 0, 0], [1, 0, 0], [3, 0, 0]]
    n_vars[2, 1, :, 0] = [0, 2.4, 0.8]
    VelocityVerlet().set_force_calculator(kernel).run(
        n_vars, M, 101, 0.01, show_progress=False, frozen_bodies=[0, 1], G=1.0, tolerance=1e-12)
    assert len(calls) == 101


def test_animation_frame_keeps_fixed_centres_still():
    out = _two_centres(0.01, 2.0)
    q = animation.com_positions(out, M)
    assert np.ptp(q[:2], axis=2).max() == 0.0
