import numpy as np

from nbody_sim.integrators.core import VelocityVerlet
from nbody_sim.integrators.force_calculators import vectorized


def _counting_kernel():
    calls = []

    def kernel(pos, masses, **kw):
        calls.append(1)
        return vectorized.calculate_forces(pos, masses, **kw)

    return kernel, calls


def _state(steps, seed=0):
    rng = np.random.default_rng(seed)
    n_vars = np.zeros((4, 2, 3, steps))
    n_vars[:, 0, :, 0] = rng.standard_normal((4, 3))
    n_vars[:, 1, :, 0] = 0.1 * rng.standard_normal((4, 3))
    return n_vars


def test_verlet_one_force_call_per_step():
    kernel, calls = _counting_kernel()
    vv = VelocityVerlet().set_force_calculator(kernel)
    vv.run(_state(101), np.ones(4), 101, 1e-3, show_progress=False, G=1.0, tolerance=1e-12)
    assert len(calls) == 101  # one at t=0, then one per step


def test_verlet_cache_not_reused_between_runs():
    kernel, _ = _counting_kernel()
    vv = VelocityVerlet().set_force_calculator(kernel)
    m = np.ones(4)
    kw = {"show_progress": False, "G": 1.0, "tolerance": 1e-12}
    vv.run(_state(50, seed=1), m, 50, 1e-3, **kw)
    second = vv.run(_state(50, seed=2), m, 50, 1e-3, **kw)
    fresh = VelocityVerlet().set_force_calculator(kernel).run(_state(50, seed=2), m, 50, 1e-3, **kw)
    assert np.array_equal(second, fresh)
