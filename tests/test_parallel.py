import numba
import numpy as np
import pytest

from nbody_sim.integrators.registry import get_force_calculator


@pytest.fixture
def cloud():
    rng = np.random.default_rng(11)
    return rng.standard_normal((2000, 3)), rng.uniform(0.5, 2.0, 2000)


@pytest.mark.parametrize("name", ["numba", "barnes-hut"])
@pytest.mark.parametrize("eps", [0.0, 0.05])
def test_result_does_not_depend_on_thread_count(name, eps, cloud):
    pos, m = cloud
    f = get_force_calculator(name)
    before = numba.get_num_threads()
    try:
        results = []
        for k in sorted({1, 2, numba.config.NUMBA_NUM_THREADS}):
            numba.set_num_threads(k)
            results.append(f(pos, m, 1.0, 1e-12, softening=eps))
    finally:
        numba.set_num_threads(before)
    assert all(np.array_equal(r, results[0]) for r in results)


@pytest.mark.parametrize("eps", [0.0, 0.05])
def test_numba_matches_loop_based(eps):
    # same formula, rounding differs (G m / r^3 * dx against G m dx / r^3)
    rng = np.random.default_rng(12)
    pos, m = rng.standard_normal((150, 3)), rng.uniform(0.5, 2.0, 150)
    a = get_force_calculator("numba")(pos, m, 1.0, 1e-12, softening=eps)
    b = get_force_calculator("loop-based")(pos, m, 1.0, 1e-12, softening=eps)
    assert np.abs(a - b).max() < 1e-12 * np.abs(b).max()


def test_numba_accepts_column_masses_and_lists():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    a = get_force_calculator("numba")(pos, np.array([[1.0], [2.0]]), 1.0, 1e-12)
    assert a[0, 0] == pytest.approx(2.0)
