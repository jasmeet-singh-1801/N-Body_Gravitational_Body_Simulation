import numpy as np
import pytest

from nbody_sim.integrators.force_calculators import p3m
from nbody_sim.integrators.registry import get_force_calculator

direct = get_force_calculator("vectorized")


def _cloud(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 3)), rng.uniform(0.5, 2.0, n)


def _rel_err(a, ref):
    return np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)


def test_short_range_part_alone_is_newton():
    # cutoff larger than the system and small alpha: the grid part is negligible,
    # so the short-range force (erfc term and gaussian term) must give the full force
    pos, m = _cloud(300)
    a = p3m.calculate_forces(pos, m, 1.0, 1e-12, r_cut=100.0, alpha=0.03)
    assert np.median(_rel_err(a, direct(pos, m, 1.0, 1e-12))) < 1e-6


def test_default_accuracy():
    # measured: median 1e-2 with the automatic 24^3 grid at N = 2000 (it was 2e-1 before the fixes)
    pos, m = _cloud(2000)
    err = _rel_err(p3m.calculate_forces(pos, m, 1.0, 1e-12), direct(pos, m, 1.0, 1e-12))
    assert np.median(err) < 2e-2
    assert np.percentile(err, 99) < 5e-2


def test_finer_grid_is_more_accurate():
    pos, m = _cloud(2000, seed=1)
    ref = direct(pos, m, 1.0, 1e-12)
    coarse = np.median(_rel_err(p3m.calculate_forces(pos, m, 1.0, 1e-12, grid_size=32), ref))
    fine = np.median(_rel_err(p3m.calculate_forces(pos, m, 1.0, 1e-12, grid_size=64), ref))
    assert fine < coarse


def test_two_distant_bodies():
    # 0.5 apart in a large box: mostly the grid part
    pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [10.0, 10.0, 10.0]])
    m = np.array([1.0, 1.0, 1e-12])
    a = p3m.calculate_forces(pos, m, 1.0, 1e-12)
    assert a[0, 0] == pytest.approx(4.0, rel=5e-2)
    assert a[1, 0] == pytest.approx(-4.0, rel=5e-2)


def test_softening_not_supported():
    pos, m = _cloud(10)
    with pytest.raises(NotImplementedError):
        p3m.calculate_forces(pos, m, 1.0, 1e-12, softening=0.1)


def test_grid_grows_with_n():
    sizes = [p3m.auto_grid_size(n) for n in [100, 1000, 10000, 100000, 10**7]]
    assert sizes == sorted(sizes) and sizes[-1] == 128
    assert p3m.auto_grid_size(100000) >= 1.65 * 100000 ** (1 / 3)
