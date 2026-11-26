from itertools import pairwise

import numpy as np
import pytest

from nbody_sim import scenarios
from nbody_sim.integrators.force_calculators import barnes_hut
from nbody_sim.integrators.registry import get_force_calculator, list_available
from nbody_sim.simulation import total_energy, velocity_verlet_integrator

direct = get_force_calculator("vectorized")
bh = barnes_hut.calculate_forces


def _cloud(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 3)), rng.uniform(0.5, 2.0, n)


def _rel_err(a, ref):
    return np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)


@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("leaf_size", [1, 8, 32])
def test_theta_zero_is_direct_summation(eps, leaf_size):
    pos, m = _cloud(300)
    a = bh(pos, m, 1.0, 1e-12, eps, theta=0.0, leaf_size=leaf_size)
    assert np.allclose(a, direct(pos, m, 1.0, 1e-12, softening=eps), rtol=1e-12, atol=1e-14)


def test_error_grows_with_theta():
    pos, m = _cloud(1000, seed=1)
    ref = direct(pos, m, 1.0, 1e-12)
    med = [np.median(_rel_err(bh(pos, m, 1.0, 1e-12, theta=t), ref)) for t in [0.3, 0.5, 0.8, 1.0]]
    assert all(a < b for a, b in pairwise(med))
    assert med[1] < 3e-3  # theta = 0.5


def test_two_bodies_exact_for_any_theta():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0]])
    m = np.array([1.0, 3.0])
    assert np.allclose(bh(pos, m, 1.0, 1e-12, theta=5.0), direct(pos, m, 1.0, 1e-12), rtol=1e-14)


def test_symmetric_configuration_gives_zero_force_on_centre():
    # body at the origin inside a cube of 8 equal masses; even for large theta its own cell is opened
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    pos = np.vstack([[0.0, 0.0, 0.0], corners])
    a = bh(pos, np.ones(9), 1.0, 1e-12, theta=10.0)
    assert np.allclose(a[0], 0.0, atol=1e-14)


def test_coincident_bodies_do_not_break_the_tree():
    pos, m = _cloud(100, seed=2)
    pos[:40] = 0.3  # 40 bodies at one point, more than a leaf holds
    a = bh(pos, m, 1.0, 1e-12, softening=0.05, theta=0.0)
    assert np.all(np.isfinite(a))
    assert np.allclose(a, direct(pos, m, 1.0, 1e-12, softening=0.05), rtol=1e-11, atol=1e-12)


def test_all_bodies_at_one_point():
    a = bh(np.zeros((20, 3)), np.ones(20), 1.0, 1e-12, softening=0.1)
    assert np.array_equal(a, np.zeros((20, 3)))


def test_net_force_and_its_removal():
    # the tree breaks newton's third law: without correction the total force is small but not zero
    pos, m = _cloud(2000, seed=3)
    f = m[:, None] * bh(pos, m, 1.0, 1e-12, theta=0.5, remove_net_force=False)
    assert 1e-12 < np.linalg.norm(f.sum(axis=0)) / np.abs(f).sum() < 1e-3
    g = m[:, None] * bh(pos, m, 1.0, 1e-12, theta=0.5, remove_net_force=True)
    assert np.linalg.norm(g.sum(axis=0)) / np.abs(g).sum() < 1e-14
    # the correction is the same small shift for every body
    shift = g / m[:, None] - f / m[:, None]
    assert np.allclose(shift, shift[0], atol=1e-14)


def test_listed_as_force_calculator():
    assert "barnes-hut" in list_available()["force_calculators"]


def test_galaxy_run_with_barnes_hut():
    n_vars, m, a = scenarios.consult_scenario("disk-galaxy-sparse")
    steps = 300
    out_bh = velocity_verlet_integrator(n_vars[..., :steps].copy(), m, steps, G=1.0, show_progress=False,
                                        force_calculator="barnes-hut", **{**a, "save_every": 1})
    h, _, _ = total_energy(out_bh, m, steps, 1.0, a["softening"])
    assert np.abs(h - h[0]).max() / abs(h[0]) < 1e-3
    out_d = velocity_verlet_integrator(n_vars[..., :steps].copy(), m, steps, G=1.0, show_progress=False,
                                       force_calculator="vectorized", **{**a, "save_every": 1})
    # same physics: positions stay close over 0.6 time units
    assert np.abs(out_bh[:, 0, :, -1] - out_d[:, 0, :, -1]).max() < 1e-2
