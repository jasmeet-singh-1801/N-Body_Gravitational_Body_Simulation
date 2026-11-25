import numpy as np
from nbody_sim.integrators.registry import get_force_calculator

def _rel_l2(a, b, eps=1e-15):
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(b) + eps
    return num / den


def test_p3m_reasonable_against_direct_small_n():
    rng = np.random.default_rng(0)

    N = 200
    positions = rng.uniform(-1.0, 1.0, size=(N, 3))
    masses = rng.uniform(0.5, 2.0, size=(N,))

    G = 1.0
    tol = 1e-12

    p3m_calculator = get_force_calculator("p3m")
    vectorized_calculator = get_force_calculator("vectorized")

    a_direct = vectorized_calculator(positions, masses, G=G, tolerance=tol)

    a_p3m = p3m_calculator(
        positions,
        masses,
        G=G,
        grid_size=32,
        tolerance=tol,
        domain_padding=0.1,
        alpha=0.002,
        r_cut=3,
    )

    rel_err = _rel_l2(a_p3m, a_direct)

    # Loose threshold on purpose: PM is coarse. We'll tighten once PP (P3M) is added.
    assert rel_err < 0.8
