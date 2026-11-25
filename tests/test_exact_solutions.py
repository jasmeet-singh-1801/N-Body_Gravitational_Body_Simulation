import numpy as np
import pytest

from nbody_sim.analytics.three_body import EquilaterTriangleSolution, EulerCollinearSolution
from nbody_sim.analytics.two_body import TwoBodySolution


class TestExactSolutions:

    def test_euler_collinear_match(self, integrator, integrator_args, init_n_vars, position_tol):
        m = np.array([10.0, 1.0, 5.0])
        solver = EulerCollinearSolution()

        n_vars_truth = solver.generate_analytical_trajectory(
            m, R=2.0, G=integrator_args["G"],
            time_steps=integrator_args["time_steps"],
            dt=integrator_args["dt"]
        )

        n_vars_sim = init_n_vars(n_vars_truth)
        n_vars_sim = integrator(
            n_vars_sim, m, **integrator_args
        )

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=0, atol=position_tol), f"Euler positions drifted. \nTruth: {pos_truth}\nSim: {pos_sim}"

    def test_lagrange_equilateral_match(self, integrator, integrator_args, init_n_vars, position_tol):
        m = np.array([1.0, 1.0, 1.0])
        solver = EquilaterTriangleSolution()

        n_vars_truth = solver.generate_analytical_trajectory(
            m, d=1.0, G=integrator_args["G"],
            time_steps=integrator_args["time_steps"],
            dt=integrator_args["dt"]
        )

        n_vars_sim = init_n_vars(n_vars_truth)
        n_vars_sim = integrator(
            n_vars_sim, m, **integrator_args
        )

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=0, atol=position_tol)

    @pytest.mark.parametrize(
        "masses, positions, momenta",
        [
            pytest.param([1.0, 1.0], [[-1, 0, 0], [1, 0, 1]], [[0, -0.3, 0], [0, 0.3, 0]], id="halley-style"),
            pytest.param([10.0, 0.1], [[0, 0, 0], [4, 0, 0]], [[0, 0, 0], [0, 0.12, 0]], id="sun-planet"),
            pytest.param([1.0, 1.0], [[-1, 0, 0], [1, 0, 0]], [[0, -0.70710678, 0], [0, 0.70710678, 0]], id="parabolic"),
            pytest.param([1.0, 1.0], [[-5, 2, 0], [5, -2, 0]], [[0.8, 0, 0], [-0.8, 0, 0]], id="hyperbolic"),
        ],
    )
    def test_two_body_match(self, integrator, integrator_args, position_tol, masses, positions, momenta):
        m = np.array(masses)
        time_steps = integrator_args["time_steps"]

        # TwoBodySolution fills time_steps + 1 columns (t = 0 ... time_steps * dt),
        # and it writes into the array it is given, so it gets its own copy.
        initial = np.zeros((2, 2, 3, time_steps + 1))
        initial[:, 0, :, 0] = positions
        initial[:, 1, :, 0] = momenta

        n_vars_truth = TwoBodySolution().generate_analytical_trajectory(
            time_steps=time_steps,
            dt=integrator_args["dt"],
            vars_=initial.copy(),
            mass=m,
        )

        sim_args = {**integrator_args, "time_steps": time_steps + 1}
        n_vars_sim = integrator(initial.copy(), m, **sim_args)

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=0, atol=position_tol)
