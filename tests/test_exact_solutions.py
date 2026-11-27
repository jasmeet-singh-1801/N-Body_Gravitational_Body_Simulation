import numpy as np
import pytest

from nbody_sim import scenarios
from nbody_sim.analytics.three_body import EquilateralTriangleSolution, EulerCollinearSolution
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
        solver = EquilateralTriangleSolution()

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
            pytest.param([1.0, 1.0], [[-1, 0, 0], [1, 0, 1]], [[0, -0.3, 0], [0, 0.3, 0]], id="eccentric-binary"),
            pytest.param([10.0, 0.1], [[0, 0, 0], [4, 0, 0]], [[0, 0, 0], [0, 0.12, 0]], id="star-planet"),
            pytest.param([1.0, 1.0], [[-1, 0, 0], [1, 0, 0]], [[0, -0.70710678, 0], [0, 0.70710678, 0]], id="parabolic"),
            pytest.param([1.0, 1.0], [[-5, 2, 0], [5, -2, 0]], [[0.8, 0, 0], [-0.8, 0, 0]], id="hyperbolic"),
        ],
    )
    def test_two_body_match(self, integrator, integrator_args, position_tol, masses, positions, momenta):
        m = np.array(masses)
        time_steps = integrator_args["time_steps"]

        # the analytic solver writes into its input
        initial = np.zeros((2, 2, 3, time_steps))
        initial[:, 0, :, 0] = positions
        initial[:, 1, :, 0] = momenta

        n_vars_truth = TwoBodySolution().generate_analytical_trajectory(
            time_steps=time_steps,
            dt=integrator_args["dt"],
            vars_=initial.copy(),
            mass=m,
        )

        n_vars_sim = integrator(initial.copy(), m, **integrator_args)

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=0, atol=position_tol)


@pytest.mark.parametrize("name, solver, masses", [
    ("euler-collinear", EulerCollinearSolution(), [10.0, 1.0, 5.0]),
    ("lagrange-triangle", EquilateralTriangleSolution(), [10.0, 2.0, 5.0]),
])
def test_scenario_starts_on_exact_solution(name, solver, masses):
    # both orbits are unstable (deviations grow ~1e8 times per period for euler), so the stored data
    # must be exact to double precision or the bodies leave the orbit within the default run
    n_vars, _, _ = scenarios.consult_scenario(name)
    exact = solver.generate_analytical_trajectory(np.array(masses), 2.0, 1.0, 1, 0.0)
    assert np.allclose(n_vars[..., 0], exact[..., 0], rtol=0, atol=1e-14)
