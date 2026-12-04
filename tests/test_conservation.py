import numpy as np

from nbody_sim.analytics.three_body import EquilateralTriangleSolution
from nbody_sim.simulation import (
    calculate_jacobian_determinant_in_time,
    explicit_euler_integrator,
    total_energy,
)


class TestConservationLaws:

    def test_energy_conservation(self, integrator, integrator_args, init_n_vars):
        m = np.array([1.0, 1.0, 1.0])
        n_vars_truth = EquilateralTriangleSolution().generate_analytical_trajectory(
            m, d=1.0, G=integrator_args["G"], time_steps=integrator_args["time_steps"], dt=integrator_args["dt"])
        n_vars_sim = integrator(init_n_vars(n_vars_truth), m, **integrator_args)

        hamiltonian, _, _ = total_energy(n_vars_sim, m, time_steps=integrator_args["time_steps"],
                                         G=integrator_args["G"])
        drift = np.abs((hamiltonian[-1] - hamiltonian[0]) / hamiltonian[0])
        assert drift < 1e-5, f"Energy not conserved. Drift: {drift:.2e}"

    def test_symplectic_volume_preservation(self, integrator, integrator_args):
        # det of the one-step Jacobian is 1 for both symplectic integrators
        per_step_volumes = calculate_jacobian_determinant_in_time(
            integrator, dt=integrator_args["dt"], n_bodies=2, time_steps=50, G=integrator_args["G"],
            tolerance=integrator_args["tolerance"], force_calculator=integrator_args["force_calculator"])
        drift = abs(np.prod(per_step_volumes) - 1.0)
        assert drift < 0.1, f"phase-space volume changed by {drift:.6f}"

    def test_explicit_euler_volume_divergence(self, integrator_args):
        initial_state = np.array([
            [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
            [[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0]],
        ])
        per_step_volumes = calculate_jacobian_determinant_in_time(
            explicit_euler_integrator, n_bodies=2, dt=0.05, time_steps=100, G=integrator_args["G"],
            tolerance=integrator_args["tolerance"], initial_state=initial_state,
            force_calculator=integrator_args["force_calculator"])
        drift = abs(np.prod(per_step_volumes) - 1.0)
        assert drift > 0.01, f"Explicit Euler preserved volume unexpectedly. Drift: {drift}"

    def test_linear_momentum_conservation(self, integrator, integrator_args):
        m = np.array([10.0, 20.0, 30.0])
        n_vars = np.zeros((3, 2, 3, integrator_args["time_steps"]))
        n_vars[:, 1, :, 0] = np.random.default_rng(0).random((3, 3))
        n_vars = integrator(n_vars, m, **integrator_args)

        p_start = np.sum(n_vars[:, 1, :, 0], axis=0)
        p_end = np.sum(n_vars[:, 1, :, -1], axis=0)
        assert np.allclose(p_start, p_end, atol=1e-10), f"Linear momentum not conserved. {p_start} vs {p_end}"
