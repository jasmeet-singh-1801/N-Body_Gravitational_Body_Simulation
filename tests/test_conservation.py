import numpy as np
from nbody_sim.simulation import calculate_jacobian_determinant_in_time, explicit_euler_integrator, total_energy, velocity_verlet_integrator
from nbody_sim.analytics.three_body import EquilaterTriangleSolution

class TestConservationLaws:
    
    def test_energy_conservation(self, integrator, integrator_args, init_n_vars):
        """
        The Total Hamiltonian (Kinetic + Potential) should be constant.
        """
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

        hamiltonian, _, _ = total_energy(
            n_vars_sim, m, 
            time_steps=integrator_args["time_steps"], 
            G=integrator_args["G"]
        )

        drift = np.abs((hamiltonian[-1] - hamiltonian[0]) / hamiltonian[0])
        assert drift < 1e-5, f"Energy not conserved. Drift: {drift:.2e}"

    def test_symplectic_volume_preservation(self, integrator, integrator_args):
        """
        Velocity Verlet should preserve phase space volume (Det(J) = 1).
        """
        per_step_volumes = calculate_jacobian_determinant_in_time(
            integrator, dt=integrator_args["dt"], n_bodies=2, time_steps=50, G=integrator_args["G"], tolerance=integrator_args["tolerance"], force_calculator=integrator_args["force_calculator"]
        )
        
        cumulative_volumes = np.cumprod(per_step_volumes)
    
        final_vol = cumulative_volumes[-1]
        drift = abs(final_vol - 1.0)
        assert drift < 0.1, f"Symplectic integrator phase space volume changed. Final: {final_vol:.6f}, Drift: {drift:.6f}"

    def test_explicit_euler_volume_divergence(self, integrator_args):
        """
        Explicit Euler shouldn't preserve volume.
        """
        initial_state = np.array([
            [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
            [[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0]],
        ])

        per_step_volumes = calculate_jacobian_determinant_in_time(
            explicit_euler_integrator, n_bodies=2, dt=0.05, time_steps=100, G=integrator_args["G"], tolerance=integrator_args["tolerance"], initial_state=initial_state, force_calculator=integrator_args["force_calculator"],
        )
        
        cumulative_volumes = np.cumprod(per_step_volumes)
        final_vol = cumulative_volumes[-1]
        drift = abs(final_vol - 1.0)
    
        assert drift > 0.01, f"Explicit Euler preserved volume unexpectedly. Drift: {drift}"

    def test_linear_momentum_conservation(self, integrator, integrator_args):
        """
        The Center of Mass velocity should remain zero (or constant).
        """
        m = np.array([10.0, 20.0, 30.0]) # Arbitrary masses
        n_bodies = 3
        n_vars = np.zeros((n_bodies, 2, 3, integrator_args["time_steps"]))
        
        n_vars[:, 1, :, 0] = np.random.rand(n_bodies, 3)
        
        n_vars = integrator(
            n_vars, m, **integrator_args
        )
        
        p_start = np.sum(n_vars[:, 1, :, 0], axis=0)
        p_end = np.sum(n_vars[:, 1, :, -1], axis=0)
        
        assert np.allclose(p_start, p_end, atol=1e-10), f"Linear Momentum not conserved. {p_start} vs {p_end}"