import numpy as np
from nbody_sim.analytics.three_body import EulerCollinearSolution, EquilaterTriangleSolution, TwoFixedCentersSolution
from nbody_sim.analytics.two_body import TwoBodySolution

class TestExactSolutions:
    
    def test_euler_collinear_match(self, integrator, integrator_args, init_n_vars):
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

        assert np.allclose(pos_sim, pos_truth, rtol=1e-3, atol=1e-3), f"Euler positions drifted. \nTruth: {pos_truth}\nSim: {pos_sim}"

    def test_lagrange_equilateral_match(self, integrator, integrator_args, init_n_vars):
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

        assert np.allclose(pos_sim, pos_truth, rtol=1e-3, atol=1e-3)

    def test_two_body_halley_style_match(self, integrator, integrator_args, init_n_vars):
        m = np.array([1.0, 1.0])
        solver = TwoBodySolution()

        dt = integrator_args["dt"]
        time_steps = integrator_args["time_steps"]
        time_points = np.linspace(0, time_steps * dt, time_steps + 1)

        n_vars_init = np.zeros((len(m), 2, 3, len(time_points)))
        n_vars_init[0, 0, :, 0] = [-1, 0, 0]
        n_vars_init[1, 0, :, 0] = [1, 0, 1]
        n_vars_init[0, 1, :, 0] = [0, -0.3, 0]
        n_vars_init[1, 1, :, 0] = [0, 0.3, 0]

        n_vars_truth = solver.generate_analytical_trajectory(
            time_steps=integrator_args["time_steps"],
            dt=integrator_args["dt"],
            vars_=n_vars_init,
            mass=m
        )

        n_vars_sim = n_vars_init.copy()
        n_vars_sim = integrator(
            n_vars_sim, m, **integrator_args
        )

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=1e-3, atol=1e-3)

    def test_two_body_sun_planet_match(self, integrator, integrator_args, init_n_vars):
        m = np.array([10.0, 0.1])
        solver = TwoBodySolution()

        dt = integrator_args["dt"]
        time_steps = integrator_args["time_steps"]
        time_points = np.linspace(0, time_steps * dt, time_steps + 1)

        n_vars_init = np.zeros((len(m), 2, 3, len(time_points)))
        n_vars_init[0, 0, :, 0] = [0, 0, 0]
        n_vars_init[1, 0, :, 0] = [4, 0, 0]
        n_vars_init[0, 1, :, 0] = [0, 0, 0]
        n_vars_init[1, 1, :, 0] = [0, 0.12, 0]

        n_vars_truth = solver.generate_analytical_trajectory(
            time_steps=integrator_args["time_steps"],
            dt=integrator_args["dt"],
            vars_=n_vars_init,
            mass=m
        )

        n_vars_sim = n_vars_init.copy()
        n_vars_sim = integrator(
            n_vars_sim, m, **integrator_args
        )

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=1e-3, atol=1e-3)

    def test_two_body_parabolic_match(self, integrator, integrator_args, init_n_vars):
        m = np.array([1.0, 1.0])
        solver = TwoBodySolution()

        dt = integrator_args["dt"]
        time_steps = integrator_args["time_steps"]
        time_points = np.linspace(0, time_steps * dt, time_steps + 1)

        n_vars_init = np.zeros((len(m), 2, 3, len(time_points)))
        n_vars_init[0, 0, :, 0] = [-1, 0, 0]
        n_vars_init[1, 0, :, 0] = [1, 0, 0]
        n_vars_init[0, 1, :, 0] = [0, -0.70710678, 0]
        n_vars_init[1, 1, :, 0] = [0, 0.70710678, 0]

        n_vars_truth = solver.generate_analytical_trajectory(
            time_steps=integrator_args["time_steps"],
            dt=integrator_args["dt"],
            vars_=n_vars_init,
            mass=m
        )

        n_vars_sim = n_vars_init.copy()
        n_vars_sim = integrator(
            n_vars_sim, m, **integrator_args
        )

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=1e-3, atol=1e-3)

    def test_two_body_hyperbolic_match(self, integrator, integrator_args, init_n_vars):
        m = np.array([1.0, 1.0])
        solver = TwoBodySolution()

        dt = integrator_args["dt"]
        time_steps = integrator_args["time_steps"]
        time_points = np.linspace(0, time_steps * dt, time_steps + 1)

        n_vars_init = np.zeros((len(m), 2, 3, len(time_points)))
        n_vars_init[0, 0, :, 0] = [-5, 2, 0]
        n_vars_init[1, 0, :, 0] = [5, -2, 0]
        n_vars_init[0, 1, :, 0] = [0.8, 0, 0]
        n_vars_init[1, 1, :, 0] = [-0.8, 0, 0]

        n_vars_truth = solver.generate_analytical_trajectory(
            time_steps=integrator_args["time_steps"],
            dt=integrator_args["dt"],
            vars_=n_vars_init,
            mass=m
        )

        n_vars_sim = n_vars_init.copy()
        n_vars_sim = integrator(
            n_vars_sim, m, **integrator_args
        )

        pos_sim = n_vars_sim[:, 0, :, -1]
        pos_truth = n_vars_truth[:, 0, :, -1]

        assert np.allclose(pos_sim, pos_truth, rtol=1e-3, atol=1e-3)
