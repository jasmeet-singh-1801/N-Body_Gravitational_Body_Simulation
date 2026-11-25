import numpy as np
from datetime import datetime, timedelta
from nbody_sim.jpl_data import fetch_body, build_scenario_jpl, AU

def fetch_jpl_position(body_name, epoch_iso):
    """Helper to fetch position of a body at a given time."""
    _, pos, _ = fetch_body(body_name, epoch_iso)
    return pos


def run_jpl_simulation(integrator, bodies, start_epoch, n_days, dt_days, integrator_args):
    """
    Run n-body simulation with JPL initial conditions.
    """
    scenario = build_scenario_jpl(bodies, start_epoch, scenario_name="test")
    data = scenario["test" + '_' + start_epoch.replace("-", "")]

    n_bodies = data["number_of_bodies"]
    masses = np.array(data["masses"])
    length_scale = data["length_scale"]
    mass_scale = data["mass_scale"]

    time_steps = int(n_days / dt_days) + 1
    n_vars = np.zeros((n_bodies, 2, 3, time_steps))

    for i in range(n_bodies):
        n_vars[i, 0, :, 0] = data["initial_positions"][i]
        n_vars[i, 1, :, 0] = data["initial_momenta"][i]

    dt_nd = data["integrator_args"]["dt"]
    tolerance_nd = integrator_args["tolerance"] / length_scale

    n_vars_out = integrator(
        n_vars,
        masses,
        time_steps=time_steps,
        dt=dt_nd,
        G=1.0,
        tolerance=tolerance_nd,
        show_progress=False,
        force_calculator=integrator_args["force_calculator"]
    )

    n_vars_out[:, 0, :, :] *= length_scale

    return n_vars_out, masses * mass_scale


class TestOrbitalPrediction:
    def test_earth_orbit_30_days(self, integrator, integrator_args):
        """Test Earth orbit prediction over 30 days."""
        start_epoch = "2024-02-01T00:00:00"
        n_days = 30
        dt_days = 1.0
        
        # Get actual final position from JPL
        end_date = datetime.fromisoformat(start_epoch) + timedelta(days=n_days)
        end_epoch = end_date.strftime("%Y-%m-%dT%H:%M:%S")
        actual_final_pos = fetch_jpl_position("earth", end_epoch)
        
        # Run simulation
        bodies = ["sun", "earth"]
        jpl_args = {
            "tolerance": 1e6,
            "time_steps": int(n_days / dt_days) + 1,
            "force_calculator": integrator_args["force_calculator"]
        }
        
        n_vars_out, _ = run_jpl_simulation(
            integrator, bodies, start_epoch, n_days, dt_days, jpl_args
        )
        
        earth_sim_pos = n_vars_out[1, 0, :, -1]  # Earth is index 1
        
        # Calculate position error
        position_error = np.linalg.norm(earth_sim_pos - actual_final_pos)
        position_error_au = position_error / AU
        
        # Earth should be within ~0.01 AU (~1.5 million km) after 30 days
        assert position_error_au < 0.01, \
            f"Earth position error too large: {position_error_au:.6f} AU ({position_error/1e6:.1f} km)"
    
    def test_mars_orbit_60_days(self, integrator, integrator_args):
        """Test Mars orbit prediction over 60 days."""
        start_epoch = "2024-02-01T00:00:00"
        n_days = 60
        dt_days = 1.0
        
        end_date = datetime.fromisoformat(start_epoch) + timedelta(days=n_days)
        end_epoch = end_date.strftime("%Y-%m-%dT%H:%M:%S")
        actual_final_pos = fetch_jpl_position("mars", end_epoch)
        
        # Run simulation
        bodies = ["sun", "mars"]
        jpl_args = {
            "tolerance": 1e6,
            "time_steps": int(n_days / dt_days) + 1,
            "force_calculator": integrator_args["force_calculator"]
        }
        
        n_vars_out, _ = run_jpl_simulation(
            integrator, bodies, start_epoch, n_days, dt_days, jpl_args
        )
        
        mars_sim_pos = n_vars_out[1, 0, :, -1]
        
        position_error = np.linalg.norm(mars_sim_pos - actual_final_pos)
        position_error_au = position_error / AU
        
        # Mars orbits more slowly, should be fairly accurate
        assert position_error_au < 0.02, \
            f"Mars position error too large: {position_error_au:.6f} AU ({position_error/1e6:.1f} km)"
    
    def test_jupiter_orbit_180_days(self, integrator, integrator_args):
        """Test Jupiter orbit over 180 days."""
        start_epoch = "2024-01-01T00:00:00"
        n_days = 180
        dt_days = 1.0
        
        end_date = datetime.fromisoformat(start_epoch) + timedelta(days=n_days)
        end_epoch = end_date.strftime("%Y-%m-%dT%H:%M:%S")
        actual_final_pos = fetch_jpl_position("jupiter", end_epoch)
        
        # Run simulation
        bodies = ["sun", "jupiter"]
        jpl_args = {
            "tolerance": 1e6,
            "time_steps": int(n_days / dt_days) + 1,
            "force_calculator": integrator_args["force_calculator"]
        }
        
        n_vars_out, _ = run_jpl_simulation(
            integrator, bodies, start_epoch, n_days, dt_days, jpl_args
        )
        
        jupiter_sim_pos = n_vars_out[1, 0, :, -1]
        
        position_error = np.linalg.norm(jupiter_sim_pos - actual_final_pos)
        position_error_au = position_error / AU
        
        # Jupiter is farther out, allow larger error
        assert position_error_au < 0.15, \
            f"Jupiter position error too large: {position_error_au:.6f} AU ({position_error/1e6:.1f} km)"
    
    def test_inner_solar_system_30_days(self, integrator, integrator_args):
        """Test multi-body inner solar system over 30 days."""
        start_epoch = "2024-02-01T00:00:00"
        n_days = 30
        dt_days = 1.0
        
        bodies = ["sun", "mercury", "venus", "earth", "mars"]
        
        # Get actual final positions
        end_date = datetime.fromisoformat(start_epoch) + timedelta(days=n_days)
        end_epoch = end_date.strftime("%Y-%m-%dT%H:%M:%S")
        
        actual_positions = []
        for body in bodies:
            pos = fetch_jpl_position(body, end_epoch)
            actual_positions.append(pos)
        actual_positions = np.array(actual_positions)
        
        # Run simulation
        jpl_args = {
            "tolerance": 1e6,
            "time_steps": int(n_days / dt_days) + 1,
            "force_calculator": integrator_args["force_calculator"]
        }
        
        n_vars_out, _ = run_jpl_simulation(
            integrator, bodies, start_epoch, n_days, dt_days, jpl_args
        )
        
        simulated_positions = n_vars_out[:, 0, :, -1]
        
        # Check each planet (skip sun at index 0)
        for i, body in enumerate(bodies[1:], start=1):
            error = np.linalg.norm(simulated_positions[i] - actual_positions[i])
            error_au = error / AU
            
            # Allow larger errors for multi-body (gravitational perturbations)
            assert error_au < 0.05, \
                f"{body} position error too large: {error_au:.6f} AU ({error/1e6:.1f} km)"