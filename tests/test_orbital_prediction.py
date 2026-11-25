from datetime import datetime, timedelta

import numpy as np
import pytest

from nbody_sim.jpl_data import AU, build_scenario_jpl, fetch_body
from nbody_sim.simulation import symplectic_euler_integrator, velocity_verlet_integrator

# downloads from JPL Horizons
pytestmark = pytest.mark.network

# JPL positions are relative to the Sun, the simulation runs in the centre-of-mass frame,
# so planets are compared relative to the Sun. Tolerances (AU) are about 10x the measured errors.
# Sun + one planet misses the other bodies, e.g. the Moon's pull on Earth (~30000 km in 30 days).
TOL = {
    "earth": {velocity_verlet_integrator: 2e-3, symplectic_euler_integrator: 5e-2},
    "mars": {velocity_verlet_integrator: 2e-4, symplectic_euler_integrator: 5e-2},
    "jupiter": {velocity_verlet_integrator: 2e-3, symplectic_euler_integrator: 1e-2},
    "inner": {velocity_verlet_integrator: 5e-3, symplectic_euler_integrator: 0.3},
}


def error_au(sim_positions, actual_positions, i):
    """Distance in AU between simulated and JPL position of body i, both relative to body 0 (Sun)."""
    sim = sim_positions[i] - sim_positions[0]
    actual = np.asarray(actual_positions[i]) - np.asarray(actual_positions[0])
    return np.linalg.norm(sim - actual) / AU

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
        actual = [fetch_jpl_position(b, end_epoch) for b in ["sun", "earth"]]
        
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
        
        position_error_au = error_au(n_vars_out[:, 0, :, -1], actual, 1)
        assert position_error_au < TOL["earth"][integrator], f"earth error {position_error_au:.2e} AU"
    
    def test_mars_orbit_60_days(self, integrator, integrator_args):
        """Test Mars orbit prediction over 60 days."""
        start_epoch = "2024-02-01T00:00:00"
        n_days = 60
        dt_days = 1.0
        
        end_date = datetime.fromisoformat(start_epoch) + timedelta(days=n_days)
        end_epoch = end_date.strftime("%Y-%m-%dT%H:%M:%S")
        actual = [fetch_jpl_position(b, end_epoch) for b in ["sun", "mars"]]
        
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
        
        position_error_au = error_au(n_vars_out[:, 0, :, -1], actual, 1)
        assert position_error_au < TOL["mars"][integrator], f"mars error {position_error_au:.2e} AU"
    
    def test_jupiter_orbit_180_days(self, integrator, integrator_args):
        """Test Jupiter orbit over 180 days."""
        start_epoch = "2024-01-01T00:00:00"
        n_days = 180
        dt_days = 1.0
        
        end_date = datetime.fromisoformat(start_epoch) + timedelta(days=n_days)
        end_epoch = end_date.strftime("%Y-%m-%dT%H:%M:%S")
        actual = [fetch_jpl_position(b, end_epoch) for b in ["sun", "jupiter"]]
        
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
        
        position_error_au = error_au(n_vars_out[:, 0, :, -1], actual, 1)
        assert position_error_au < TOL["jupiter"][integrator], f"jupiter error {position_error_au:.2e} AU"
    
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
        tol = TOL["inner"][integrator]
        
        # Check each planet (skip sun at index 0)
        for i, body in enumerate(bodies[1:], start=1):
            error_au_i = error_au(simulated_positions, actual_positions, i)
            
            # Allow larger errors for multi-body (gravitational perturbations)
            assert error_au_i < tol, f"{body} error {error_au_i:.2e} AU"