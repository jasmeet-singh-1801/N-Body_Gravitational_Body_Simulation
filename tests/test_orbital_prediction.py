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


def predict(integrator, bodies, start_epoch, n_days, force_calculator):
    """Simulated and JPL positions (m) of all bodies after n_days, with steps of one day."""
    (data,) = build_scenario_jpl(bodies, start_epoch, scenario_name="test").values()
    steps = n_days + 1
    n_vars = np.zeros((len(bodies), 2, 3, steps))
    n_vars[:, 0, :, 0] = data["initial_positions"]
    n_vars[:, 1, :, 0] = data["initial_momenta"]
    out = integrator(n_vars, np.array(data["masses"]), time_steps=steps, dt=data["integrator_args"]["dt"], G=1.0,
                     tolerance=1e6 / data["length_scale"], show_progress=False, force_calculator=force_calculator)

    end = (datetime.fromisoformat(start_epoch) + timedelta(days=n_days)).strftime("%Y-%m-%dT%H:%M:%S")
    actual = np.array([fetch_body(b, end)[1] for b in bodies])
    return out[:, 0, :, -1] * data["length_scale"], actual


def error_au(simulated, actual, i):
    """Distance in AU between simulated and JPL position of body i, both relative to body 0 (Sun)."""
    return np.linalg.norm((simulated[i] - simulated[0]) - (actual[i] - actual[0])) / AU


@pytest.mark.parametrize("planet, start_epoch, n_days", [
    ("earth", "2024-02-01T00:00:00", 30),
    ("mars", "2024-02-01T00:00:00", 60),
    ("jupiter", "2024-01-01T00:00:00", 180),
])
def test_single_planet_orbit(integrator, integrator_args, planet, start_epoch, n_days):
    simulated, actual = predict(integrator, ["sun", planet], start_epoch, n_days,
                                integrator_args["force_calculator"])
    error = error_au(simulated, actual, 1)
    assert error < TOL[planet][integrator], f"{planet} error {error:.2e} AU"


def test_inner_solar_system_30_days(integrator, integrator_args):
    bodies = ["sun", "mercury", "venus", "earth", "mars"]
    simulated, actual = predict(integrator, bodies, "2024-02-01T00:00:00", 30, integrator_args["force_calculator"])
    for i, body in enumerate(bodies[1:], start=1):
        error = error_au(simulated, actual, i)
        assert error < TOL["inner"][integrator], f"{body} error {error:.2e} AU"
