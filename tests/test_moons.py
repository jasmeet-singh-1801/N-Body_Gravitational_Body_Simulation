import numpy as np
import pytest

from nbody_sim import config, scenarios
from nbody_sim.jpl_data import MOON_OF
from nbody_sim.simulation import velocity_verlet_integrator

SCENARIO = "solar-system-moons-2024-02-01"
# observed sidereal periods in days; moons far enough out that the planet's flattening (left out) is below 0.1%
OBSERVED = {"europa": 3.5512, "ganymede": 7.1546, "callisto": 16.689, "rhea": 4.5175, "titan": 15.945}


@pytest.fixture(scope="module")
def run():
    n_vars, m, args = scenarios.consult_scenario(SCENARIO)
    out = velocity_verlet_integrator(n_vars, m, n_vars.shape[-1], dt=args["dt"], G=config.G,
                                     tolerance=args["tolerance"], show_progress=False, force_calculator="numba",
                                     save_every=args["save_every"])
    days = args["dt"] * args["save_every"] * scenarios_day_per_unit()
    return out[:, 0], scenarios.body_names(SCENARIO), days


def scenarios_day_per_unit():
    length = scenarios.scenario_field(SCENARIO, "length_scale")
    mass = scenarios.scenario_field(SCENARIO, "mass_scale")
    return float(np.sqrt(length ** 3 / (config.GRAVITATIONAL_CONSTANT * mass)) / config.DAY)


@pytest.mark.parametrize("moon", OBSERVED)
def test_moon_period(run, moon):
    pos, names, days = run
    r = pos[names.index(moon)] - pos[names.index(MOON_OF[moon])]
    n = np.cross(r[:, 0], r[:, 1])
    e1 = r[:, 0] / np.linalg.norm(r[:, 0])
    e2 = np.cross(n / np.linalg.norm(n), e1)
    angle = np.unwrap(np.arctan2(e2 @ r, e1 @ r))      # in the moon's own orbital plane
    period = 2 * np.pi / np.polyfit(np.arange(len(angle)) * days, angle, 1)[0]
    assert period == pytest.approx(OBSERVED[moon], rel=1e-3)
