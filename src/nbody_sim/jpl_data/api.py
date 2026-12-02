import numpy as np
from astropy.time import Time
from astroquery.jplhorizons import Horizons

from nbody_sim import utils

from .constants import (
    AU,
    DAY,
    MOON_SUBSTEPS,
    NAME_TO_ID,
    PLANET_MASSES,
    RECOMMENDED_INTEGRATOR_ARGS,
    SCENARIOS,
)


def fetch_body(name: str, epoch_iso: str) -> tuple[float, list, list]:
    """Fetch position (m) and momentum (kg*m/s) for `name` at `epoch_iso`.
    
    Uses JPL Horizons with heliocentric state vectors (@sun);
    build_scenario_jpl moves them to the centre-of-mass frame.
    """
    t = Time(epoch_iso, scale="utc")
    jd = t.jd
    ident = NAME_TO_ID.get(name.lower(), name)
    
    obj = Horizons(id=str(ident), location='@sun', epochs=jd)
    
    try:
        vec = obj.vectors()
    except AttributeError as e:
        raise AttributeError(
            f"Failed to fetch {name}: Horizons object has no method 'vectors(). "
            "Please ensure 'astroquery' is installed correctly."
        ) from e
    
    if len(vec) == 0:
        raise RuntimeError(f"No vectors returned for {name} at {epoch_iso}")
    
    row = vec[0]
    # x,y,z in AU; vx,vy,vz in AU/day (convert to SI units)
    pos_m = [float(row['x']) * AU, float(row['y']) * AU, float(row['z']) * AU]
    vel_m_s = [float(row['vx']) * AU / DAY, float(row['vy']) * AU / DAY, float(row['vz']) * AU / DAY]
    
    mass = PLANET_MASSES.get(name.lower())
    if mass is None:
        raise KeyError(f"Mass for '{name}' not found in PLANET_MASSES")
    
    momentum = [mass * v for v in vel_m_s]
    return mass, pos_m, momentum

def build_scenario_jpl(bodies: list[str], epoch_iso: str, scenario_name: str = "jpl-snapshot",
                       substeps: int | None = None, save_every: int | None = None, time_steps: int | None = None) -> dict:
    """
    Build a scenario by fetching real JPL Horizons data. dt is 1 day / substeps, every save_every-th state is
    stored, time_steps stored states; defaults: 4 steps per day with the Moon (stored daily), else 1 day, 5 years.
    """
    masses = []
    positions = []
    momenta = []
    
    for b in bodies:
        m, p, q = fetch_body(b, epoch_iso)
        masses.append(m)
        positions.append(p)
        momenta.append(q)
    
    # centre-of-mass frame of the simulated bodies, otherwise the whole system drifts
    positions, momenta = utils.to_com_frame(masses, positions, momenta)

    positions, momenta, masses, dt, length_scale, mass_scale = utils.nondimensionalize(
        positions,
        momenta,
        np.array(masses),
        dt=RECOMMENDED_INTEGRATOR_ARGS["dt"],
    )

    scenario = {
        "number_of_bodies": len(bodies),
        "length_scale": length_scale,
        "mass_scale": mass_scale,
        "masses": masses.tolist(),
        "initial_positions": positions.tolist(),
        "initial_momenta": momenta.tolist(),
        "integrator_args": {
            "dt": dt / (substeps or (MOON_SUBSTEPS if "moon" in bodies else 1)),
            "tolerance": RECOMMENDED_INTEGRATOR_ARGS["tolerance"] / length_scale,
            "time_steps": time_steps or RECOMMENDED_INTEGRATOR_ARGS["time_steps"],
            **({"save_every": save_every or MOON_SUBSTEPS} if "moon" in bodies else {}),
        },
        "body_names": bodies,
        "epoch": epoch_iso
    }
    scenario_name = scenario_name.lower() + '-' + epoch_iso
    return {scenario_name: scenario}

def fetch_scenarios_jpl(chosen_scenario: str, epoch_iso: str) -> dict[str, dict]:
    """Fetch JPL data for all scenarios and return a dict of scenario_name → scenario_data."""
    if chosen_scenario != "all":
        if chosen_scenario not in SCENARIOS:
            raise ValueError(f"Invalid scenario '{chosen_scenario}'. Valid options: {list(SCENARIOS.keys()) + ['all']}")
        scenarios = {chosen_scenario: SCENARIOS[chosen_scenario]}
    else:
        scenarios = SCENARIOS

    all_data = {}
    for key, info in scenarios.items():
        try:
            scenario_data = build_scenario_jpl(info['bodies'], epoch_iso, scenario_name=key, substeps=info.get("substeps"),
                                               save_every=info.get("save_every"), time_steps=info.get("time_steps"))
            full_key = key + '-' + epoch_iso
            all_data[full_key] = scenario_data[full_key]
        except Exception as e:
            print(f"  ERROR fetching scenario '{key}': {e}")
            print("  Skipping this scenario.")
    return all_data

__all__ = ["fetch_body", "build_scenario_jpl", "fetch_scenarios_jpl"]