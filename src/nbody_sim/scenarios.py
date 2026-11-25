import os
import numpy as np
from nbody_sim import config
import json

def random_scenario(n_bodies = 3, time_steps = 100, avg_position = 0, avg_velocity = 0, std_position = 10, std_velocity = 10, avg_mass = 100, std_mass = 10, central_body = False, cb_mass_mult = 500):
    # Generate the array to hold the variables
    time_steps = time_steps or config.DEFAULT_INTEGRATOR_ARGS["time_steps"]
    n_vars = np.zeros((n_bodies, 2, 3, time_steps)) # number of bodies, variables, coordinates

    # Generate the masses
    n_mass = np.abs(np.random.normal(avg_mass, std_mass, (n_bodies, 1)))

    # Generate random positions and momenta:
    # 0: position
    n_vars[0:n_bodies, 0, 0:3, 0] = np.random.normal(avg_position, std_position, (n_bodies, 3))

    # 1: momentum
    n_vars[0:n_bodies, 1, 0:3, 0] = np.random.normal(avg_velocity, std_velocity, (n_bodies, 3)) * n_mass

    if central_body:
        # Edit the first body to be more massive than what the normal distribution would allow
        n_mass[0] = cb_mass_mult * avg_mass
        n_vars[0, 0, 0:3, 0] = [0,0,0]
        n_vars[0, 1, 0:3, 0] = [0,0,0]

    return n_vars, n_mass


def consult_scenario(
    scenario_name="figure-8",
    time_steps=1000,
):
    """
    Returns:
        n_vars: np.ndarray of shape (n_bodies, 2, 3, time_steps)
        n_mass: np.ndarray of shape (n_bodies,)
    """
    json_files = [pos_json for pos_json in os.listdir(config.ASSETS_DIR) if pos_json.endswith('.json')]

    last_err = None
    for path in json_files:
        try:
            with open(config.ASSETS_DIR / path, "r", encoding="utf-8") as f:
                scenario_data = json.load(f)

            scenarios = scenario_data.get("scenarios", {})
            if scenario_name not in scenarios:
                continue

            sc = scenarios[scenario_name]
            n_bodies = int(sc["number_of_bodies"])
            n_mass = np.array(sc["masses"], dtype=float)
            positions = np.array(sc["initial_positions"], dtype=float)
            momenta = np.array(sc["initial_momenta"], dtype=float)

            integrator_args = dict(sc.get("integrator_args", config.DEFAULT_INTEGRATOR_ARGS))
            time_steps = integrator_args.get("time_steps", time_steps)
            integrator_args.pop("time_steps", None)

            # Build n_vars in the project's expected format
            n_vars = np.zeros((n_bodies, 2, 3, time_steps), dtype=float)
            n_vars[:, 0, :, 0] = positions
            n_vars[:, 1, :, 0] = momenta

            return n_vars, n_mass, integrator_args

        except Exception as e:
            last_err = e
            continue

    msg = f"Scenario '{scenario_name}' not found. Available: {list_scenarios()}"
    raise ValueError(msg + (f". Last error: {last_err}" if last_err else ""))


def body_names(scenario_name):
    """Body names stored with a scenario (JPL data), or None."""
    for path in sorted(config.ASSETS_DIR.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            sc = json.load(f).get("scenarios", {}).get(scenario_name)
        if sc is not None:
            return sc.get("body_names")
    return None


def list_scenarios():
    """Names of all scenarios in the asset files, plus "random"."""
    names = []
    for path in sorted(config.ASSETS_DIR.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            names += list(json.load(f).get("scenarios", {}))
    return names + ["random"]

# --------------------------------------------------
# Setup initial conditions for the system
# --------------------------------------------------
def setup_initial_conditions(scenario=None):
    """
    Initialize positions, momenta, and masses for the system.
    """
    scenario = scenario or config.DEFAULT_SCENARIO

    if scenario == "random":
        n_vars, n_mass = random_scenario(
            n_bodies=10,
            time_steps=config.DEFAULT_INTEGRATOR_ARGS["time_steps"],
            avg_position=0,
            avg_velocity=100,
            std_position=100,
            std_velocity=100,
            avg_mass=100,
            std_mass=10,
            central_body=True,
            cb_mass_mult=20,
        )
        integrator_args = dict(config.DEFAULT_INTEGRATOR_ARGS)
        integrator_args.pop("time_steps")
    else:
        n_vars, n_mass, integrator_args = consult_scenario(
            scenario_name=scenario,
        )

    return n_vars, n_mass, integrator_args
