import json

import numpy as np

from nbody_sim import config


def random_scenario(n_bodies=3, time_steps=100, avg_position=0, avg_velocity=0, std_position=10, std_velocity=10,
                    avg_mass=100, std_mass=10, central_body=False, cb_mass_mult=500):
    """Normally distributed masses, positions and velocities; optionally body 0 heavy and at rest at the origin."""
    time_steps = time_steps or config.DEFAULT_INTEGRATOR_ARGS["time_steps"]
    n_vars = np.zeros((n_bodies, 2, 3, time_steps))

    n_mass = np.abs(np.random.normal(avg_mass, std_mass, (n_bodies, 1)))

    n_vars[0:n_bodies, 0, 0:3, 0] = np.random.normal(avg_position, std_position, (n_bodies, 3))

    n_vars[0:n_bodies, 1, 0:3, 0] = np.random.normal(avg_velocity, std_velocity, (n_bodies, 3)) * n_mass

    if central_body:
        n_mass[0] = cb_mass_mult * avg_mass
        n_vars[0, 0, 0:3, 0] = [0,0,0]
        n_vars[0, 1, 0:3, 0] = [0,0,0]

    return n_vars, n_mass


# old scenario names, still accepted
ALIASES = {
    "inner_solar_system_20240201": "inner-planets-2024-02-01",
    "outer_solar_system_20240201": "outer-planets-2024-02-01",
    "complete_solar_system_20240201": "solar-system-2024-02-01",
    "inner_solar_system_20260301": "inner-planets-2026-03-01",
    "outer_solar_system_20260301": "outer-planets-2026-03-01",
    "complete_solar_system_20260301": "solar-system-2026-03-01",
    "sun-planet": "star-planet",
    "sun-4planet": "star-3planets",
    "sun-4planet-1moon": "star-3planets-moon",
    "sun-4planet-1moon2": "star-3planets-moon-opposite",
    "star-4planets": "star-3planets",  # first version of the new names counted the star as a planet
    "star-4planets-moon": "star-3planets-moon",
    "star-4planets-moon-opposite": "star-3planets-moon-opposite",
    "halley-style": "eccentric-binary",
    "broucke-r-1": "broucke-r1",
    "equilateral-triangle": "lagrange-triangle",
    "two-fixed-centers": "two-fixed-centres",
    "disk-galaxy-sparse": "disk-galaxy-200",
    "disk-galaxy": "disk-galaxy-5000",
}


def resolve_name(name):
    """Current name of a scenario, also for an old name."""
    return ALIASES.get(name, name)


def _find(scenario_name):
    """Raw scenario dict from the asset files, or None."""
    for path in sorted(config.ASSETS_DIR.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            sc = json.load(f).get("scenarios", {}).get(scenario_name)
        if sc is not None:
            return sc
    return None


def consult_scenario(scenario_name="figure-8", time_steps=1000):
    """
    Initial data of a scenario: n_vars (N, 2, 3, time_steps) with column 0 filled, masses (N,) and the
    integrator arguments (dt, tolerance, ...). The scenario's own time_steps overrides the argument.
    """
    name = resolve_name(scenario_name)
    sc = _find(name)
    if sc is None:
        raise ValueError(f"Scenario '{scenario_name}' not found. Available: {list_scenarios()}")
    if "generate" in sc:
        # initial data built from generator settings, e.g. a large galaxy
        from nbody_sim.galaxy import generate_galaxy_disk_scenario
        settings = {k: v for k, v in sc["generate"].items() if k != "function"}
        sc = {**generate_galaxy_disk_scenario(**settings), **{k: v for k, v in sc.items() if k != "generate"}}
    n_bodies = int(sc["number_of_bodies"])
    n_mass = np.array(sc["masses"], dtype=float)

    integrator_args = dict(sc.get("integrator_args", config.DEFAULT_INTEGRATOR_ARGS))
    if "frozen_bodies" in sc:
        integrator_args["frozen_bodies"] = sc["frozen_bodies"]
    time_steps = integrator_args.pop("time_steps", time_steps)

    n_vars = np.zeros((n_bodies, 2, 3, time_steps), dtype=float)
    n_vars[:, 0, :, 0] = np.array(sc["initial_positions"], dtype=float)
    n_vars[:, 1, :, 0] = np.array(sc["initial_momenta"], dtype=float)
    return n_vars, n_mass, integrator_args


def scenario_field(scenario_name, field):
    """One field of a scenario as stored in the asset files, or None."""
    sc = _find(resolve_name(scenario_name))
    return None if sc is None else sc.get(field)


def body_names(scenario_name):
    """Body names stored with a scenario (JPL data), or None."""
    return scenario_field(scenario_name, "body_names")


def recommended_force_calculator(scenario_name):
    """Force calculator a scenario asks for (e.g. barnes-hut for large galaxies), or None."""
    return scenario_field(scenario_name, "force_calculator")


GROUP_TITLES = {
    "initial_scenarios": "Few-body orbits",
    "special_three_body_scenarios": "Three-body problems with analytic solutions",
    "galaxy_disk_scenario": "Galaxy",
    "jpl_data": "Solar system from JPL Horizons",
}


def scenario_summaries():
    """
    One dict per scenario for listing: group title, name, number of bodies,
    simulated time and short notes (period, softening, fixed bodies, epoch, note).
    """
    rows = []
    for path in sorted(config.ASSETS_DIR.glob("*.json")):
        group = next((title for key, title in GROUP_TITLES.items() if path.stem.startswith(key)), path.stem)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f).get("scenarios", {})
        for name, sc in data.items():
            args = {**config.DEFAULT_INTEGRATOR_ARGS, **sc.get("integrator_args", {})}
            t_end = (args["time_steps"] - 1) * args["dt"] * args.get("save_every", 1)
            notes = []
            if "period" in sc:
                notes.append(f"one period ({sc['period']})")
            if args.get("softening"):
                notes.append(f"softening {args['softening']:g}")
            if "frozen_bodies" in sc:
                notes.append(f"fixed bodies {sc['frozen_bodies']}")
            if "force_calculator" in sc:
                notes.append(f"uses {sc['force_calculator']}")
            if "generate" in sc:
                notes.append("generated on loading")
            if "length_scale" in sc:
                # model time unit is sqrt(L^3 / (G M)) seconds
                unit = np.sqrt(sc["length_scale"] ** 3 / (config.GRAVITATIONAL_CONSTANT * sc["mass_scale"]))
                notes.append(f"{t_end * unit / (365.25 * config.DAY):.1f} years")
            if "epoch" in sc:
                notes.append(f"from {sc['epoch']}")
            if "note" in sc:
                notes.append(sc["note"])
            rows.append({"group": group, "name": name, "bodies": int(sc["number_of_bodies"]),
                         "t_end": t_end, "notes": ", ".join(notes)})
    rows.append({"group": "Generated", "name": "random", "bodies": 10,
                 "t_end": (config.DEFAULT_INTEGRATOR_ARGS["time_steps"] - 1) * config.DEFAULT_INTEGRATOR_ARGS["dt"],
                 "notes": "random positions and velocities around a heavy central body"})
    return rows


def list_scenarios():
    """Names of all scenarios in the asset files, plus "random"."""
    names = []
    for path in sorted(config.ASSETS_DIR.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            names += list(json.load(f).get("scenarios", {}))
    return names + ["random"]


def setup_initial_conditions(scenario=None):
    """consult_scenario for a named scenario, or a random system of 10 bodies for "random"."""
    scenario = resolve_name(scenario or config.DEFAULT_SCENARIO)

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
