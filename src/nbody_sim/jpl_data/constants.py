from nbody_sim.config import AU, DAY

RECOMMENDED_INTEGRATOR_ARGS = {
    "dt": DAY, # 1 day in seconds
    "time_steps": 365 * 5, # simulate 5 years
    "tolerance": 1e-12,
}
# with the Moon (27-day orbit) dt = 1 day puts its phase about one orbit behind after 5 years,
# so those runs take 4 steps per day and store every 4th
MOON_SUBSTEPS = 4

# Nominal masses (kg)
PLANET_MASSES = {
    "sun": 1.98847e30,
    "mercury": 3.3011e23,
    "venus": 4.8675e24,
    "earth": 5.97237e24,
    "moon": 7.342e22,
    "mars": 6.4171e23,
    "jupiter": 1.89813e27,
    "saturn": 5.6834e26,
    "uranus": 8.6810e25,
    "neptune": 1.02413e26,
    "io": 8.931938e22,
    "europa": 4.799844e22,
    "ganymede": 1.4819e23,
    "callisto": 1.075938e23,
    "titan": 1.3452e23,
    # from the GM values on the JPL Horizons object pages (GM / G); for Metis, Adrastea and Thebe the
    # uncertainty there is larger than the value itself: their masses are estimates, too small to matter
    "metis": 3.7457e16,
    "adrastea": 1.4983e15,
    "amalthea": 2.4662e18,
    "thebe": 4.5098e17,
    "himalia": 2.2707e18,
    "mimas": 3.7509e19,
    "enceladus": 1.0803e20,
    "tethys": 6.1744e20,
    "dione": 1.0955e21,
    "rhea": 2.3065e21,
    "hyperion": 5.5511e18,
    "iapetus": 1.8057e21,
}

# JPL/NaIF IDs to avoid ambiguous target errors in Horizons
NAME_TO_ID = {
    "sun": 10,
    "mercury": 199,
    "venus": 299,
    "earth": 399,
    "moon": 301,
    "mars": 499,
    "jupiter": 599,
    "saturn": 699,
    "uranus": 799,
    "neptune": 899,
    "io": 501,
    "europa": 502,
    "ganymede": 503,
    "callisto": 504,
    "titan": 606,
    "metis": 516,
    "adrastea": 515,
    "amalthea": 505,
    "thebe": 514,
    "himalia": 506,
    "mimas": 601,
    "enceladus": 602,
    "tethys": 603,
    "dione": 604,
    "rhea": 605,
    "hyperion": 607,
    "iapetus": 608,
}

# planet of each moon (the website draws the moons around their planet at true scale)
MOON_OF = {
    "moon": "earth",
    **dict.fromkeys(["metis", "adrastea", "amalthea", "thebe", "io", "europa", "ganymede", "callisto", "himalia"],
                    "jupiter"),
    **dict.fromkeys(["mimas", "enceladus", "tethys", "dione", "rhea", "titan", "hyperion", "iapetus"], "saturn"),
}

SCENARIOS = {
    "inner-planets": {
        "description": "Inner Solar System: Sun, Mercury, Venus, Earth, Moon, Mars",
        "bodies": ["sun", "mercury", "venus", "earth", "moon", "mars"]
    },
    "outer-planets": {
        "description": "Outer Solar System: Sun, Jupiter, Saturn, Uranus, Neptune",
        "bodies": ["sun", "jupiter", "saturn", "uranus", "neptune"]
    },
    "solar-system": {
        "description": "Complete Solar System: All planets and Moon",
        "bodies": ["sun", "mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn", "uranus", "neptune"]
    },
    # The moons with a measured mass or a regular orbit near their planet; the other ~380 known moons of
    # Jupiter and Saturn are km-sized, mostly far out on 1-3 year orbits and too light to move anything.
    # Metis circles Jupiter in 0.29 days: dt = 1/400 day (about 120 steps per orbit; at 60 the period is
    # 0.3% long), every 4th state stored, 90 days (Iapetus needs 79 days for one orbit)
    "solar-system-moons": {
        "description": "All planets, the Moon and the major moons of Jupiter and Saturn",
        "bodies": ["sun", "mercury", "venus", "earth", "moon", "mars",
                   "jupiter", "metis", "adrastea", "amalthea", "thebe", "io", "europa", "ganymede", "callisto",
                   "himalia",
                   "saturn", "mimas", "enceladus", "tethys", "dione", "rhea", "titan", "hyperion", "iapetus",
                   "uranus", "neptune"],
        "substeps": 400,
        "save_every": 4,
        "time_steps": 90 * 100 + 1,
    },
}

__all__ = ["AU", "DAY", "MOON_SUBSTEPS", "PLANET_MASSES", "NAME_TO_ID", "MOON_OF", "SCENARIOS", "RECOMMENDED_INTEGRATOR_ARGS"]