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
    "neptune": 1.02413e26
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
    }
}

__all__ = ["AU", "DAY", "MOON_SUBSTEPS", "PLANET_MASSES", "NAME_TO_ID", "SCENARIOS", "RECOMMENDED_INTEGRATOR_ARGS"]