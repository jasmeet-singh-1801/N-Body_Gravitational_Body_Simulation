from .base import Integrator
from .core import ExplicitEuler, SymplecticEuler, VelocityVerlet
from .force_calculators import barnes_hut, loop_based, numba_jit, p3m, vectorized

INTEGRATORS = {
    'velocity-verlet': VelocityVerlet,
    'symplectic-euler': SymplecticEuler,
    'explicit-euler': ExplicitEuler,
}

FORCE_CALCULATORS = {
    'vectorized': vectorized.calculate_forces,
    'loop-based': loop_based.calculate_forces,
    'p3m': p3m.calculate_forces,
    'barnes-hut': barnes_hut.calculate_forces,
    'numba': numba_jit.calculate_forces,
}


def _lookup(table, kind, name):
    if name not in table:
        raise ValueError(f"Unknown {kind} '{name}'. Available: {list(table)}")
    return table[name]


def get_integrator(name: str) -> Integrator:
    return _lookup(INTEGRATORS, "integrator", name)()


def get_force_calculator(name: str = 'vectorized'):
    return _lookup(FORCE_CALCULATORS, "force calculator", name)


def create_integrator(integrator_name: str, force_method: str) -> Integrator:
    return get_integrator(integrator_name).set_force_calculator(get_force_calculator(force_method))


def list_available() -> dict:
    # wisdom-holman is a separate compiled integrator (wisdom_holman.py), not an Integrator subclass
    return {
        'integrators': [*INTEGRATORS, 'wisdom-holman'],
        'force_calculators': list(FORCE_CALCULATORS),
    }
