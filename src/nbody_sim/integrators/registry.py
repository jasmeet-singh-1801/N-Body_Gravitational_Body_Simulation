from typing import Dict, Type
from .base import Integrator
from .core import VelocityVerlet, SymplecticEuler, ExplicitEuler
from .force_calculators import vectorized, loop_based, p3m, barnes_hut

try:
    from .force_calculators import numba_jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


class IntegratorRegistry:
    """Central registry of available integrators."""

    _integrators: Dict[str, Type[Integrator]] = {
        'velocity-verlet': VelocityVerlet,
        'symplectic-euler': SymplecticEuler,
        'explicit-euler': ExplicitEuler,
    }

    @classmethod
    def get(cls, name: str) -> Integrator:
        if name not in cls._integrators:
            available = list(cls._integrators.keys())
            raise ValueError(
                f"Unknown integrator '{name}'. Available: {available}"
            )

        integrator_class = cls._integrators[name]
        return integrator_class()

    @classmethod
    def list_integrators(cls) -> list:
        return list(cls._integrators.keys())


class ForceCalculatorRegistry:
    """Central registry of available force calculators."""

    _force_calculators = {
        'vectorized': vectorized.calculate_forces,
        'loop-based': loop_based.calculate_forces,
        'p3m': p3m.calculate_forces,
        'barnes-hut': barnes_hut.calculate_forces,
    }

    if NUMBA_AVAILABLE:
        _force_calculators['numba'] = numba_jit.calculate_forces

    @classmethod
    def get(cls, name: str):
        if name not in cls._force_calculators:
            available = list(cls._force_calculators.keys())
            raise ValueError(
                f"Unknown force calculator '{name}'. Available: {available}"
            )

        return cls._force_calculators[name]

    @classmethod
    def list_force_calculators(cls) -> list:
        return list(cls._force_calculators.keys())


def get_integrator(name: str) -> Integrator:
    """
    Factory function to create an integrator by name.
    """
    return IntegratorRegistry.get(name)


def get_force_calculator(name: str = 'vectorized'):
    """
    Factory function to get a force calculator by name.
    """
    return ForceCalculatorRegistry.get(name)

def create_integrator(integrator_name: str, force_method: str):
    """
    Factory function to create an integrator instance with specified force calculator.
    """
    integrator = get_integrator(integrator_name)
    force_calculator = get_force_calculator(force_method)
    integrator.set_force_calculator(force_calculator)
    return integrator

def list_available() -> dict:
    """
    List all available integrators and force calculators.
    """
    return {
        'integrators': IntegratorRegistry.list_integrators(),
        'force_calculators': ForceCalculatorRegistry.list_force_calculators(),
    }
