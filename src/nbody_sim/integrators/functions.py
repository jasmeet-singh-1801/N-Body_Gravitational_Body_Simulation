"""
Integrators as functions on the n_vars array (N, 2, 3, T): column 0 holds the initial state, the others
are filled in place and n_vars is returned. All share one signature, which simulation.INTEGRATORS uses.
"""
import numpy as np

from nbody_sim.config import (
    DEFAULT_INTEGRATOR_ARGS,
    FORCE_CALCULATOR,
    SHOW_PROGRESS_BAR,
    G,
)

from .compiled import verlet_direct
from .force_calculators.numba_jit import PARALLEL_MIN_BODIES
from .registry import create_integrator


def _check_softening(softening):
    if not (np.isfinite(softening) and softening >= 0):
        raise ValueError(f"softening must be finite and >= 0, got {softening}")


def _run(name, n_vars, n_mass, time_steps, dt, G, tolerance, show_progress, force_calculator, softening,
         frozen_bodies, save_every):
    _check_softening(softening)
    integrator = create_integrator(name, force_calculator)
    return integrator.run(n_vars, n_mass, time_steps, dt, show_progress=show_progress, G=G, tolerance=tolerance,
                          softening=softening, frozen_bodies=frozen_bodies, save_every=save_every)


def velocity_verlet_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0, frozen_bodies=None, save_every=1,
):
    """
    With the numba direct sum and few bodies the whole time loop is compiled (integrators/compiled.py):
    same results, 50-140 times faster for 3-5 bodies.
    """
    if force_calculator == "numba" and len(np.ravel(n_mass)) < PARALLEL_MIN_BODIES:
        _check_softening(softening)
        return verlet_direct(n_vars, n_mass, time_steps, dt, G, tolerance, softening=softening,
                             frozen_bodies=frozen_bodies, save_every=save_every, show_progress=show_progress)
    return _run('velocity-verlet', n_vars, n_mass, time_steps, dt, G, tolerance, show_progress, force_calculator,
                softening, frozen_bodies, save_every)


def symplectic_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0, frozen_bodies=None, save_every=1,
):
    return _run('symplectic-euler', n_vars, n_mass, time_steps, dt, G, tolerance, show_progress, force_calculator,
                softening, frozen_bodies, save_every)


def explicit_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0, frozen_bodies=None, save_every=1,
):
    return _run('explicit-euler', n_vars, n_mass, time_steps, dt, G, tolerance, show_progress, force_calculator,
                softening, frozen_bodies, save_every)
