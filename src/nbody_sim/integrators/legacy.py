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


def _run_integrator(
    integrator, n_vars, n_mass, time_steps, dt,
    G=G, tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    softening=0.0, frozen_bodies=None, save_every=1,
):
    """
    Run integrator with n_vars format.
    """
    if not (np.isfinite(softening) and softening >= 0):
        raise ValueError(f"softening must be finite and >= 0, got {softening}")
    return integrator.run(n_vars, n_mass, time_steps, dt, show_progress=show_progress, G=G, tolerance=tolerance,
                           softening=softening, frozen_bodies=frozen_bodies,
                           save_every=save_every)


def velocity_verlet_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0, frozen_bodies=None, save_every=1,
):
    """
    Velocity Verlet integrator. With the numba direct sum and few bodies the whole time loop is
    compiled (integrators/compiled.py), same results, 50-140 times faster for 3-5 bodies.
    """
    if force_calculator == "numba" and len(np.ravel(n_mass)) < PARALLEL_MIN_BODIES:
        if not (np.isfinite(softening) and softening >= 0):
            raise ValueError(f"softening must be finite and >= 0, got {softening}")
        return verlet_direct(n_vars, n_mass, time_steps, dt, G, tolerance, softening=softening,
                             frozen_bodies=frozen_bodies, save_every=save_every, show_progress=show_progress)
    integrator = create_integrator('velocity-verlet', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress, softening, frozen_bodies, save_every
    )


def symplectic_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0, frozen_bodies=None, save_every=1,
):
    """
    Symplectic Euler integrator
    """
    integrator = create_integrator('symplectic-euler', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress, softening, frozen_bodies, save_every
    )


def explicit_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0, frozen_bodies=None, save_every=1,
):
    """
    Explicit Euler integrator
    """
    integrator = create_integrator('explicit-euler', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress, softening, frozen_bodies, save_every
    )
