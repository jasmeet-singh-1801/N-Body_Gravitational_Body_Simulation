import numpy as np

from nbody_sim.config import DEFAULT_INTEGRATOR_ARGS, FORCE_CALCULATOR, SHOW_PROGRESS_BAR, G

from .registry import create_integrator


def _run_integrator(
    integrator, n_vars, n_mass, time_steps, dt,
    G=G, tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    softening=0.0,
):
    """
    Run integrator with n_vars format.
    """
    if not (np.isfinite(softening) and softening >= 0):
        raise ValueError(f"softening must be finite and >= 0, got {softening}")
    return integrator.run(n_vars, n_mass, time_steps, dt, show_progress=show_progress, G=G, tolerance=tolerance,
                           softening=softening)


def velocity_verlet_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0,
):
    """
    Velocity Verlet integrator
    """
    integrator = create_integrator('velocity-verlet', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress, softening
    )


def symplectic_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0,
):
    """
    Symplectic Euler integrator
    """
    integrator = create_integrator('symplectic-euler', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress, softening
    )


def explicit_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR, softening=0.0,
):
    """
    Explicit Euler integrator
    """
    integrator = create_integrator('explicit-euler', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress, softening
    )
