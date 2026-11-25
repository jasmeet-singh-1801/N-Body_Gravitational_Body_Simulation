from .registry import create_integrator
from nbody_sim.config import FORCE_CALCULATOR, SHOW_PROGRESS_BAR, DEFAULT_INTEGRATOR_ARGS, G


def _run_integrator(
    integrator, n_vars, n_mass, time_steps, dt,
    G=G, tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR
):
    """
    Run integrator with n_vars format.
    """
    return integrator.run(n_vars, n_mass, time_steps, dt, show_progress=show_progress, G=G, tolerance=tolerance)


def velocity_verlet_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR,
):
    """
    Velocity Verlet integrator
    """
    integrator = create_integrator('velocity-verlet', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress
    )


def symplectic_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR,
):
    """
    Symplectic Euler integrator
    """
    integrator = create_integrator('symplectic-euler', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress
    )


def explicit_euler_integrator(
    n_vars, n_mass, time_steps, dt, G=G,
    tolerance=DEFAULT_INTEGRATOR_ARGS['tolerance'], show_progress=SHOW_PROGRESS_BAR,
    force_calculator=FORCE_CALCULATOR,
):
    """
    Explicit Euler integrator
    """
    integrator = create_integrator('explicit-euler', force_calculator)
    return _run_integrator(
        integrator, n_vars, n_mass, time_steps, dt,
        G, tolerance, show_progress
    )
