from ..base import Integrator


class ExplicitEuler(Integrator):
    """
    Explicit Euler (1st order, not symplectic, energy drifts): q(t+1) = q(t) + v(t) dt, v(t+1) = v(t) + a(t) dt.
    Kept for comparison with the symplectic methods.
    """

    def __init__(self):
        super().__init__(name="Explicit Euler")

    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        pos_t = n_vars[:, 0, :, t]
        vel_t = n_vars[:, 1, :, t] / masses
        accel_t = force_kernel(pos_t, masses, **kwargs)
        pos_next = pos_t + vel_t * dt
        vel_next = vel_t + accel_t * dt

        n_vars[:, 0, :, t + 1] = pos_next
        n_vars[:, 1, :, t + 1] = vel_next * masses
