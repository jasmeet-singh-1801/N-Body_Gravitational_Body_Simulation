from ..base import Integrator


class SymplecticEuler(Integrator):
    """
    Symplectic Euler (1st order): v(t+1) = v(t) + a(t) dt, then q(t+1) = q(t) + v(t+1) dt.
    Using the new velocity for the position is what makes it symplectic.
    """

    def __init__(self):
        super().__init__(name="Symplectic Euler")

    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        pos_t = n_vars[:, 0, :, t]
        vel_t = n_vars[:, 1, :, t] / masses
        accel_t = force_kernel(pos_t, masses, **kwargs)
        vel_next = vel_t + accel_t * dt
        pos_next = pos_t + vel_next * dt

        n_vars[:, 0, :, t + 1] = pos_next
        n_vars[:, 1, :, t + 1] = vel_next * masses
