import numpy as np

from ..base import Integrator


class VelocityVerlet(Integrator):
    """
    Velocity Verlet (symplectic, 2nd order):
        v(t+1/2) = v(t) + a(t) dt/2
        q(t+1)   = q(t) + v(t+1/2) dt
        v(t+1)   = v(t+1/2) + a(t+1) dt/2
    """

    def __init__(self):
        super().__init__(name="Velocity Verlet")

    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        pos_t = n_vars[:, 0, :, t]
        vel_t = n_vars[:, 1, :, t] / masses

        # a(t) was already computed as a(t+1) of the previous step
        if self._cache is not None and np.array_equal(self._cache[0], pos_t):
            accel_t = self._cache[1]
        else:
            accel_t = force_kernel(pos_t, masses, **kwargs)
        vel_half = vel_t + 0.5 * accel_t * dt
        pos_next = pos_t + vel_half * dt
        accel_next = force_kernel(pos_next, masses, **kwargs)
        self._cache = (pos_next, accel_next)
        vel_next = vel_half + 0.5 * accel_next * dt

        n_vars[:, 0, :, t + 1] = pos_next
        n_vars[:, 1, :, t + 1] = vel_next * masses
