import numpy as np

from ..base import Integrator


class VelocityVerlet(Integrator):
    """ 
    Velocity Verlet integrator (symplectic, 2nd order).

    Time-stepping scheme:
        1. v(t+1/2) = v(t) + 0.5*a(t)*dt
        2. p(t+1) = p(t) + v(t+1/2)*dt
        3. a(t+1) = force_kernel(p(t+1))
        4. v(t+1) = v(t+1/2) + 0.5*a(t+1)*dt
    """

    def __init__(self):
        super().__init__(name="Velocity Verlet")

    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        # Extract current state
        pos_t = n_vars[:, 0, :, t]
        mom_t = n_vars[:, 1, :, t]

        vel_t = mom_t / masses

        # 1. Half-step velocity update
        # a(t) was already computed as a(t+1) of the previous step
        if self._cache is not None and np.array_equal(self._cache[0], pos_t):
            accel_t = self._cache[1]
        else:
            accel_t = force_kernel(pos_t, masses, **kwargs)
        vel_half = vel_t + 0.5 * accel_t * dt

        # 2. Full-step position update
        pos_next = pos_t + vel_half * dt

        # 3. Update acceleration at new positions
        accel_next = force_kernel(pos_next, masses, **kwargs)
        self._cache = (pos_next, accel_next)

        # 4. Final half-step velocity update
        vel_next = vel_half + 0.5 * accel_next * dt

        # Store in n_vars
        n_vars[:, 0, :, t+1] = pos_next
        n_vars[:, 1, :, t+1] = vel_next * masses
