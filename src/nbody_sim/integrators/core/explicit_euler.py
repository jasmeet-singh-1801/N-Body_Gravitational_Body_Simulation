from ..base import Integrator


class ExplicitEuler(Integrator):
    """
    Explicit Euler integrator (1st order, non-symplectic).

    Time-stepping scheme:
        1. a(t) = force_kernel(p(t))
        2. p(t+1) = p(t) + v(t)*dt
        3. v(t+1) = v(t) + a(t)*dt
    """

    def __init__(self):
        super().__init__(name="Explicit Euler")

    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        # Extract current state
        pos_t = n_vars[:, 0, :, t]
        mom_t = n_vars[:, 1, :, t]

        vel_t = mom_t / masses

        # 1. Calculate acceleration at current positions
        accel_t = force_kernel(pos_t, masses, **kwargs)

        # 2. Update position using current velocity
        pos_next = pos_t + vel_t * dt

        # 3. Update velocity
        vel_next = vel_t + accel_t * dt

        # Store in n_vars
        n_vars[:, 0, :, t+1] = pos_next
        n_vars[:, 1, :, t+1] = vel_next * masses
