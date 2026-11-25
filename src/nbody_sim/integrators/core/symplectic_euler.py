from ..base import Integrator


class SymplecticEuler(Integrator):
    """
    Symplectic Euler integrator (semi-implicit, 1st order).

    Time-stepping scheme:
        1. a(t) = force_kernel(p(t))
        2. v(t+1) = v(t) + a(t)*dt
        3. p(t+1) = p(t) + v(t+1)*dt
    """

    def __init__(self):
        super().__init__(name="Symplectic Euler")

    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        # Extract current state
        pos_t = n_vars[:, 0, :, t]
        mom_t = n_vars[:, 1, :, t]

        vel_t = mom_t / masses

        # 1. Calculate acceleration at current positions
        accel_t = force_kernel(pos_t, masses, **kwargs)

        # 2. Update velocity first
        vel_next = vel_t + accel_t * dt

        # 3. Update position using NEW velocity (this is what makes it symplectic)
        pos_next = pos_t + vel_next * dt

        # Store in n_vars
        n_vars[:, 0, :, t+1] = pos_next
        n_vars[:, 1, :, t+1] = vel_next * masses
