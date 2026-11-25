from abc import ABC, abstractmethod

import numpy as np
from tqdm import tqdm

from nbody_sim.config import SHOW_PROGRESS_BAR


class Integrator(ABC):
    """Abstract base class for time-stepping integrators."""

    def __init__(self, name="Base Integrator"):
        self.name = name
        self._cache = None  # (positions, accelerations) of the last force call
        self.force_calculator = None

    def set_force_calculator(self, force_calculator):
        self.force_calculator = force_calculator
        return self

    @abstractmethod
    def step(self, n_vars, masses, t, dt, force_kernel, **kwargs):
        """
        Advance the system by one time step.

        Args:
            n_vars: (N, 2, 3, T) array [bodies, pos/mom, xyz, time] - modified in-place
            masses: (N,) or (N, 1) array of masses
            t: Current time index
            dt: Time step size
            force_kernel: Function (positions, masses, **kwargs) -> accelerations
            **kwargs: Additional arguments passed to force_kernel (G, tolerance, etc.)
        """
        pass

    def run(self, n_vars, masses, time_steps, dt, show_progress=SHOW_PROGRESS_BAR, frozen_bodies=None,
            save_every=1, **kwargs):
        """
        Run the integrator for multiple time steps.
        frozen_bodies: indices of bodies that keep their initial state; they still attract the others.
        save_every: integrate save_every steps of size dt between two stored columns of n_vars,
            so n_vars covers time_steps - 1 saved intervals of length save_every * dt.
        """
        if self.force_calculator is None:
            raise RuntimeError(
                f"{self.name} has no force calculator set. "
                "Call integrator.set_force_calculator(force_calc) first."
            )

        iterator = tqdm(range(time_steps - 1), desc=self.name) if show_progress else range(time_steps - 1)

        if masses.ndim == 1:
            masses = masses.reshape(-1, 1)

        frozen = list(frozen_bodies) if frozen_bodies else []
        kernel = self.force_calculator
        if frozen:
            # zero acceleration as well, so verlet's force reuse still matches positions
            def kernel(positions, masses, **kw):
                accel = self.force_calculator(positions, masses, **kw)
                accel[frozen] = 0.0
                return accel

        self._cache = None
        if save_every == 1:
            for t in iterator:
                self.step(n_vars, masses, t, dt, kernel, **kwargs)
                n_vars[frozen, :, :, t + 1] = n_vars[frozen, :, :, t]
            return n_vars

        # small work array, only every save_every-th state is stored
        work = np.empty(n_vars.shape[:3] + (2,))
        work[..., 0] = n_vars[..., 0]
        for t in iterator:
            for _ in range(save_every):
                self.step(work, masses, 0, dt, kernel, **kwargs)
                work[frozen, :, :, 1] = work[frozen, :, :, 0]
                work[..., 0] = work[..., 1]
            n_vars[..., t + 1] = work[..., 0]
        return n_vars
