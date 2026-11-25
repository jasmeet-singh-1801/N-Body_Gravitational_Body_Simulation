from abc import ABC, abstractmethod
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

    def run(self, n_vars, masses, time_steps, dt, show_progress=SHOW_PROGRESS_BAR, **kwargs):
        """
        Run the integrator for multiple time steps.
        """
        if self.force_calculator is None:
            raise RuntimeError(
                f"{self.name} has no force calculator set. "
                "Call integrator.set_force_calculator(force_calc) first."
            )

        iterator = tqdm(range(time_steps - 1), desc=self.name) if show_progress else range(time_steps - 1)

        if masses.ndim == 1:
            masses = masses.reshape(-1, 1)

        self._cache = None
        for t in iterator:
            self.step(n_vars, masses, t, dt, self.force_calculator, **kwargs)

        return n_vars
