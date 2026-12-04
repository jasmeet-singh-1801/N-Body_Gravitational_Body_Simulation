import numpy as np
import pytest

from nbody_sim.simulation import symplectic_euler_integrator, velocity_verlet_integrator


def pytest_configure(config):
    # also registered in pyproject.toml, repeated here for runs started outside the repository
    config.addinivalue_line("markers", "network: needs internet access (JPL Horizons)")


@pytest.fixture(params=[velocity_verlet_integrator, symplectic_euler_integrator])
def integrator(request):
    return request.param


@pytest.fixture
def position_tol(integrator):
    # verlet is 2nd order, symplectic euler only 1st order
    return {velocity_verlet_integrator: 1e-5, symplectic_euler_integrator: 5e-3}[integrator]


@pytest.fixture
def integrator_args():
    return {
        "G": 1.0,
        "dt": 1e-3,
        "tolerance": 1e-12,
        "time_steps": 1000,
        "force_calculator": "vectorized",
        "show_progress": False,
    }


@pytest.fixture
def init_n_vars():
    """Function that keeps only the initial state (column 0) of an exact trajectory."""
    def initial_only(n_vars_exact):
        n_vars = np.zeros_like(n_vars_exact)
        n_vars[..., 0] = n_vars_exact[..., 0]
        return n_vars

    return initial_only