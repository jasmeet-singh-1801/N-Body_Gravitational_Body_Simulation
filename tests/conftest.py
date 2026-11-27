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
        "force_calculator": "vectorized",   # avoid p3m as it increases runtime dramatically
        "show_progress": False,
    }

@pytest.fixture
def init_n_vars():
    """
    A helper function to convert analytical positions into the n_vars format.
    """
    def _converter(n_vars_analytical):
        pos = n_vars_analytical[:, 0, :, 0]
        mom = n_vars_analytical[:, 1, :, 0]
        
        n_bodies, _, dims, steps = n_vars_analytical.shape
        n_vars_sim = np.zeros((n_bodies, 2, dims, steps))
        n_vars_sim[:, 0, :, 0] = pos
        n_vars_sim[:, 1, :, 0] = mom
        return n_vars_sim
    
    return _converter