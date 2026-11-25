"""
Central configuration for the N-body simulation project.
Only constants and default parameters live here.
"""
from pathlib import Path

# =========================
# Physics / simulation
# =========================
G = 1.0
CHOSEN_INTEGRATOR = "velocity-verlet"  # options: "velocity-verlet", "symplectic-euler", "explicit-euler"
FORCE_CALCULATOR = "vectorized"  # options: "vectorized", "loop-based", "p3m", "numba" (if numba is available)

DEFAULT_INTEGRATOR_ARGS = {
    "dt": 1e-2,
    "tolerance": 1e-12,
    "time_steps": 1000,
}
SKIP_JACOBIAN_COMPUTATION = False  # Set to False to compute Jacobian determinants (can be slow for large simulations)
JACOBIAN_MAX_BODIES = 10  # jacobian needs 6N+1 runs per step, skipped above this

# P3M parameters
GRID_SIZE = 32                    # Grid size
CUTOFF = 10                       # controls the cutoff radius for p3m
ALPHA = 1                      # controls the alpha parameter for error functions (smaller values favor PP)
SHOW_P3M_3D_GRID = False          # Set to True displays 3D grid
DEBUG_P3M = False


ADD_PERTURBATION = False  # Whether to add a small random perturbation to initial conditions
PERTURBATIONS = {
    "position": 1e-6,  # relative perturbation magnitude for positions
    "momentum": 1e-6,  # relative perturbation magnitude for momenta
}

# =========================
# Scenario
# =========================
DEFAULT_SCENARIO = "sun-4planet-1moon"

# =========================
# Animation / visualization
# =========================
SHOW_PROGRESS_BAR = True             # Set to True to show progress bars
ANIMATE = True            # If False, it does not animate the simulation
GENERATE_PLOTS = True     # If False, it does not plot the values (used for debugging)

TRAIL_STEPS = 200           # trail length in animation frames
FRAME_STEP = 10              # consider every Nth frame for animation
FPS = 20                    # frames per second (interval = 1000 / FPS ms)
BODIES_PHASE_SPACE = 5      # Number of bodies to show in each phase-space graph (Max recommended: 5)

# =========================
# Input data
# =========================
ASSETS_DIR = Path("assets")

# =========================
# Output paths
# =========================
OUTPUT_DIR = Path("outputs")
ANIMATION_DIR = Path(OUTPUT_DIR) / "animations"
PLOT_DIR = Path(OUTPUT_DIR) / "plots"

# =========================
# SI Constants
# =========================
AU = 1.495978707e11  # meters
SOLAR_MASS = 1.98847e30  # kg
DAY = 86400.0        # seconds
GRAVITATIONAL_CONSTANT = 6.67430e-11  # m^3 kg^-1 s^-2