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
FORCE_CALCULATOR = "numba"  # options: "numba" (fastest direct sum), "vectorized", "loop-based", "barnes-hut", "p3m"

DEFAULT_INTEGRATOR_ARGS = {
    "dt": 1e-2,
    "tolerance": 1e-12,
    "time_steps": 1000,
}
SKIP_JACOBIAN_COMPUTATION = False  # Set to False to compute Jacobian determinants (can be slow for large simulations)
JACOBIAN_MAX_BODIES = 10  # jacobian needs 12N+1 runs per step, skipped above this
JACOBIAN_MAX_WORK = 2_000_000  # skipped if steps * save_every * (12N+1) is larger (about a minute)

# P3M parameters
GRID_SIZE = None                  # grid points per side for P3M's long-range part; None: chosen from N
P3M_GRID_SIZES = (16, 24, 32, 48, 64, 96, 128)  # sizes the automatic choice picks from (FFT friendly)
P3M_CUTOFF_CELLS = 6              # short-range cutoff r_cut in grid cells
P3M_ALPHA_RCUT = 2.5              # alpha * r_cut; erfc(2.5) = 4e-4 of the short-range part is cut off
SHOW_P3M_3D_GRID = False          # Set to True displays 3D grid

# Barnes-Hut parameters
BH_THETA = 0.5      # opening angle: a cell of side s at distance r is one point mass if s / r < theta
BH_LEAF_SIZE = 8    # bodies per leaf before it is split
BH_MAX_DEPTH = 40   # deepest tree level; coincident bodies share a leaf there
BH_REMOVE_NET_FORCE = True  # the tree breaks Newton's third law; subtract the spurious net force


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
ANIMATION_FRAMES = 400       # about this many frames per animation (20 s at 20 fps)
FPS = 20                    # frames per second (interval = 1000 / FPS ms)
BODIES_PHASE_SPACE = 5      # Number of bodies to show in each phase-space graph (Max recommended: 5)

# =========================
# Input data
# =========================
# found from this file, so it works from any working directory (src/nbody_sim/config.py -> repo root)
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"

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
DAY = 86400.0        # seconds
GRAVITATIONAL_CONSTANT = 6.67430e-11  # m^3 kg^-1 s^-2