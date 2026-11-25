# Gravitational N-Body Simulation

Numerical simulation of the gravitational N-body problem in Python, with
symplectic integrators, real solar system initial data from JPL Horizons, a
P3M force solver for larger N, and plots and animations of the results.

## Origin

This started as a team project for a Computational Sciences course at
Freie Universität Berlin, which I was part of from the start. The state
presented in the course is tagged
[`course-submission`](../../tree/course-submission) and was written by the
whole team. Everything after that tag is my own continued work on it.

## Model

Each body has mass $m_i$, position $q_i$ and momentum $p_i$. The Hamiltonian is

```math
H = \sum_i \frac{\lVert p_i \rVert^2}{2 m_i} - G \sum_{i<j} \frac{m_i m_j}{\lVert q_i - q_j \rVert}
```

and the equations of motion are $\dot q_i = p_i / m_i$ and
$\dot p_i = -\partial H / \partial q_i$.

Distances below `tolerance` are clamped to `tolerance` when forces are
computed. This only prevents division by zero; it is not gravitational
softening.

Optional Plummer softening $\varepsilon$ replaces $r$ by $\sqrt{r^2 + \varepsilon^2}$
in both the forces and the potential energy, so the softened energy is still
conserved. Set it with `"softening"` in a scenario's `integrator_args`
(default 0). It is meant for many-body runs like the galaxy, where close
encounters are not the physics of interest. P3M does not support it yet.

## Features

- Integrators: velocity Verlet (2nd order, symplectic), symplectic Euler
  (1st order, symplectic) and explicit Euler (1st order, for comparison)
- Force calculation: vectorized NumPy, plain loops, Numba, and P3M
  (particle-mesh with FFT plus a short-range correction)
- Scenarios in `assets/`: two-body orbits, figure-8 and other periodic
  three-body orbits, Euler and Lagrange solutions, small planetary systems,
  solar system snapshots from JPL Horizons, and a sparse disk galaxy
- Diagnostics: total energy, kinetic and potential energy, and the phase-space
  volume (Jacobian determinant of the flow)
- Validation against analytic two-body (Kepler) and three-body (Euler,
  Lagrange) solutions

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Saving animations as MP4 needs `ffmpeg`. Without it, a GIF is written instead.

## Usage

From the repository root:

```bash
python scripts/run_simulation.py --list      # scenarios, integrators, force calculators
python scripts/run_simulation.py -s figure-8 -i symplectic-euler
python scripts/run_simulation.py -s disk-galaxy-sparse -f numba --softening 0.05 --no-jacobian
```

| Option | Meaning |
| --- | --- |
| `-s`, `--scenario` | scenario name from `assets/`, or `random` |
| `-i`, `--integrator` | `velocity-verlet`, `symplectic-euler`, `explicit-euler` |
| `-f`, `--force` | `vectorized`, `loop-based`, `numba`, `p3m` |
| `--dt`, `--steps`, `--softening` | override the scenario's values |
| `--perturb` | add a small random perturbation to the initial data |
| `--no-jacobian`, `--no-plots`, `--no-animate`, `--no-show` | skip parts of the output |

Options that are not given fall back to the defaults in
`src/nbody_sim/config.py`.

Other scripts:

| Script | Purpose |
| --- | --- |
| `scripts/visualize_npz.py <file.npz>` | Re-create the plots from saved results (`--no-show`, `--no-animate`) |
| `scripts/run_validation.py` | Compare velocity Verlet with the analytic solutions, including a convergence study |
| `scripts/jacobian_error_analysis.py` | Finite-difference error of the Jacobian determinant against the step size, and phase-space volume per integrator |
| `scripts/benchmark_force_calculators.py` | Time the force calculators for increasing N |
| `scripts/fetch_jpl_scenarios.py` | Download solar system initial conditions from JPL Horizons |
| `scripts/generate_galaxy_disk.py` | Generate the disk galaxy: exponential disk, Toomre-stable random velocities, centre-of-mass frame |

## Outputs

Everything is written to `outputs/`, which is not tracked by git:

- `outputs/results/<scenario>_<integrator>_<force>.npz` with the full
  trajectory, masses, energies and run parameters
- `outputs/plots/<run name>/` with the initial configuration, trajectories,
  phase space and conservation plots
- `outputs/animations/anim_<run name>.mp4`
- `outputs/validation/run_<timestamp>/` from `run_validation.py`

## Tests

```bash
pytest
```

The tests check the integrators against analytic two- and three-body
solutions, conservation of energy, momentum and phase-space volume, the P3M
forces against direct summation, and that all plots are produced.
`tests/test_orbital_prediction.py` downloads data from JPL Horizons and needs
an internet connection.

## Project structure

```
assets/                  scenario files (JSON)
scripts/                 entry points listed above
src/nbody_sim/
    config.py            run settings and constants
    scenarios.py         loading initial conditions
    simulation.py        running a simulation, energy and Jacobian diagnostics
    integrators/         integrators and force calculators (incl. P3M)
    analytics/           analytic solutions and error analysis
    jpl_data/            JPL Horizons download and unit conversion
    graphing.py          plots
    animation.py         3D animation
tests/
```

## Known limitations

- The disk galaxy has only 200 stars, so close passes between single stars
  slowly heat the disk (two-body relaxation). More stars need a faster force
  calculation (Barnes-Hut or parallel Numba).
- `two-fixed-centers` lists bodies that should stay fixed, but fixed bodies are
  currently not supported, so all three bodies move.
- The full trajectory is kept in memory, which limits very long runs.
- The Jacobian diagnostic is expensive for many bodies or long runs. It can be
  turned off with `SKIP_JACOBIAN_COMPUTATION` in `config.py`.
