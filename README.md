# Gravitational N-Body Simulation

This project implements a numerical simulation of the gravitational N-body problem.
Different initial scenarios and numerical integrators are supported, along with
visualization and diagnostic tools to analyze the system’s behavior.

## Origin

This started as a team project for a Computational Sciences course at
Freie Universität Berlin, which I was part of from the start. The state
presented in the course is tagged
[`course-submission`](../../tree/course-submission) and was written by the
whole team. Everything after that tag is my own continued work on it.

---

## Project Overview

The N-body problem describes the motion of multiple bodies interacting through
gravitational forces. Since no closed-form solution exists for the general case,
numerical integration methods are required.

This project includes:
- Multiple predefined initial scenarios (e.g. figure-8, butterfly)
- Different numerical integrators (Velocity Verlet, Forward Euler)
- Animation of particle trajectories
- Diagnostic plots and numerical energy analysis
- Unit tests that verify basic conservation laws and validate numerical methods against analytical solutions
- Reproducible execution using a virtual environment

---

## Project Structure

├── assets/
│ └── initial_scenarios.json
├── scripts/
│ ├── run_simulation.py
│ └── (post-processing scripts)
├── src/
│ └── nbody_sim/
│   ├── simulation.py
│   ├── scenarios.py
│   ├── animation.py
│   ├── config.py
│   └── analytics/
│       ├── three_body.py
│       └── two_body.py
├── tests/
│   ├── conftest.py
│   ├── test_conservation.py
│   ├── test_exact_solutions.py
│   └── test_special_invariants.py
├── outputs/ # generated locally (not tracked in git)
├── pyproject.toml
└── README.md


---

## Setup

To ensure reproducible results across different systems, the project should be run
inside a Python virtual environment.

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv

source venv/bin/activate
```

### 2. Install dependencies and the project package

```bash
pip install -e .
```

This installs all required dependencies from pyproject.toml and ensures that the
package inside src/ is correctly recognized by Python.

Running the Simulation

From the project root directory, run:
python scripts/run_simulation.py
Simulation parameters such as:

scenario

numerical integrator

time step size

number of time steps

can be configured directly inside scripts/run_simulation.py.

Outputs

After execution, the following outputs are generated locally in the outputs/ directory:

Animations

outputs/animations/<scenario>_<integrator>.mp4

Diagnostic plots

Momenta vs. position plots

Energy (Hamiltonian, kinetic, potential) plots

Numerical results

outputs/results/<scenario>_<integrator>.npz

The .npz file contains the full simulation state and metadata (e.g. time array,
positions, momenta, masses, and energies), allowing further analysis and plotting
without rerunning the simulation.

---

## Testing
A suite of tests have been defined to verify that the numerical integrator schemes used
conform to conservation laws and constraints or invariants specific to certain configurations.

To run the test suite: 
```bash
pytest -v
```
---

## Notes

The outputs/ directory is generated locally and should not be committed to git.

If you encounter errors such as ModuleNotFoundError: numpy, make sure the virtual
environment is activated:
source venv/bin/activate

## Approximated Force Field

Algorithmic Complexity

Direct pairwise force evaluation computes gravitational interactions between all particle pairs.
For N particles this requires N(N-1)/2 pair computations.
Therefore the runtime scales as:

Direct method complexity: O(N^2)

This behavior is confirmed by our benchmark results.
When N is doubled, the runtime increases approximately by a factor of 4.
Example from our measurements:

N = 400 → 0.24 s
N = 800 → 0.97 s
N = 1600 → 3.95 s

This quadratic growth clearly demonstrates O(N^2) scaling.

Particle-Particle Particle-Mesh (P3M)

The P3M method splits the gravitational force into:

Long-range part (computed on a mesh using FFT)

Short-range correction (computed directly between nearby particles)

The mesh (PM) part is computed using FFT-based convolution on a fixed grid.
The computational cost is approximately:

PM complexity: O(M log M)

where M is the number of grid cells.

The short-range particle-particle correction only considers neighbors within a cutoff radius r_cut.
For a fixed cutoff and roughly uniform distribution, the number of neighbors per particle remains approximately constant.

Therefore:

Short-range PP complexity: O(N)

Overall, for fixed grid resolution, the P3M runtime grows much slower than O(N^2) and behaves close to linear for large N.

Our benchmark results:

N = 100 → Direct: 0.015 s | P3M: 0.17 s
N = 200 → Direct: 0.060 s | P3M: 0.16 s
N = 400 → Direct: 0.24 s | P3M: 0.16 s
N = 800 → Direct: 0.97 s | P3M: 0.17 s
N = 1600 → Direct: 3.95 s | P3M: 0.21 s

We observe:

Direct method grows quadratically.

P3M remains nearly constant for increasing N (for fixed grid size).

For sufficiently large N, P3M is significantly faster than the direct method.

Kernel Splitting (PME-style, without periodic boundaries)

To avoid double-counting short-range interactions, the gravitational kernel 1/r is split into two parts:

1/r = erf(alpha * r)/r + erfc(alpha * r)/r

Where:

The mesh (PM) computes the long-range part using erf(alpha * r)

The short-range PP correction uses erfc(alpha * r)

Interactions are restricted to r < r_cut in the PP part

Since periodic boundary conditions are not used in this project,
the FFT-based convolution is implemented using zero-padding (domain doubling)
to avoid wrap-around artifacts and approximate open-boundary conditions.

Overview of Fast N-Body Algorithms

Barnes–Hut Tree:

Hierarchical clustering

Distant particle groups approximated by center of mass

Complexity: O(N log N)

Fast Multipole Method (FMM):

Uses multipole expansions

Nearly linear complexity: O(N)

More complex to implement

Particle-Mesh (PM):

Computes forces on a grid via FFT

Efficient for large-scale long-range interactions

Particle-Particle Particle-Mesh (P3M):

Combines PM (long-range) and PP (short-range)

Improves accuracy while maintaining good performance