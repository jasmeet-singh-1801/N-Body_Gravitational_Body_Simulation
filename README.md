# Gravitational N-Body Simulation

Numerical simulation of the gravitational N-body problem in Python, with
symplectic integrators, real solar system initial data from JPL Horizons, a
Barnes-Hut tree code and a P3M solver for larger N, and plots and animations of the results.
The results are compared with exact solutions and known physics, and a
study measures how stable the solar system is over 50 million years.

![5000 stars, coloured by their starting angle, wind up into spirals](docs/report/figures/big_galaxy.png)

A disk of 5000 stars (Barnes-Hut forces), coloured by starting angle: the inner part turns faster.

It is meant for readers who want to see how integrators, force methods and chaos measurements behave in
practice, and assumes Newtonian mechanics and basic numerical methods (time stepping, convergence order).

## Results

- Velocity Verlet converges with order 2 against the exact Kepler orbit, and the Euler and Lagrange
  three-body solutions break up as their stability theory predicts.
- Wisdom-Holman gives Mercury's Newtonian perihelion precession as 525 arcsec per century, the same
  at a 4-day and a 2-day step; with general relativity it becomes 568 (theory adds 43). The classical value is
  532; the angle here is measured in the reference plane and fitted over 1000 years.
- The periods of Europa, Ganymede, Callisto, Rhea and Titan in the moons scenario agree with the
  observed ones to 0.1%.
- Solar system over 50 million years (Wisdom-Holman, 4-day step): the orbits stay bounded, Mercury's
  eccentricity reaches 0.26 and the energy error stays below 6e-8. MEGNO stays at 2 (no chaos visible) with
  a 4-day step (with and without general relativity) and a 2-day step (with it); an 8-day step is numerically chaotic (MEGNO 125).
  This does not rule out the published Lyapunov time of about 5 Myr: the orbital shear of the tangent vector
  hides it until about 110 Myr. Its secular part (eccentricity and orbit normal) stays at 2 for Mercury
  for 25 Myr, then rises to 2.1-3.0 by 50 Myr: a first sign of chaos, not yet a measured exponent.

## Origin

This started as a team project for a Computational Sciences course at
Freie Universität Berlin, which I was part of from the start. The team's
version is tagged [`first-version`](../../tree/first-version) and was written by the
whole team. Everything after that tag is my own continued work on it.
Team members who want to be named here are welcome to open an issue.

## Model

Each body has mass $m_i$, position $q_i$ and momentum $p_i$. The Hamiltonian is

$$
H = \sum_i \frac{\lVert p_i \rVert^2}{2 m_i} - G \sum_{i < j} \frac{m_i m_j}{\lVert q_i - q_j \rVert}
$$

The equations of motion are:

$$
\dot{q}_i = \frac{p_i}{m_i}, \qquad \dot{p}_i = -\frac{\partial H}{\partial q_i}
$$

Distances below `tolerance` are clamped to `tolerance` when forces are
computed. This only prevents division by zero; it is not gravitational
softening.

With `light_speed` set, Wisdom-Holman adds the general-relativistic potential of the
central body, $-3 (G M)^2 / (c^2 r^2)$ per unit mass (Nobili & Roxburgh 1986). It
depends on positions only, so the method stays symplectic, and averaged over an
orbit it gives the relativistic perihelion advance $6 \pi G M / (c^2 a (1 - e^2))$.

Optional Plummer softening $\varepsilon$ replaces $r$ by $\sqrt{r^2 + \varepsilon^2}$
in both the forces and the potential energy, so the softened energy is still
conserved. Set it with `"softening"` in a scenario's `integrator_args`
(default 0). It is meant for many-body runs like the galaxy, where close
encounters are not the physics of interest. P3M does not support it yet.

## Features

- Integrators: velocity Verlet (2nd order, symplectic), symplectic Euler
  (1st order, symplectic), explicit Euler (1st order, for comparison) and
  Wisdom-Holman (2nd order, symplectic, exact Kepler orbits around a dominant
  star; for planetary systems, error smaller by about the planet/star mass ratio;
  optional general relativity of the star)
- Force calculation: Numba direct sum on all cores (default; for few bodies the whole
  time loop is compiled), vectorized NumPy, plain loops, a Barnes-Hut octree
  (O(N log N), opening angle in `config.py`), and P3M
  (particle-mesh with FFT plus a short-range correction)
- Scenarios in `assets/`: two-body orbits, figure-8 and other periodic
  three-body orbits, Euler and Lagrange solutions, small planetary systems,
  solar system snapshots from JPL Horizons (also with the Moon and 17 moons of
  Jupiter and Saturn), and disk galaxies with 200 stars
  and 5000 stars (the large one uses Barnes-Hut)
- Diagnostics: total energy, kinetic and potential energy, and the phase-space
  volume (Jacobian determinant of the flow)
- Validation against analytic two-body (Kepler) and three-body (Euler,
  Lagrange) solutions
- Largest Lyapunov exponent from the tangent map of Wisdom-Holman, checked
  against complex-step derivatives; long runs continue from checkpoints
- MEGNO chaos indicator of the full tangent vector and of its secular part
- Plots and animations add a zoomed panel for a moon around its planet (found
  automatically: inside the planet's Hill radius), e.g. the Moon around Earth

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

`requirements.txt` pins the exact versions the tests last passed with
(`pip install -r requirements.txt && pip install -e . --no-deps`).

Saving animations as MP4 needs `ffmpeg`. Without it, a GIF is written instead.

## Usage

From the repository root:

```bash
python scripts/run_simulation.py --list      # scenarios, integrators, force calculators
python scripts/run_simulation.py -s figure-8 -i symplectic-euler
python scripts/run_simulation.py -s disk-galaxy-200 -f numba --softening 0.05 --no-jacobian
```

| Option | Meaning |
| --- | --- |
| `-s`, `--scenario` | scenario name from `assets/`, or `random` |
| `-i`, `--integrator` | `velocity-verlet`, `symplectic-euler`, `explicit-euler`, `wisdom-holman` |
| `-f`, `--force` | `vectorized`, `loop-based`, `numba`, `barnes-hut`, `p3m` (default: the scenario's choice) |
| `--dt`, `--steps`, `--softening` | override the scenario's values |
| `--save-every N` | integrate with `dt` but store only every N-th state (less memory) |
| `--perturb` | add a small random perturbation to the initial data |
| `--no-jacobian`, `--no-plots`, `--no-animate`, `--no-show` | skip parts of the output |

Options that are not given fall back to the defaults in
`src/nbody_sim/config.py`.

A run of the figure-8 orbit (`--no-show --no-animate`) prints:

```
scenario=figure-8 integrator=velocity-verlet force=numba steps=1001 {'dt': 0.0063259, 'save_every': 1, 'tolerance': 1e-12}
  Running Velocity Verlet...
[OK] Saved numerical results to: outputs/results/figure_8_velocity_verlet_numba.npz
[1/5] Initial system configuration
...
Figures saved to outputs/plots/figure_8_velocity_verlet_numba
```

Scenario names were changed to one style (e.g. `inner-planets-2024-02-01`,
`star-3planets-moon`); the old names (`inner_solar_system_20240201`,
`sun-4planet-1moon`, ...) are still accepted.

Other scripts:

| Script | Purpose |
| --- | --- |
| `scripts/visualize_npz.py <file.npz>` | Re-create the plots from saved results (`--no-show`, `--no-animate`) |
| `scripts/run_validation.py` | Compare velocity Verlet with the analytic solutions, including a convergence study |
| `scripts/jacobian_error_analysis.py` | Finite-difference error of the Jacobian determinant against the step size, and phase-space volume per integrator |
| `scripts/benchmark_force_calculators.py` | Time the force calculators for small N |
| `scripts/check_scenarios.py` | Run every scenario and check energy, momentum, angular momentum and (periodic orbits) closure |
| `scripts/scaling_study.py` | Cost against N up to 100000 with fitted slopes, Barnes-Hut accuracy against theta |
| `scripts/fetch_jpl_scenarios.py` | Download solar system initial conditions from JPL Horizons |
| `scripts/stability_study.py` | Largest Lyapunov exponent of the solar system against small perturbations (Benettin method, Wisdom-Holman; `--gr` for general relativity) |
| `scripts/chaos_indicators.py` | MEGNO of every saved stability run (full tangent vector and secular part) |
| `scripts/export_web.py` | Export runs, numbers and figures to the portfolio site |
| `scripts/generate_galaxy_disk.py` | Generate the disk galaxy: exponential disk, Toomre-stable random velocities, centre-of-mass frame |
| `scripts/reproduce.sh [stages]` | Every run and analysis behind the results, resumable (`checks stability chaos bench report`) |

## Outputs

Everything is written to `outputs/`, which is not tracked by git:

- `outputs/results/<scenario>_<integrator>_<force>.npz` with the full
  trajectory, masses, energies and run parameters
- `outputs/plots/<run name>/` with the initial configuration, trajectories,
  phase space and conservation plots
- `outputs/animations/anim_<run name>.mp4`
- `outputs/validation/run_<timestamp>/` from `run_validation.py`

Long stability runs take hours (50 million years with an 8-day step took 3.6 hours on 4 cores; the time grows with 1 / step):

```bash
nohup python scripts/stability_study.py --years 5e7 --copies 4 --dt-days 4 --gr --no-show > outputs/stability/gr_dt4.log 2>&1 &
```

Run the same command again to continue a stopped run from its last checkpoint.

## Figures

```bash
python docs/report/make_figures.py                       # figures and their numbers
MAKE_FIGURES_DARK=1 python docs/report/make_figures.py   # dark versions (PNG)
```

The script needs `ffmpeg`, a git clone with its tags (the old results are recomputed from the tagged first version)
and, for the stability and MEGNO figures, the saved runs of `scripts/reproduce.sh stability chaos` (about 20 hours).
`make_figures.py` also writes every number it computes to `outputs/report_numbers.json`, which the website reads.

## Tests

```bash
pip install -e ".[test]"
pytest               # offline tests
pytest -m network    # tests that download data from JPL Horizons
ruff check .         # linter, settings in pyproject.toml
```

The tests check the integrators against analytic two- and three-body
solutions, conservation of energy, momentum and phase-space volume, the P3M
forces against direct summation, and that all plots are produced. The offline
tests run on GitHub Actions for Python 3.11 to 3.13 on every push.

## Project structure

```
assets/                  scenario files (JSON)
scripts/                 entry points listed above
src/nbody_sim/
    config.py            run settings and constants
    scenarios.py         loading initial conditions
    simulation.py        running a simulation, energy and Jacobian diagnostics
    integrators/         integrators and force calculators (incl. Barnes-Hut, P3M)
    galaxy.py            disk galaxy initial conditions
    analytics/           analytic solutions and error analysis
    jpl_data/            JPL Horizons download and unit conversion
    graphing.py          plots
    animation.py         3D animation
tests/
docs/report/             figures and the script that makes them
```

## Known limitations

- In the 200-star disk galaxy, close passes between single stars slowly heat
  the disk (two-body relaxation); the 5000-star version with Barnes-Hut is
  much less affected.
- Wisdom-Holman is accurate for planets around a dominant star, not for a moon
  around its planet; the stability study uses the Earth-Moon barycentre.
- Planets are point masses: without Jupiter's and Saturn's flattening, the
  innermost moons orbit up to 1.5% too slowly (Metis 1.5%, Mimas 0.5%, Io 0.13%).
- General relativity covers only the central star, to first order.
- The stored trajectory is kept in memory. For long runs with a small `dt`, use
  `save_every` to store only every n-th state.
- The Jacobian diagnostic is expensive for many bodies or long runs. It can be
  turned off with `SKIP_JACOBIAN_COMPUTATION` in `config.py`.

## Contributing and contact

Bug reports and questions are welcome as GitHub issues. For larger changes, please open an issue first.
Before a pull request, run `pytest` and `ruff check .` (see [Tests](#tests)).

## License

MIT, see [LICENSE](LICENSE).
