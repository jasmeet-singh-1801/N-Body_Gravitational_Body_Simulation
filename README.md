# Gravitational N-Body Simulation

[![tests](https://github.com/jasmeet-singh-1801/N-Body_Gravitational_Body_Simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/jasmeet-singh-1801/N-Body_Gravitational_Body_Simulation/actions/workflows/tests.yml)

Bodies that attract each other by gravity, from a three-body figure-eight to the solar system and a galaxy of
5000 stars. Written in Python and Numba, and compared with exact solutions and known physics.

**[See the runs in your browser](https://jasmeet-singh-1801.github.io/portfolio-jasmeet-singh-simulations/projects/nbody/)** (3D replays and a live sandbox)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report/figures_dark/big_galaxy.png">
  <img src="docs/report/figures/big_galaxy.png" alt="5000 stars, coloured by their starting angle, wind up into spirals">
</picture>

*A disk of 5000 stars (Barnes-Hut forces), coloured by starting angle: the inner part turns faster, so the colours wind up.*

## Quick start

Needs Python 3.11 or newer.

```bash
git clone https://github.com/jasmeet-singh-1801/N-Body_Gravitational_Body_Simulation.git
cd N-Body_Gravitational_Body_Simulation
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/run_simulation.py -s figure-8
```

This runs the figure-eight orbit, shows the plots and an animation, and saves everything under `outputs/`.
`python scripts/run_simulation.py --list` shows all scenarios, integrators and force calculators.

## What it can do

| | |
| --- | --- |
| **Integrators** | velocity Verlet, symplectic Euler, explicit Euler (for comparison), Wisdom-Holman for planetary systems, with optional general relativity of the star |
| **Forces** | direct sum on all cores (Numba), NumPy and plain loops for comparison, Barnes-Hut tree, P3M (particle-mesh with FFT) |
| **Scenarios** | two-body orbits, periodic three-body orbits, Euler and Lagrange solutions, small planetary systems, the solar system from JPL Horizons (also with 18 moons), disk galaxies |
| **Diagnostics** | energy, momentum, phase-space volume, Lyapunov exponent, MEGNO chaos indicator |

## How good are the results?

| Check | Expected | This code |
| --- | --- | --- |
| Convergence order of velocity Verlet (Kepler orbit) | 2 | 2.02 |
| Change of phase-space volume over 1000 steps (Verlet) | 0 | 2.8e-9 |
| Mercury's perihelion precession, 4-day step | 525 arcsec per century (converged) ¹ | 525.3 |
| Extra precession from general relativity | 43 arcsec per century | 42.8 |
| Periods of Europa, Ganymede, Callisto, Rhea, Titan | observed values | within 0.1 % |
| Barnes-Hut force against the direct sum, 10 000 bodies | 0 | median error 0.13 % |

¹ The textbook value is 532; here the angle is measured in the reference plane and fitted over 1000 years.

**The integrator decides what you see.** With a 1-day step, velocity Verlet turns Mercury's orbit far too fast and
slowly drives up Mars' eccentricity. Wisdom-Holman gives the right
precession and keeps Mars' orbit bounded with a step four times longer:

![Precession error against time step, and the eccentricity of Mars over 200 000 years, for both integrators](docs/report/figures_dark/precession.png)

**A tree makes large N affordable.** For 10 000 bodies Barnes-Hut needs 34 ms per force evaluation instead of 92 ms,
and its cost grows almost linearly:

![Cost of one force evaluation against N for four methods, and the error of Barnes-Hut against its opening angle](docs/report/figures_dark/barnes_hut.png)

**Is the solar system stable?** Over 50 million years the orbits stay bounded, Mercury's eccentricity reaches 0.26 and
the energy error stays below 6e-8. The study sees only a first sign of chaos, not a measured exponent.

<details>
<summary>More about the chaos measurement</summary>

MEGNO stays at 2 (no chaos visible) with a 4-day step (with and without general relativity) and a 2-day step (with it);
an 8-day step is numerically chaotic (MEGNO 125). This does not rule out the published Lyapunov time of about 5 Myr: the
orbital shear of the tangent vector hides it until about 110 Myr. Its secular part (eccentricity and orbit normal) stays
at 2 for Mercury for 25 Myr, then rises to 2.1-3.0 by 50 Myr.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report/figures_dark/megno.png">
  <img src="docs/report/figures/megno.png" alt="MEGNO of the solar system over 50 million years">
</picture>

</details>

## Usage

```bash
python scripts/run_simulation.py -s figure-8 -i symplectic-euler
python scripts/run_simulation.py -s disk-galaxy-200 -f numba --softening 0.05 --no-jacobian
python scripts/run_simulation.py -s inner-planets-2024-02-01 -i wisdom-holman --no-show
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

Other defaults are in `src/nbody_sim/config.py`. Each run writes to `outputs/`:

- `results/<scenario>_<integrator>_<force>.npz`: trajectory, masses, energies and run parameters
- `plots/<run name>/`: initial configuration, trajectories, phase space and conservation plots
- `animations/anim_<run name>.mp4` (a GIF if `ffmpeg` is not installed)

<details>
<summary>All scripts</summary>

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

</details>

<details>
<summary>Long runs and figures</summary>

A stability run takes hours (50 million years with an 8-day step: 3.6 hours on 4 cores; the time grows with 1 / step).
The same command continues a stopped run from its last checkpoint:

```bash
mkdir -p outputs/stability
nohup python scripts/stability_study.py --years 5e7 --copies 4 --dt-days 4 --gr --no-show > outputs/stability/gr_dt4.log 2>&1 &
```

The figures and every number in them come from one script:

```bash
python docs/report/make_figures.py                       # light
MAKE_FIGURES_DARK=1 python docs/report/make_figures.py   # dark (PNG)
```

It needs `ffmpeg`, a git clone with its tags (the old results are recomputed from the first version) and, for the
stability and MEGNO figures, the runs of `scripts/reproduce.sh stability chaos` (about 20 hours).

</details>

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

## Tests

```bash
pip install -e ".[test]" ruff
pytest               # offline tests, about a minute
pytest -m network    # tests that download data from JPL Horizons
ruff check .
```

The tests compare the integrators with analytic two- and three-body solutions, check conservation of energy, momentum
and phase-space volume, and compare the fast force methods with the direct sum. GitHub Actions runs them on Python 3.11,
3.12 and 3.13 for every push and pull request. `requirements.txt` holds the exact versions they last passed with.

<details>
<summary>Project structure</summary>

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

</details>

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

## Origin

This started as a team project for a Computational Sciences course at Freie Universität Berlin, which I was part of from
the start. The team's version is tagged [`first-version`](https://github.com/jasmeet-singh-1801/N-Body_Gravitational_Body_Simulation/tree/first-version) and was written by the whole
team; everything after that tag is my own continued work. Team members who want to be named here are welcome to open an
issue.

## Contributing

Bug reports and questions are welcome as issues; please open one before a larger change, and run `pytest` and
`ruff check .` before a pull request.

## License

MIT, see [LICENSE](LICENSE).
