"""
Is the solar system stable against small random perturbations of the initial data?

The real solar system (JPL data, Earth and Moon combined into their barycentre) is integrated together
with a copy in which every planet is moved by `--delta` AU in a random direction. The growth of their
separation is measured with the renormalisation method of Benettin et al. (1980), which gives the
finite-time largest Lyapunov exponent lambda(t). With Wisdom-Holman the copy is replaced by the tangent
vector of the reference orbit (complex-step differentiation): two separate orbits pick up independent
round-off in the semi-major axis, which the orbital shear turns into false exponential growth (Mercury
alone gave a Lyapunov time of a few thousand years).
- regular (quasi-periodic) motion: lambda(t) keeps falling, roughly like ln(t) / t,
- chaos: lambda(t) levels off; 1 / lambda is the Lyapunov time.
A plain distance between two runs is not used: the perturbation changes the orbital periods slightly,
so the planets drift apart linearly along their orbits even when the motion is regular.
Each copy (a different random perturbation) runs in its own process. The osculating semi-major axes and
eccentricities of the reference run are stored too.
Integrator: Wisdom-Holman with dt = 4 days (Mercury's perihelion precession converges to about 525
arcsec per century; velocity Verlet with dt = 1 day gave a false precession 1000 times larger, which
drove Mars' eccentricity to 0.45 within 1 Myr).
Model limits: point masses, Earth and Moon as one body. General relativity of the Sun only with --gr
(potential -3 (G M_sun)^2 / (c^2 r^2), adds Mercury's 43 arcsec per century).

Usage:
    python scripts/stability_study.py --years 1e6 --copies 4
    python scripts/stability_study.py --years 5e7 --copies 4 --no-show
    python scripts/stability_study.py --years 5e7 --copies 4 --gr --no-show
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nbody_sim import scenarios
from nbody_sim.analytics import stability
from nbody_sim.config import DAY, GRAVITATIONAL_CONSTANT, SPEED_OF_LIGHT
from nbody_sim.integrators.wisdom_holman import relativity
from nbody_sim.simulation import total_energy

OUT = Path("outputs/stability")


def setup(scenario):
    scenario = scenarios.resolve_name(scenario)
    raw = None
    n_vars, m, args = scenarios.consult_scenario(scenario)
    names = list(scenarios.body_names(scenario))
    for path in sorted(Path(scenarios.config.ASSETS_DIR).glob("jpl_data_*.json")):
        sc = json.loads(path.read_text())["scenarios"].get(scenario)
        if sc:
            raw = sc
    unit_years = np.sqrt(raw["length_scale"] ** 3 / (GRAVITATIONAL_CONSTANT * raw["mass_scale"])) / DAY / 365.25
    light_speed = SPEED_OF_LIGHT * unit_years * 365.25 * DAY / raw["length_scale"]   # in model units
    state = n_vars[..., 0].copy()
    if "earth" in names and "moon" in names:
        e, mo = names.index("earth"), names.index("moon")
        m, state = stability.merge_bodies(m, state, e, mo)
        names = [n for n in names if n != "moon"]
        names[min(e, mo)] = "earth-moon"
    return m, state, names, args, unit_years, light_speed


def run_one(job):
    m, state, deviation, n_intervals, steps, dt, tolerance, integrator, copy, checkpoint, unit_years, gr = job
    if integrator != "wisdom-holman":
        if gr:
            raise ValueError("--gr needs wisdom-holman")
        return stability.lyapunov_benettin(m, state, deviation, n_intervals, steps, dt, tolerance, integrator)

    def progress(done, lam):
        print(f"  copy {copy}: {done * steps * dt * unit_years / 1e6:.0f} Myr, lambda {lam / unit_years * 1e6:.3g} per Myr",
              flush=True)

    # checkpoint every 1000 intervals (1 Myr by default): a stopped run continues where it was
    return stability.lyapunov_variational(m, state, deviation, n_intervals, steps, dt, tolerance,
                                          checkpoint=str(checkpoint), progress=progress, gr=gr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--scenario", default="solar-system-2024-02-01")
    parser.add_argument("--years", type=float, default=1e6)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--delta", type=float, default=1e-8, help="perturbation of every planet in AU")
    parser.add_argument("--interval", type=float, default=1000.0, help="years between renormalisations")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--integrator", default="wisdom-holman", choices=["wisdom-holman", "velocity-verlet"])
    parser.add_argument("--dt-days", type=float, default=4.0, help="time step in days (verlet needs about 0.01)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gr", action="store_true", help="add general relativity of the Sun (wisdom-holman only)")
    parser.add_argument("--no-show", action="store_true")
    opts = parser.parse_args()

    m, state, names, args, unit_years, light_speed = setup(opts.scenario)
    gr = relativity(1.0, m[int(np.argmax(m))], light_speed) if opts.gr else 0.0
    dt = opts.dt_days / (unit_years * 365.25)
    steps = max(1, round(opts.interval / unit_years / dt))
    n_intervals = max(1, round(opts.years / (steps * dt * unit_years)))
    t_years = np.arange(n_intervals + 1) * steps * dt * unit_years

    rng = np.random.default_rng(opts.seed)
    deviations = [stability.perturb(m, state, opts.delta, rng) - state for _ in range(opts.copies)]
    print(f"{len(names)} bodies ({', '.join(names)}), {t_years[-1]:.3g} years, dt = {dt * unit_years * 365.25:.2f} days,"
          f" {opts.copies} copies moved by {opts.delta:g} AU, renormalised every {opts.interval:g} years,"
          f" {opts.workers} processes" + (", with general relativity" if gr else ""))
    run_dir = OUT / f"{opts.scenario}_{t_years[-1]:.0e}y_{opts.copies}copies_dt{opts.dt_days:g}d_{opts.integrator}{'_gr' if gr else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = [run_dir / f"copy{k}.checkpoint.npz" for k in range(opts.copies)]
    if any(c.exists() for c in checkpoints):
        print(f"continuing from the checkpoints in {run_dir}")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        results = list(pool.map(run_one, [(m, state, d, n_intervals, steps, dt, args["tolerance"], opts.integrator,
                                           k, checkpoints[k], unit_years, gr) for k, d in enumerate(deviations)]))
    print(f"runs done in {time.perf_counter() - t0:.0f} s")

    lam = np.array([r[0] for r in results]) / unit_years        # per year, (copies, intervals)
    secular = np.array([r[2] for r in results]) if opts.integrator == "wisdom-holman" else None  # (copies, intervals, planets)
    ref = np.moveaxis(results[0][1], 0, -1)                     # (N, 2, 3, intervals + 1)
    a, e = stability.heliocentric_elements(ref, m)
    h, _, _ = total_energy(ref, m, ref.shape[-1])
    sun = int(np.argmax(m))
    if gr:  # the relativistic potential belongs to the conserved energy
        r2 = np.sum((np.delete(ref[:, 0], sun, 0) - ref[sun, 0]) ** 2, axis=1)
        h = h - gr * np.sum(np.delete(m, sun)[:, None] / r2, axis=0)
    energy_error = float(np.abs(h - h[0]).max() / abs(h[0]))

    half = n_intervals // 2 - 1
    summary = {"years": float(t_years[-1]), "copies": opts.copies, "delta_au": opts.delta,
               "interval_years": opts.interval, "relativity": bool(gr), "dt_days": opts.dt_days, "bodies": names, "max_energy_error": energy_error,
               "lambda_per_myr": (lam[:, -1] * 1e6).tolist(),
               "lambda_ratio_end_to_half": (lam[:, -1] / lam[:, half]).tolist(),
               "planets": {n: {"a_range_au": [float(a[i].min()), float(a[i].max())],
                               "e_range": [float(e[i].min()), float(e[i].max())]}
                           for i, n in enumerate(names[1:], start=1)}}
    np.savez_compressed(run_dir / "runs.npz", t_years=t_years, masses=m, names=np.array(names),
                        lam_per_year=lam, reference=ref, a=a, e=e,
                        **({"secular_log": secular} if secular is not None else {}))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for c in checkpoints:  # the results are saved, the checkpoints are no longer needed
        c.unlink(missing_ok=True)

    print(f"max relative energy error {energy_error:.1e}")
    for k in range(opts.copies):
        ratio = lam[k, -1] / lam[k, half]
        verdict = ("still falling like 1/t (dominated by orbital shear, see the secular measure)"
                   if ratio < 0.7 else f"levelling off: Lyapunov time about {1 / lam[k, -1] / 1e6:.3g} Myr")
        print(f"copy {k}: lambda = {lam[k, -1] * 1e6:.3g} per Myr, lambda(end) / lambda(half) = {ratio:.2f}"
              f" (regular ~0.5, chaos ~1) -> {verdict}")
    if secular is not None and t_years[-1] < 2e6:
        print("secular measure: run too short for a verdict (secular periods reach about 1 Myr), use --years 2e6 or more")
    elif secular is not None:
        # growth rate of ln|delta e, delta h| over the second half, largest over the planets. Regular motion grows
        # like ln t (secular phase shear), rate about ln 2 / (T / 2); chaos with Lyapunov time tau gives 1 / tau
        # once it is larger than the shear part
        second = slice(half + 1, None)
        t_myr = t_years[1:][second] / 1e6
        regular = np.log(2) / (t_years[-1] / 2e6)
        print(f"secular measure, growth rate over the second half (regular ~{regular:.3g} per Myr, chaos ~1 / tau):")
        for k in range(opts.copies):
            rates = [np.polyfit(t_myr, secular[k, second, i], 1)[0] for i in range(secular.shape[2])]
            i = int(np.argmax(rates))
            verdict = "like regular motion" if rates[i] < 3 * regular else "faster than regular: possible chaos"
            print(f"  copy {k}: {max(rates):.3g} per Myr ({names[i + 1]}) -> {verdict}")
    print(f"{'planet':11s} {'a min':>8s} {'a max':>8s} {'e min':>7s} {'e max':>7s}")
    for n, s in summary["planets"].items():
        print(f"{n:11s} {s['a_range_au'][0]:8.4f} {s['a_range_au'][1]:8.4f} {s['e_range'][0]:7.4f} {s['e_range'][1]:7.4f}")
    plot(t_years, lam, e, names, run_dir, show=not opts.no_show, secular=secular)
    print(f"saved {run_dir}")


def plot(t, lam, e, names, run_dir, show, secular=None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3 if secular is not None else 2, figsize=(19 if secular is not None else 13, 4.6))
    for k in range(lam.shape[0]):
        axes[0].loglog(t[1:], lam[k] * 1e6, lw=1, label=f"copy {k}")
    ref = lam[:, 0].mean() * 1e6 * t[1] / t[1:]
    axes[0].loglog(t[1:], ref, "k--", lw=0.8, label=r"$\propto 1/t$ (regular)")
    axes[0].set_xlabel("years")
    axes[0].set_ylabel(r"$\lambda(t)$ (1 / Myr)")
    axes[0].set_title("Finite-time Lyapunov exponent")
    axes[0].legend(fontsize=7)
    for i, name in enumerate(names[1:], start=1):
        axes[1].plot(t / 1e6, e[i], lw=0.7, label=name)
    axes[1].set_xlabel("million years")
    axes[1].set_ylabel("eccentricity")
    axes[1].set_title("Eccentricity of each planet (reference run)")
    axes[1].legend(fontsize=7, ncol=2)
    if secular is not None:
        for i, name in enumerate(names[1:]):
            axes[2].plot(t[1:] / 1e6, secular[0, :, i], lw=0.7, label=name)
        axes[2].set_xlabel("million years")
        axes[2].set_ylabel(r"$\ln |\delta e, \delta \hat h|$")
        axes[2].set_title("Tangent vector in e and orbit normal (copy 0)")
        axes[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(run_dir / "stability.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
