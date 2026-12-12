"""
Export runs for the web viewer of the portfolio site: positions in the centre-of-mass frame as 16-bit
integers (x / extent * 32767, about 3e-5 of the system size, enough to draw), one binary file per run,
and manifest.json with names, masses, time per frame and the relative energy error per frame.

Usage:
    python scripts/export_web.py --out ../portfolio-site/public/data/nbody
    python scripts/export_web.py --out ../portfolio-site/public/data/nbody --only figure-8 disk-galaxy-200
    python scripts/export_web.py --report-to ../portfolio-site --only none

--report-to also copies the report's numbers (outputs/report_numbers.json, written by docs/report/make_figures.py;
the same values as numbers.tex) and its figures as PNG, so the website never has hand-copied numbers.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from nbody_sim import config, scenarios
from nbody_sim.animation import com_positions
from nbody_sim.jpl_data import MOON_OF
from nbody_sim.simulation import INTEGRATORS, total_energy

FRAMES = 2400       # one frame per day for the 5-year solar system runs (the Moon needs ~27 per orbit)
ENERGY_POINTS = 600  # the energy curve is drawn small, fewer points keep manifest.json short
MAX_BYTES = 5e6
ALL_FRAMES = {"solar-system-moons"}  # Metis orbits in 0.29 days: keep every stored state (0.01 day)

PERIODIC = "Periodic three-body orbits"
EXACT = "Exact solutions and their stability"
SMALL = "Small planetary systems"
JPL = "Solar system from JPL Horizons"
GALAXY = "Galaxies"

# id, scenario, group, integrator, force, stored steps (None: the scenario's), step factor, description
RUNS = [
    ("figure-8", "figure-8", PERIODIC, "velocity-verlet", "numba", None, 1,
     "Three equal masses chasing each other on one figure-eight curve (Chenciner & Montgomery 2000), one period."),
    ("butterfly-1", "butterfly-1", PERIODIC, "velocity-verlet", "numba", None, 1,
     "Butterfly I, a periodic orbit of three equal masses (Suvakov & Dmitrasinovic 2013), one period."),
    ("broucke-r1", "broucke-r1", PERIODIC, "velocity-verlet", "numba", None, 1,
     "Broucke R1, a periodic orbit of three equal masses (Broucke 1975), one period."),
    ("dragonfly", "dragonfly", PERIODIC, "velocity-verlet", "numba", None, 1,
     "Dragonfly, a periodic orbit from the Suvakov-Dmitrasinovic catalogue, one full period."),
    ("skinny-pineapple", "skinny-pineapple", PERIODIC, "velocity-verlet", "numba", None, 1,
     "A test case with a close encounter at t = 1.135: how the integrator copes with a near collision."),
    ("euler-collinear", "euler-collinear", EXACT, "velocity-verlet", "numba", 3001, 1,
     "Euler's exact collinear solution: unstable, round-off grows 1.6e8 times per period and the line breaks."),
    ("lagrange-triangle", "lagrange-triangle", EXACT, "velocity-verlet", "numba", 5001, 1,
     "Lagrange's equilateral solution with masses 10, 2, 5: unstable for these masses (Routh's criterion); it holds for about 7 periods, then breaks up."),
    ("two-fixed-centres", "two-fixed-centres", EXACT, "velocity-verlet", "numba", None, 1,
     "A test mass moving around two fixed centres, an integrable problem (Euler's integral)."),
    ("eccentric-binary", "eccentric-binary", SMALL, "velocity-verlet", "numba", 3001, 1,
     "Two equal stars on an eccentric orbit (e = 0.58) in a tilted plane, about two periods."),
    ("star-planet", "star-planet", SMALL, "velocity-verlet", "numba", 2001, 1,
     "A star and one planet on an eccentric orbit (e = 0.42); the star wobbles around the common centre of mass."),
    ("planet-moon", "planet-moon", SMALL, "velocity-verlet", "numba", None, 1,
     "A planet with a light moon on an almost circular orbit (e = 0.013)."),
    ("star-3planets", "star-3planets", SMALL, "velocity-verlet", "numba", 4001, 1,
     "A star with three planets that pull on each other."),
    ("star-3planets-moon", "star-3planets-moon", SMALL, "velocity-verlet", "numba", 4001, 1,
     "The same three planets, the outer one with a moon."),
    ("star-3planets-moon-opposite", "star-3planets-moon-opposite", SMALL, "velocity-verlet", "numba", 4001, 1,
     "As before, with planet 2 starting on the other side of the star."),
    ("inner-planets", "inner-planets-2024-02-01", JPL, "velocity-verlet", "numba", None, 1,
     "Sun, Mercury, Venus, Earth, Moon and Mars from JPL Horizons, 5 years from 2024-02-01."),
    ("outer-planets", "outer-planets-2024-02-01", JPL, "wisdom-holman", "numba", 6001, 10,
     "Sun and the giant planets, 165 years (one orbit of Neptune), Wisdom-Holman with a 10-day step."),
    ("solar-system", "solar-system-2024-02-01", JPL, "velocity-verlet", "numba", None, 1,
     "The Sun, all eight planets and the Moon from JPL Horizons, 5 years from 2024-02-01. At this scale the inner planets sit next to the Sun (scroll to zoom in) and the outer ones move slowly: Neptune needs 165 years for one orbit."),
    ("solar-system-moons", "solar-system-moons-2024-02-01", JPL, "velocity-verlet", "numba", None, 1,
     "The planets with the Moon; Jupiter's four Galilean moons, its four small inner moons and Himalia; Saturn's "
     "eight major moons. 90 days from 2024-02-01 with a step of 3.6 minutes (Metis circles Jupiter in 7 hours). Both planets have many more known moons, but "
     "the others are a few km across and mostly far out on orbits of one to three years: too light to move "
     "anything, and for most no mass is known. The periods agree with the observed ones within 0.2% from Io and "
     "Tethys outwards; the closest moons are up to 1.5% slow, because the planets are point masses here and "
     "their flattening is left out."),
    ("inner-planets-2026", "inner-planets-2026-03-01", JPL, "velocity-verlet", "numba", None, 1,
     "The inner planets and the Moon, 5 years from 2026-03-01."),
    ("outer-planets-2026", "outer-planets-2026-03-01", JPL, "wisdom-holman", "numba", 6001, 10,
     "The giant planets, 165 years from 2026-03-01, Wisdom-Holman with a 10-day step."),
    ("solar-system-2026", "solar-system-2026-03-01", JPL, "velocity-verlet", "numba", None, 1,
     "The whole solar system, 27 years from 2026-03-01: about two orbits of Jupiter, one of Saturn. Scroll to zoom in on the inner planets."),
    ("disk-galaxy-200", "disk-galaxy-200", GALAXY, "velocity-verlet", "numba", None, 1,
     "Exponential disk of 200 stars around a central mass, direct summation with softening."),
    ("disk-galaxy-5000", "disk-galaxy-5000", GALAXY, "velocity-verlet", "barnes-hut", None, 1,
     "5000 stars with the Barnes-Hut tree code: spiral structure from differential rotation."),
]


# names shown on the website (the scenario name stays visible there as the reference to the code)
LABELS = {
    "figure-8": "Figure-eight choreography",
    "butterfly-1": "Butterfly I orbit",
    "broucke-r1": "Broucke R1 orbit",
    "dragonfly": "Dragonfly orbit",
    "skinny-pineapple": "Near-collision orbit (test case)",
    "euler-collinear": "Euler's collinear solution",
    "lagrange-triangle": "Lagrange's equilateral triangle",
    "two-fixed-centres": "Problem of two fixed centres",
    "eccentric-binary": "Eccentric binary star",
    "star-planet": "Kepler problem: star and planet",
    "planet-moon": "Planet and moon",
    "star-3planets": "Star with three planets",
    "star-3planets-moon": "Three planets, one with a moon",
    "star-3planets-moon-opposite": "Three planets and a moon, opposite start",
    "inner-planets": "Inner solar system, 2024",
    "outer-planets": "Giant planets, 165 years, 2024",
    "solar-system": "Solar system, 2024",
    "solar-system-moons": "Solar system with major moons, 2024",
    "inner-planets-2026": "Inner solar system, 2026",
    "outer-planets-2026": "Giant planets, 165 years, 2026",
    "solar-system-2026": "Solar system, 27 years, 2026",
    "disk-galaxy-200": "Disk galaxy, 200 stars",
    "disk-galaxy-5000": "Disk galaxy, 5000 stars",
}


def run(scenario, integrator, force, steps, step_factor):
    n_vars, m, args = scenarios.consult_scenario(scenario)
    args = dict(args)
    if steps is not None:
        x = np.zeros(n_vars.shape[:3] + (steps,))
        x[..., 0] = n_vars[..., 0]
        n_vars = x
    args["dt"] *= step_factor  # e.g. 10-day steps for Wisdom-Holman on the giant planets
    every = args.pop("save_every", 1)
    frozen = args.pop("frozen_bodies", None)
    soft = args.pop("softening", 0.0)
    out = INTEGRATORS[integrator]["func"](n_vars, m, n_vars.shape[-1], args["dt"], config.G, args["tolerance"], False,
                                          force, soft, frozen, every)
    return out, np.ravel(m), args["dt"] * every, soft


def moons_of(names):
    """Planet -> its moons in this run, for the true-scale moon view; None without moons."""
    found = {}
    for name in names or []:
        if MOON_OF.get(name) in (names or []):
            found.setdefault(MOON_OF[name], []).append(name)
    return found or None


def round4(v):
    """Four significant digits: enough to draw, and keeps manifest.json small."""
    return float(f"{v:.4g}")


def time_unit(scenario):
    """Length of one model time unit in days for the JPL scenarios, else None (dimensionless units)."""
    for path in sorted(config.ASSETS_DIR.glob("jpl_data_*.json")):
        sc = json.loads(path.read_text())["scenarios"].get(scenarios.resolve_name(scenario))
        if sc:
            return float(np.sqrt(sc["length_scale"] ** 3 / (config.GRAVITATIONAL_CONSTANT * sc["mass_scale"])) / config.DAY)
    return None


REPORT_FIGURES = ["galaxy_snapshots.png", "animation_before_after.png", "softening.pdf", "jacobian.pdf", "kepler.pdf",
                  "convergence.pdf", "validation_before_after.png", "fixed_centres.pdf", "jpl_frame.pdf",
                  "barnes_hut.pdf", "big_galaxy.png", "parallel.pdf", "precession.pdf", "false_chaos.pdf",
                  "euler_instability.pdf", "megno.png"]


def export_report(site):
    """Scalar report numbers to src/data/nbody-report.json, figures to src/assets/nbody/report/{light,dark}/."""
    numbers = json.loads(Path("outputs/report_numbers.json").read_text())
    scalars = {k: v for k, v in numbers.items() if not k.endswith("Table")}  # LaTeX tables stay in the report
    data = Path(site) / "src" / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "nbody-report.json").write_text(json.dumps(scalars, indent=1, sort_keys=True) + "\n")
    # each figure twice: the report's own (light theme) and the dark version made for this site
    figures = Path(site) / "src" / "assets" / "nbody" / "report"
    for theme in ("light", "dark"):
        (figures / theme).mkdir(parents=True, exist_ok=True)
    missing = []
    for name in REPORT_FIGURES:
        stem = Path(name).stem
        src = Path("docs/report/figures") / name
        dst = figures / "light" / f"{stem}.png"
        if src.suffix == ".pdf":
            subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", str(src), str(dst.with_suffix(""))], check=True)
        else:
            dst.write_bytes(src.read_bytes())
        dark = Path("docs/report/figures_dark") / f"{stem}.png"  # MAKE_FIGURES_DARK=1 make_figures.py <part>
        if dark.exists():
            (figures / "dark" / f"{stem}.png").write_bytes(dark.read_bytes())
        else:
            missing.append(stem)
    if missing:
        raise SystemExit(f"no dark version of: {', '.join(missing)} (run make_figures.py with MAKE_FIGURES_DARK=1)")
    print(f"report: {len(scalars)} numbers, {len(REPORT_FIGURES)} figures in light and dark -> {site}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", default=None, help="directory for manifest.json and the run files")
    parser.add_argument("--report-to", default=None, help="website root: also copy the report's numbers and figures")
    parser.add_argument("--only", nargs="*", help="run ids to export (default: all)")
    opts = parser.parse_args()
    if opts.report_to:
        export_report(opts.report_to)
    if not opts.out:
        return
    out_dir = Path(opts.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = {r["id"]: r for r in json.loads(manifest_path.read_text())["runs"]} if manifest_path.exists() else {}

    for run_id, scenario, group, integrator, force, steps, factor, text in RUNS:
        if opts.only and run_id not in opts.only:
            continue
        t0 = time.perf_counter()
        out, m, dt_saved, soft = run(scenario, integrator, force, steps, factor)
        frames_max = min(out.shape[-1] if run_id in ALL_FRAMES else FRAMES, int(MAX_BYTES / ((6 if len(m) > 50 else 12) * len(m))))  # keep each file small
        stride = max(1, round(out.shape[-1] / frames_max))
        frames = out[..., ::stride]
        q = com_positions(frames, m)                                  # (N, 3, F)
        h, _, _ = total_energy(frames, m, frames.shape[-1], config.G, soft)
        extent = float(np.abs(q).max()) or 1.0
        scaled = np.moveaxis(q, -1, 0) / extent                                # (F, N, 3), within +-1
        # int16 resolves 3e-5 of the system size: fine for a galaxy, but in the 30 AU solar system that is
        # 0.0009 AU and the Moon's orbit (0.0026 AU) would be three steps. Few bodies: float32.
        dtype = "<i2" if len(m) > 50 else "<f4"
        data = np.round(scaled * 32767).astype(dtype) if dtype == "<i2" else scaled.astype(dtype)
        data.tofile(out_dir / f"{run_id}.bin")
        names = scenarios.body_names(scenario)
        manifest[run_id] = {
            "id": run_id,
            "title": scenarios.resolve_name(scenario),
            "group": group,
            "description": text,
            "file": f"{run_id}.bin",
            "bodies": int(len(m)),
            "frames": int(data.shape[0]),
            "extent": extent,
            "dtype": "int16" if dtype == "<i2" else "float32",
            "masses": [round4(v) for v in m],
            "names": list(names) if names else None,
            "moons": moons_of(names),
            "dtPerFrame": float(dt_saved * stride),
            "dayPerUnit": time_unit(scenario),
            "integrator": integrator,
            "force": force,
            "energyError": [round4(v) for v in (np.abs(h - h[0]) / abs(h[0]))[::max(1, -(-len(h) // ENERGY_POINTS))]],
        }
        size = (out_dir / f"{run_id}.bin").stat().st_size / 1e6
        print(f"{run_id:18s} {len(m):5d} bodies {data.shape[0]:4d} frames {size:6.2f} MB "
              f"energy error {manifest[run_id]['energyError'][-1]:.1e}  ({time.perf_counter() - t0:.0f} s)")

    for run_id, entry in manifest.items():
        entry["label"] = LABELS[run_id]
    order = [r[0] for r in RUNS]
    runs = sorted(manifest.values(), key=lambda r: order.index(r["id"]) if r["id"] in order else len(order))
    manifest_path.write_text(json.dumps({"format": "positions (frame, body, xyz) little endian; int16: * extent / 32767, float32: * extent",
                                         "runs": runs}, separators=(",", ":")))


if __name__ == "__main__":
    main()
