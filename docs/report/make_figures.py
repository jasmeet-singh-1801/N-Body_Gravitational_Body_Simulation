"""
Figures and numbers for the report: old results next to new ones.

The integrators are bit-for-bit the same as in the first version, so old results are
recomputed with the current integrator and the old inputs or old methods:
old scenario files and old animation code are read from git history.

Usage (from the repository root, needs ffmpeg):
    python docs/report/make_figures.py
Writes docs/report/figures/*.pdf|png and docs/report/numbers.tex.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from nbody_sim import animation, scenarios
from nbody_sim.analytics import TwoFixedCentersSolution
from nbody_sim.analytics.error_analysis import (
    generate_comparison_data,
    kepler_checks,
    pericentre_times,
)
from nbody_sim.integrators.core import VelocityVerlet
from nbody_sim.integrators.force_calculators import vectorized
from nbody_sim.simulation import (
    calculate_jacobian_determinant_in_time,
    explicit_euler_integrator,
    total_energy,
    velocity_verlet_integrator,
)

# MAKE_FIGURES_DARK=1: dark versions of the figures for the website (docs/report/figures_dark/*.png);
# numbers.tex, the number cache and the report figures are then left untouched
DARK = os.environ.get("MAKE_FIGURES_DARK") == "1"
OUT = Path("docs/report/figures_dark" if DARK else "docs/report/figures")
OUT.mkdir(parents=True, exist_ok=True)
FG = "0.85" if DARK else "k"  # reference lines
# raw measurements of the timing parts: the dark figures are drawn from these instead of timing again
DATA_DIR = Path("outputs/report_data")


def measured(part, measure):
    """Timing data of a part: measured (and stored) in a normal run, loaded from the last one in dark mode."""
    path = DATA_DIR / f"{part}.json"
    if DARK:
        if not path.exists():
            sys.exit(f"{path} missing: run make_figures.py {part} once without MAKE_FIGURES_DARK")
        return json.loads(path.read_text())
    data = measure()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data
NUMBERS = {}
OLD = "first-version"
OLD_NAMES = {}  # scenario names at that tag (first alias of each name)
for _old, _new in scenarios.ALIASES.items():
    OLD_NAMES.setdefault(_new, _old)
if DARK:
    plt.style.use("dark_background")
    plt.rcParams.update({"figure.facecolor": "#0b0d17", "axes.facecolor": "#0b0d17", "savefig.facecolor": "#0b0d17",
                         "axes.edgecolor": "0.4", "grid.color": "0.6"})
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})


def save(fig, name, **kw):
    """Save a figure of the report; in dark mode as PNG for the website."""
    path = OUT / name
    if DARK:
        path = path.with_suffix(".png")
        kw.setdefault("dpi", 150)
    fig.savefig(path, **kw)


def latex_number(text):
    """4.1e-05 -> $4.1\\times10^{-5}$"""
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def num(name, value, fmt):
    NUMBERS[name] = latex_number(format(value, fmt)) if not isinstance(value, str) else value


def git_json(rev, path):
    return json.loads(subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout)


def run(n_vars, m, steps, dt, integrator=velocity_verlet_integrator, **kw):
    x = np.zeros(n_vars.shape[:3] + (steps,))
    x[..., 0] = n_vars[..., 0]
    return integrator(x, m, steps, dt=dt, G=1.0, show_progress=False, force_calculator="vectorized",
                      **{"tolerance": 1e-12, **kw})


def rel_energy_error(out, m, softening=0.0):
    h, _, _ = total_energy(out, m, out.shape[-1], 1.0, softening)
    return np.abs(h - h[0]) / abs(h[0])


def last_frame(mp4, png):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-sseof", "-0.1", "-i", str(mp4),
                    "-frames:v", "1", str(png)], check=True)


def crop_to_content(img, pad=6):
    """Cut away the white margin around the old animation's small black box."""
    rgb = img[..., :3]
    keep = np.where(rgb.min(axis=2) < 0.9)
    y0, y1 = max(keep[0].min() - pad, 0), min(keep[0].max() + pad, img.shape[0])
    x0, x1 = max(keep[1].min() - pad, 0), min(keep[1].max() + pad, img.shape[1])
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------- galaxy
def galaxy():
    print("galaxy")
    old = git_json(OLD, "assets/galaxy_disk_scenario.json")["scenarios"]["disk-galaxy-sparse"]
    m_old = np.array(old["masses"])
    nv_old = np.zeros((len(m_old), 2, 3, 1))
    nv_old[:, 0, :, 0] = old["initial_positions"]
    nv_old[:, 1, :, 0] = old["initial_momenta"]
    out_old = run(nv_old, m_old, 1001, 0.01)  # first version's defaults: dt = 0.01, no softening

    nv_new, m_new, a = scenarios.consult_scenario("disk-galaxy-200")
    out_new = run(nv_new, m_new, nv_new.shape[-1], a["dt"], softening=a["softening"])

    t_old = np.arange(out_old.shape[-1]) * 0.01
    t_new = np.arange(out_new.shape[-1]) * a["dt"]
    e_old, e_new = rel_energy_error(out_old, m_old), rel_energy_error(out_new, m_new, a["softening"])

    def radius(out):
        return np.linalg.norm(out[1:, 0, :2] - out[:1, 0, :2], axis=1)

    r_old, r_new = radius(out_old), radius(out_new)
    num("galOldE", e_old.max(), ".0f")
    num("galNewE", e_new.max(), ".1e")
    num("galOldEsc", int((r_old[:, -1] > 10).sum()), "d")
    num("galNewEsc", int((r_new[:, -1] > 10).sum()), "d")
    num("galOldFar", np.abs(out_old[:, 0, :, -1]).max(), ".0f")
    num("galNewFar", r_new[:, -1].max(), ".1f")
    num("galOldZ", out_old[1:, 0, 2, -1].std(), ".0f")
    num("galNewZ", out_new[1:, 0, 2, -1].std(), ".2f")
    num("galOldP", np.linalg.norm(nv_old[:, 1, :, 0].sum(0)), ".2f")

    # snapshots: old view as the old animation framed it (largest signed coordinate), new view
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    box_old = np.max(out_old[:, 0])
    for ax, tt in zip(axes[0], [0, 1, 3, 10]):
        k = int(tt / 0.01)
        ax.scatter(out_old[:, 0, 0, k], out_old[:, 0, 1, k], s=3, c="C0")
        ax.set_xlim(-box_old, box_old)
        ax.set_ylim(-box_old, box_old)
        ax.set_title(f"before, t = {tt}")
        ax.set_aspect("equal")
    colors = animation.disk_colors(out_new, m_new)
    ext = animation.disk_view_extent(out_new, m_new)
    for ax, tt in zip(axes[1], [0, 1, 3, 10]):
        k = round(tt / a["dt"])
        ax.set_facecolor("black")
        ax.scatter(out_new[:, 0, 0, k], out_new[:, 0, 1, k], s=4, c=colors)
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_title(f"after, t = {tt}")
        ax.set_aspect("equal")
    save(fig, "galaxy_snapshots.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    axes[0].semilogy(t_old, e_old + 1e-17, label="before")
    axes[0].semilogy(t_new, e_new + 1e-17, label="after")
    axes[0].set_title(r"relative energy error $|\Delta E/E_0|$")
    axes[1].plot(t_old, (r_old > 10).sum(0), label="before")
    axes[1].plot(t_new, (r_new > 10).sum(0), label="after")
    axes[1].set_title("stars beyond R = 10 (of 200)")
    axes[2].semilogy(t_old, out_old[1:, 0, 2].std(0), label="before")
    axes[2].semilogy(t_new, out_new[1:, 0, 2].std(0), label="after")
    axes[2].set_title("disk thickness (std of z)")
    for ax in axes:
        ax.set_xlabel("t")
        ax.legend()
    save(fig, "galaxy_diagnostics.pdf")
    plt.close(fig)

    _, k_e, p_e = total_energy(out_new[..., :1], m_new, 1, 1.0, a["softening"])
    num("galT", k_e[0], ".0f")
    num("galU", p_e[0], ".0f")


# ---------------------------------------------------------------- animations
def animations():
    print("animations")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = subprocess.run(["git", "show", "0d44185^:src/nbody_sim/animation.py"],
                             capture_output=True, text=True, check=True).stdout
        (tmp / "old_animation.py").write_text(src)
        spec = importlib.util.spec_from_file_location("old_animation", tmp / "old_animation.py")
        old_anim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_anim)

        names = ["figure-8", "inner-planets-2024-02-01", "euler-collinear"]
        fig, axes = plt.subplots(2, 3, figsize=(12, 9), gridspec_kw={"height_ratios": [1, 1.15]})
        for col, name in enumerate(names):
            nv, m, a = scenarios.consult_scenario(name)
            steps, every = min(nv.shape[-1], 1000), a.get("save_every", 1)
            out = run(nv, m, steps, a["dt"], save_every=every)
            frames = out[..., ::10]
            colors = plt.colormaps["viridis"](np.linspace(0, 1, len(m)))
            old_anim.animate_n_bodies_trail(frames, m, frames.shape[-1], a["dt"] * every * 10, colors,
                                            np.max(frames[:, 0]), 200, tmp / f"old{col}.mp4",
                                            title_text=f"{name.replace('-', ' ').title()} - Orbital Motion")
            plt.close("all")
            h, _, _ = total_energy(out, m, steps)
            animation.animate_few_bodies(frames, m, a["dt"] * every * 10, tmp / f"new{col}.mp4",
                                         title=animation.pretty_name(name), body_names=scenarios.body_names(name),
                                         hamiltonian=h[::10])
            for row, tag in enumerate(["old", "new"]):
                last_frame(tmp / f"{tag}{col}.mp4", tmp / f"{tag}{col}.png")
                img = plt.imread(tmp / f"{tag}{col}.png")
                axes[row, col].imshow(crop_to_content(img) if tag == "old" else img)
                axes[row, col].axis("off")
            axes[0, col].set_title(f"before: {name}")
            axes[1, col].set_title(f"after: {name}")
        save(fig, "animation_before_after.png", dpi=170)
        plt.close(fig)


# ---------------------------------------------------------------- softening
def softening():
    print("softening")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for eps, label in [(0.0, "no softening (before)"), (0.1, r"$\varepsilon = 0.1$ (after)")]:
        nv = np.zeros((2, 2, 3, 1))
        nv[:, 0, 0, 0] = [-1.0, 1.0]
        out = run(nv, np.ones(2), 4001, 1e-3, softening=eps)
        t = np.arange(4001) * 1e-3
        axes[0].plot(t, out[1, 0, 0] - out[0, 0, 0], label=label)
        err = rel_energy_error(out, np.ones(2), eps)
        axes[1].semilogy(t, err + 1e-17, label=label)
        num("softOld" if eps == 0 else "softNew", err[-1], ".1e")
        num("softOldX" if eps == 0 else "softNewX", abs(out[0, 0, 0, -1]), ".1f")
    axes[0].set_ylim(-5, 5)
    axes[0].set_title("separation of the two bodies")
    axes[1].set_title(r"relative energy error $|\Delta E/E_0|$")
    for ax in axes:
        ax.set_xlabel("t")
        ax.legend()
    save(fig, "softening.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- jacobian
def jacobian():
    print("jacobian")
    nv, m, a = scenarios.consult_scenario("figure-8")

    def dets(integrator, steps, **kw):
        return calculate_jacobian_determinant_in_time(integrator, 3, steps, a["dt"], initial_state=nv[..., 0],
                                                      masses=m, force_calculator="vectorized", **kw)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    hs = np.logspace(-11, -2, 10)
    for central, label in [(False, "forward differences"), (True, "central differences")]:
        err = [np.abs(dets(velocity_verlet_integrator, 31, perturbation=h, central=central)[1:] - 1).mean() for h in hs]
        axes[0].loglog(hs, err, "o-", label=label)
    axes[0].axvline(1e-8, color="C0", ls=":", label="old setting")
    axes[0].axvline(1e-5, color="C1", ls=":", label="new setting")
    axes[0].set_xlabel("relative step h")
    axes[0].set_title(r"per-step error $|\det J - 1|$ (velocity Verlet)")
    axes[0].legend(fontsize=7)

    t = np.arange(1000) * a["dt"]
    old = np.abs(np.cumprod(dets(velocity_verlet_integrator, 1000, perturbation=1e-8, central=False)) - 1)
    new = np.abs(np.cumprod(dets(velocity_verlet_integrator, 1000)) - 1)
    ee = np.abs(np.cumprod(dets(explicit_euler_integrator, 1000)) - 1)
    axes[1].semilogy(t, old + 1e-17, label="velocity Verlet, before")
    axes[1].semilogy(t, new + 1e-17, label="velocity Verlet, after")
    axes[1].semilogy(t, ee + 1e-17, label="explicit Euler (real volume change)")
    axes[1].set_xlabel("t")
    axes[1].set_title(r"phase-space volume change $|\prod \det J - 1|$")
    axes[1].legend(fontsize=7)
    save(fig, "jacobian.pdf")
    plt.close(fig)
    num("jacOld", old.max(), ".1e")
    num("jacNew", new.max(), ".1e")
    num("jacEE", ee.max(), ".1e")


# ---------------------------------------------------------------- kepler and validation
def kepler():
    print("kepler")
    dt, steps = 0.01, 1000  # long enough for two autocorrelation peaks
    nv = np.zeros((2, 2, 3, steps))
    nv[:, 0, 0, 0] = [0.5, -0.5]
    nv[:, 1, 1, 0] = [0.3, -0.3]
    m = np.ones(2)
    out = run(nv, m, steps, dt, tolerance=0.05)
    r_rel, v_rel = out[1, 0] - out[0, 0], out[1, 1] - out[0, 1]
    r = np.linalg.norm(r_rel, axis=0)
    t = np.arange(steps) * dt
    c = kepler_checks(r_rel, v_rel, 2.0, dt)
    exact = 2 * np.pi * np.sqrt(c["a"] ** 3 / 2.0)

    # old method: second autocorrelation peak
    x = r - r.mean()
    ac = signal.correlate(x, x, mode="same")[len(x) // 2:]
    peaks, _ = signal.find_peaks(ac, height=0.3 * ac.max())
    old_period = peaks[1] * dt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    lags = np.arange(len(ac)) * dt
    axes[0].plot(lags, ac / ac.max())
    axes[0].plot(peaks[:2] * dt, ac[peaks[:2]] / ac.max(), "o")
    axes[0].annotate("T", (peaks[0] * dt, ac[peaks[0]] / ac.max()), (peaks[0] * dt - 0.5, 0.95), fontsize=8,
                     arrowprops={"arrowstyle": "->"})
    axes[0].annotate("2T, used before", (peaks[1] * dt, ac[peaks[1]] / ac.max()),
                     (peaks[1] * dt + 0.2, 0.9), fontsize=8, arrowprops={"arrowstyle": "->"})
    axes[0].set_xlabel("lag")
    axes[0].set_title("before: autocorrelation of r(t)")
    tp = pericentre_times(r, dt)
    axes[1].plot(t, r)
    for tt in tp:
        axes[1].axvline(tt, color="C1", ls=":")
    axes[1].set_xlabel("t")
    axes[1].set_title("after: pericentre passages (dotted)")
    errs = [abs(old_period**2 / exact**2 - 1) * 100, c["law3"] * 100]
    axes[2].bar(["before", "after"], errs, color=["C3", "C2"])
    axes[2].set_yscale("log")
    axes[2].set_ylim(1e-3, 3e3)
    axes[2].set_title(r"Kepler 3rd law error in $T^2$ (%)")
    for i, v in enumerate(errs):
        axes[2].text(i, v * 1.5, f"{v:.3g} %", ha="center", fontsize=8)
    save(fig, "kepler.pdf")
    plt.close(fig)
    num("kepExact", exact, ".4f")
    num("kepOld", old_period, ".3f")
    num("kepNew", c["period"], ".4f")
    num("kepOldErr", errs[0], ".0f")
    num("kepNewErr", errs[1], ".2g")
    num("kepLawOne", c["law1"], ".2f")
    num("kepLawTwo", c["law2"], ".0e")


def convergence():
    print("convergence")

    def errors(dts):
        out = []
        for dt in dts:
            steps = round(10 / dt) + 1
            nv = np.zeros((2, 2, 3, steps))
            nv[:, 0, 0, 0] = [0.5, -0.5]
            nv[:, 1, 1, 0] = [0.3, -0.3]
            d = generate_comparison_data(n_bodies=2, solver_type="two_body", masses=np.ones(2), initial_conditions=nv,
                                         G=1.0, dt=dt, time_steps=steps, integrator_func=velocity_verlet_integrator,
                                         integrator_args={"tolerance": 0.05, "show_progress": False})
            out.append(np.mean(d["position_error"][:, -1]))
        return np.array(out)

    old_dt = np.array([0.1, 0.05, 0.02, 0.01, 0.005, 0.002])
    new_dt = np.array([0.01, 0.005, 0.0025, 0.00125, 0.000625])
    e_old, e_new = errors(old_dt), errors(new_dt)
    p_old = np.polyfit(np.log(old_dt), np.log(e_old), 1)
    p_new = np.polyfit(np.log(new_dt), np.log(e_new), 1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.loglog(old_dt, e_old, "o", color="C3", label=f"before: fitted order {p_old[0]:.2f}")
    ax.loglog(old_dt, np.exp(np.polyval(p_old, np.log(old_dt))), "--", color="C3")
    ax.loglog(new_dt, e_new, "s", color="C2", label=f"after: fitted order {p_new[0]:.2f}")
    ax.loglog(new_dt, np.exp(np.polyval(p_new, np.log(new_dt))), "--", color="C2")
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.text(0.0007, 1.4, "orbit size", fontsize=7, color="0.4")
    ax.set_xlabel("dt")
    ax.set_ylabel("final position error")
    ax.set_title("Convergence study, velocity Verlet (expected order 2)")
    ax.legend()
    save(fig, "convergence.pdf")
    plt.close(fig)
    num("convOld", p_old[0], ".2f")
    num("convNew", p_new[0], ".2f")
    num("convWorst", e_old[0], ".0f")


# ---------------------------------------------------------------- fixed centres
def fixed_centres():
    print("fixed centres")
    m = np.array([10.0, 10.0, 1.0])
    fx = TwoFixedCentersSolution()
    old = git_json(OLD, "assets/special_three_body_scenarios.json")["scenarios"]["two-fixed-centers"]
    nv_old = np.zeros((3, 2, 3, 1))
    nv_old[:, 0, :, 0] = old["initial_positions"]
    nv_old[:, 1, :, 0] = old["initial_momenta"]
    out_old = run(nv_old, m, 1001, 0.01)  # frozen_bodies was ignored

    nv_new, _, a = scenarios.consult_scenario("two-fixed-centres")
    out_new = run(nv_new, m, nv_new.shape[-1], a["dt"], frozen_bodies=a["frozen_bodies"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, name in enumerate(["centre 1", "centre 2", "orbiting body"]):
        axes[0].plot(out_old[i, 0, 0], out_old[i, 0, 1], label=name)
        axes[1].plot(out_new[i, 0, 0], out_new[i, 0, 1], label=name)
    axes[0].plot(*out_old[:2, 0, :2, 0].T, "kx")
    axes[0].set_title("before: the 'fixed' centres move")
    axes[1].plot(*out_new[:2, 0, :2, 0].T, "ko", ms=4)
    axes[1].set_title("after: centres fixed (new initial orbit)")
    for ax in axes[:2]:
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=7)
    t = np.arange(out_new.shape[-1]) * a["dt"]
    e = rel_energy_error(out_new, m)
    euler = np.array([fx.calculate_euler_integral(out_new, m, 1.0, 1.0, k) for k in range(out_new.shape[-1])])
    axes[2].semilogy(t, e + 1e-17, label="energy")
    axes[2].semilogy(t, np.abs(euler - euler[0]) / abs(euler[0]) + 1e-17, label="Euler's integral")
    axes[2].set_xlabel("t")
    axes[2].set_title("after: relative error of the conserved quantities")
    axes[2].legend(fontsize=7)
    save(fig, "fixed_centres.pdf")
    plt.close(fig)
    num("fcOldMove", np.abs(out_old[:2, 0] - out_old[:2, 0, :, :1]).max(), ".0f")
    num("fcNewE", e.max(), ".1e")
    num("fcNewI", (np.abs(euler - euler[0]) / abs(euler[0])).max(), ".1e")

    # the old initial orbit with frozen centres does not converge
    rows = []
    for dt in [1e-2, 1e-3, 5e-4, 2.5e-4]:
        o = run(nv_old, m, round(10 / dt) + 1, dt, frozen_bodies=[0, 1])
        closest = np.linalg.norm(o[2, 0][:, None] - o[:2, 0].transpose(1, 0, 2), axis=0).min()
        rows.append(f"{dt:g} & {latex_number(format(rel_energy_error(o, m).max(), '.1e'))} & {closest:.3f} \\\\")
    NUMBERS["fcOldTable"] = "\n".join(rows)


# ---------------------------------------------------------------- JPL frame
def jpl():
    print("jpl")
    name = "solar-system-2024-02-01"
    old = git_json("5ffdb9f^", "assets/jpl_data_20240201.json")["scenarios"]["complete_solar_system_20240201"]
    m = np.array(old["masses"])
    nv_old = np.zeros((len(m), 2, 3, 1))
    nv_old[:, 0, :, 0] = old["initial_positions"]
    nv_old[:, 1, :, 0] = old["initial_momenta"]
    nv_new, _, a = scenarios.consult_scenario(name)
    steps, every = nv_new.shape[-1], a.get("save_every", 1)
    dt = a["dt"] * every  # time between stored states
    out_old, out_new = (run(nv, m, steps, a["dt"], save_every=every) for nv in (nv_old, nv_new))

    def com(out):
        return np.linalg.norm(np.einsum("i,ijt->jt", m, out[:, 0]) / m.sum(), axis=0)

    t = np.arange(steps) * dt / (2 * np.pi)  # length unit 1 AU, so 2 pi time units = 1 year
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.semilogy(t, com(out_old) + 1e-20, label="before (heliocentric data)")
    ax.semilogy(t, com(out_new) + 1e-20, label="after (centre-of-mass frame)")
    ax.set_xlabel("years")
    ax.set_ylabel("distance of centre of mass from origin (AU)")
    ax.set_title("Drift of the whole solar system")
    ax.legend()
    save(fig, "jpl_frame.pdf")
    plt.close(fig)
    num("jplOld", com(out_old)[-1], ".3f")
    num("jplNew", com(out_new).max(), ".0e")
    num("jplYears", t[-1], ".0f")


# ---------------------------------------------------------------- periodic three-body orbits
def periodic():
    print("periodic orbits")
    old_all = git_json(OLD, "assets/initial_scenarios.json")["scenarios"]
    new_all = json.loads(Path("assets/initial_scenarios.json").read_text())["scenarios"]
    rows = []
    for name in ["figure-8", "butterfly-1", "broucke-r1", "dragonfly"]:
        old, new = old_all[OLD_NAMES.get(name, name)], new_all[name]
        period = new["period"]
        a_old = old.get("integrator_args", {"dt": 0.01, "time_steps": 1000})
        t_old = (a_old["time_steps"] - 1) * a_old["dt"]
        mb_old = 3 * 2 * 3 * a_old["time_steps"] * 8 / 1e6
        p_old = np.abs(np.sum(old["initial_momenta"], axis=0)).max()

        # does the old data return to its start within 1.2 periods? (dt = 1e-4)
        nv = np.zeros((3, 2, 3, 1))
        nv[:, 0, :, 0] = old["initial_positions"]
        nv[:, 1, :, 0] = old["initial_momenta"]
        out = run(nv, np.ones(3), round(1.2 * period / 1e-4) + 1, 1e-4)
        x = out.reshape(-1, out.shape[-1])
        dist = np.linalg.norm(x - x[:, :1], axis=0) / np.linalg.norm(x[:, 0])
        old_close = dist[round(0.5 * period / 1e-4):].min()

        n_vars, m, a = scenarios.consult_scenario(name)
        out = velocity_verlet_integrator(n_vars, m, n_vars.shape[-1], G=1.0, show_progress=False,
                                         force_calculator="vectorized", **a)
        x = out.reshape(-1, out.shape[-1])
        new_close = np.linalg.norm(x[:, -1] - x[:, 0]) / np.linalg.norm(x[:, 0])
        e_new = rel_energy_error(out, m).max()
        mb_new = out.nbytes / 1e6
        def fmt(v):
            return latex_number(format(v, ".1e"))
        mb = f"{mb_old:.2f}" if mb_old < 10 else f"{mb_old:.0f}"
        rows.append(f"{name} & {t_old:.3g} & {mb} & {fmt(p_old) if p_old > 1e-9 else '0'} & {fmt(old_close)}"
                    f" & {period} & {fmt(new_close)} & {fmt(e_new)} & {mb_new:.2f} \\\\")
    NUMBERS["periodicTable"] = "\n".join(rows)

# ---------------------------------------------------------------- phase 1: barnes-hut
def barnes_hut():
    print("barnes-hut")
    from nbody_sim.integrators.registry import get_force_calculator

    def cloud(n, seed=0):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, 3)), np.full(n, 1.0 / n)

    def timed(f, pos, m, **kw):
        f(pos, m, 1.0, 1e-12, **kw)
        t0 = time.perf_counter()
        f(pos, m, 1.0, 1e-12, **kw)
        return time.perf_counter() - t0

    def measure():
        limits = {"vectorized": 3000, "numba": 10000, "p3m": 100000, "barnes-hut": 100000}
        ns = [100, 300, 1000, 3000, 10000, 30000, 100000]
        times = {}
        for name, n_max in limits.items():
            f = get_force_calculator(name)
            kw = {} if name == "p3m" else {"softening": 0.05}
            times[name] = {str(n): timed(f, *cloud(n), **kw) for n in ns if n <= n_max}
        pos, m = cloud(10000, seed=1)
        ref = get_force_calculator("numba")(pos, m, 1.0, 1e-12, softening=0.05)
        bh = get_force_calculator("barnes-hut")
        thetas = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
        med, p99, cost = [], [], []
        for th in thetas:
            err = np.linalg.norm(bh(pos, m, 1.0, 1e-12, softening=0.05, theta=th) - ref, axis=1) / np.linalg.norm(ref, axis=1)
            med.append(float(np.median(err)))
            p99.append(float(np.percentile(err, 99)))
            cost.append(timed(bh, pos, m, softening=0.05, theta=th) / times["numba"]["10000"])
        force = m[:, None] * bh(pos, m, 1.0, 1e-12, softening=0.05, remove_net_force=False)
        momentum = float(np.linalg.norm(force.sum(0)) / np.abs(force).sum())
        return {"times": times, "thetas": thetas, "med": med, "p99": p99, "cost": cost, "momentum": momentum}

    data = measured("barnes_hut", measure)
    times = {name: {int(n): t for n, t in d.items()} for name, d in data["times"].items()}
    thetas, med, p99, cost = data["thetas"], data["med"], data["p99"], data["cost"]
    num("bhMomentum", data["momentum"], ".0e")
    slopes = {k: np.polyfit(np.log([n for n in d if n >= 1000]), np.log([d[n] for n in d if n >= 1000]), 1)[0]
              for k, d in times.items() if sum(n >= 1000 for n in d) >= 2}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, d in times.items():
        label = f"{name} (slope {slopes[name]:.2f})" if name in slopes else f"{name} (too slow to fit)"
        ax1.loglog(list(d), list(d.values()), "o-", label=label)
    ax1.set_xlabel("number of bodies N")
    ax1.set_ylabel("seconds per force evaluation")
    ax1.set_title("Cost of one force evaluation")
    ax1.legend(fontsize=8)
    ax2.semilogy(thetas, med, "o-", label="median force error")
    ax2.semilogy(thetas, p99, "s-", label="99th percentile")
    ax3 = ax2.twinx()
    ax3.plot(thetas, cost, "^--", color="C3", label="time / direct sum")
    ax3.set_ylabel("time relative to direct sum", color="C3")
    ax2.set_xlabel(r"opening angle $\theta$")
    ax2.set_title("Barnes-Hut, N = 10000")
    lines = ax2.get_legend_handles_labels()[0] + ax3.get_legend_handles_labels()[0]
    ax2.legend(lines, [h.get_label() for h in lines], fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "barnes_hut.pdf")
    plt.close(fig)

    num("bhSlope", slopes["barnes-hut"], ".2f")
    num("directSlope", slopes["numba"], ".2f")
    num("bhTenK", times["barnes-hut"][10000] * 1e3, ".0f")
    num("directTenK", times["numba"][10000] * 1e3, ".0f")
    num("bhHundredK", times["barnes-hut"][100000], ".1f")
    num("bhSpeedup", times["numba"][10000] / times["barnes-hut"][10000], ".0f")
    num("pmThousand", times["p3m"][1000] * 1e3, ".0f")
    num("pmSlope", slopes["p3m"], ".2f")
    num("directThousand", times["numba"][1000] * 1e3, ".0f")
    num("bhMedHalf", med[thetas.index(0.5)], ".1e")
    num("bhPHalf", p99[thetas.index(0.5)], ".1e")
    num("bhMedTenth", med[0], ".1e")


def big_galaxy():
    print("big galaxy")
    runs = {}
    for name, force in [("disk-galaxy-200", "vectorized"), ("disk-galaxy-5000", "barnes-hut")]:
        nv, m, a = scenarios.consult_scenario(name)
        t0 = time.perf_counter()
        out = velocity_verlet_integrator(nv.copy(), m, nv.shape[-1], G=1.0, show_progress=False,
                                         force_calculator=force, **a)
        runs[name] = (out, m, a, time.perf_counter() - t0)
    out, m, a, seconds = runs["disk-galaxy-5000"]
    dt_frame = a["dt"] * a.get("save_every", 1)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    colors = animation.disk_colors(out, m)
    ext = animation.disk_view_extent(out, m)
    for ax, tt in zip(axes, [0, 1, 3, 10]):
        k = round(tt / dt_frame)
        ax.set_facecolor("black")
        ax.scatter(out[:, 0, 0, k], out[:, 0, 1, k], s=0.6, c=colors, linewidths=0)
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {tt}")
    save(fig, "big_galaxy.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for name, label in [("disk-galaxy-200", "200 stars, direct sum"), ("disk-galaxy-5000", "5000 stars, Barnes-Hut")]:
        o, mm, aa, _ = runs[name]
        dtf = aa["dt"] * aa.get("save_every", 1)
        t = np.arange(o.shape[-1]) * dtf
        axes[0].plot(t, o[1:, 0, 2].std(0), label=label)
        axes[1].semilogy(t, rel_energy_error(o, mm, aa["softening"]) + 1e-17, label=label)
        axes[2].semilogy(t, np.linalg.norm(o[:, 1].sum(0), axis=0) + 1e-17, label=label)
    axes[0].set_title("disk thickness (std of z)")
    axes[1].set_title(r"relative energy error $|\Delta E/E_0|$")
    axes[2].set_title("total momentum |P| (starts at 0)")
    for ax in axes:
        ax.set_xlabel("t")
        ax.legend(fontsize=7)
    save(fig, "big_galaxy_diagnostics.pdf")
    plt.close(fig)

    o_s = runs["disk-galaxy-200"][0]
    num("bigSeconds", seconds / 60, ".1f")
    num("bigE", rel_energy_error(out, m, a["softening"]).max(), ".1e")
    num("bigZstart", out[1:, 0, 2, 0].std(), ".3f")
    num("bigZend", out[1:, 0, 2, -1].std(), ".3f")
    num("sparseZend", o_s[1:, 0, 2, -1].std(), ".2f")
    num("bigP", np.linalg.norm(out[:, 1].sum(0), axis=0).max(), ".0e")
    num("bigComDrift", np.linalg.norm(out[:, 1].sum(0), axis=0).max() / m.sum() * 10, ".0e")

# ---------------------------------------------------------------- validation script, old and new
def validation():
    print("validation script")
    plots = ["01_two_body_error_analysis", "02_two_body_kepler_verification", "03_euler_error_analysis",
             "04_lagrange_error_analysis", "05_two_body_convergence", "06_two_vs_three_body_comparison"]
    env = {"MPLBACKEND": "Agg", "PATH": ""}
    if DARK:
        # both validation scripts (old and new) draw with matplotlib's default colours: a settings file
        # outside the scripts turns their plots dark too, without changing them
        rc = Path(tempfile.mkdtemp()) / "matplotlibrc"
        rc.write_text("\n".join(f"{k}: {v}" for k, v in {
            "figure.facecolor": "0b0d17", "axes.facecolor": "0b0d17", "savefig.facecolor": "0b0d17",
            "figure.edgecolor": "0b0d17", "savefig.edgecolor": "0b0d17", "axes.edgecolor": "666666",
            "text.color": "d9d9d9", "axes.labelcolor": "d9d9d9", "xtick.color": "d9d9d9", "ytick.color": "d9d9d9",
            "grid.color": "999999", "legend.facecolor": "0b0d17", "legend.edgecolor": "666666",
            "patch.edgecolor": "d9d9d9", "lines.color": "d9d9d9",
            "axes.prop_cycle": "cycler('color', ['8dd3c7', 'feffb3', 'bfbbd9', 'fa8174', '81b1d2', 'fdb462', "
                               "'b3de69', 'bc82bd', 'ccebc4', 'ffed6f'])"}.items()) + "\n")
        env["MATPLOTLIBRC"] = str(rc)
    python = str(Path(".venv/bin/python").absolute())  # resolve() would follow the venv symlink to system python
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old_dir, new_dir = tmp / "old", tmp / "new"
        old_dir.mkdir()
        new_dir.mkdir()
        # the first version, unpacked from the tag (read-only for git)
        archive = subprocess.run(["git", "archive", OLD], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(old_dir)], input=archive, check=True)

        def run(cwd, script, args, pythonpath=None):
            e = {**env, **({"PYTHONPATH": str(pythonpath)} if pythonpath else {})}
            r = subprocess.run([python, str(script), "--no-show", *args], cwd=cwd, env=e,
                               capture_output=True, text=True, check=False)
            made = {f.stem for f in cwd.glob("outputs/validation/*/*.png")}
            return r, made

        r_old, made_old = run(old_dir, old_dir / "scripts" / "run_validation.py", [], old_dir / "src")
        crash = [line for line in r_old.stdout.splitlines() if "Error during validation" in line]
        _, made_skip = run(old_dir, old_dir / "scripts" / "run_validation.py",
                                ["--skip-2body", "--skip-convergence"], old_dir / "src")
        r_new, made_new = run(new_dir, Path("scripts/run_validation.py").resolve(), [])

        rows = []
        for name in plots:
            old = "written" if name in made_old else ("only with \\code{-{}-skip-2body}" if name in made_skip else "not written")
            new = "written" if name in made_new else "not written"
            rows.append(f"\\code{{{name.replace('_', chr(92) + '_')}}} & {old} & {new} \\\\")
        NUMBERS["validationTable"] = "\n".join(rows)
        num("valOldExit", str(r_old.returncode), "")
        num("valNewExit", str(r_new.returncode), "")
        num("valOldCrash", crash[0].split("validation:")[-1].strip() if crash else "none", "")
        num("valOldCount", str(len(made_old)), "")
        num("valNewCount", str(len(made_new)), "")

        # same three-body validation runs with the old and the new code: largest position error
        snippet = (
            "import sys; sys.path.insert(0, 'scripts')\n"
            "import numpy as np\n"
            "from run_validation import create_euler_initial_conditions, create_lagrange_initial_conditions\n"
            "from nbody_sim import simulation\n"
            "from nbody_sim.analytics.error_analysis import generate_comparison_data\n"
            "for kind, make, extra in [('euler_collinear', create_euler_initial_conditions, {'R': 2.0}),\n"
            "                          ('lagrange_equilateral', create_lagrange_initial_conditions, {'d': 1.0})]:\n"
            "    nv, m = make(500, 0.01)\n"
            "    d = generate_comparison_data(n_bodies=3, solver_type=kind, masses=m, initial_conditions=nv,\n"
            "        G=1.0, dt=0.01, time_steps=500, integrator_func=simulation.velocity_verlet_integrator,\n"
            "        integrator_args={'tolerance': 0.05}, **extra)\n"
            "    print(kind, np.max(d['position_error']))\n"
        )
        for tag, cwd, pythonpath in [("Old", old_dir, old_dir / "src"), ("New", Path.cwd(), None)]:
            e = {**env, **({"PYTHONPATH": str(pythonpath)} if pythonpath else {})}
            r = subprocess.run([python, "-c", snippet], cwd=cwd, env=e, capture_output=True, text=True, check=True)
            for line in r.stdout.splitlines():
                if line.startswith(("euler_collinear", "lagrange_equilateral")):
                    kind, value = line.split()
                    num(f"val{tag}{'Euler' if kind.startswith('euler') else 'Lagrange'}", float(value), ".1e")

        fig, axes = plt.subplots(2, 2, figsize=(12, 11.5))
        for row, name in enumerate(["03_euler_error_analysis", "04_lagrange_error_analysis"]):
            for col, base in enumerate([old_dir, new_dir]):
                img = plt.imread(next(base.glob(f"outputs/validation/*/{name}.png")))
                axes[row, col].imshow(img)
                axes[row, col].axis("off")
                axes[row, col].set_title(f"{'before' if col == 0 else 'after'}: {name[3:].replace('_', ' ')}")
        fig.tight_layout()
        save(fig, "validation_before_after.png", dpi=170)
        plt.close(fig)

# ---------------------------------------------------------------- phase 2: speed
def _measure_parallel():
    """First version against current force calculators, thread scaling, cost per tree interaction."""
    import numba

    from nbody_sim.integrators.force_calculators import barnes_hut as bh_new
    from nbody_sim.integrators.force_calculators import numba_jit as direct_new

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    with tempfile.TemporaryDirectory() as tmp:
        src = subprocess.run(["git", "show", f"{OLD}:src/nbody_sim/integrators/force_calculators/numba_jit.py"],
                             capture_output=True, text=True, check=True).stdout
        (Path(tmp) / "direct_old.py").write_text(src.replace("@njit", "@njit(cache=False)"))
        direct_old = load("direct_old", Path(tmp) / "direct_old.py")
    bh_old = load("bh_phase1", Path("docs/report/reference/barnes_hut_phase1.py"))

    def cloud(n):
        rng = np.random.default_rng(0)
        return rng.standard_normal((n, 3)), np.full(n, 1.0 / n)

    def timings(f, pos, m, reps, **kw):
        # the first version of the direct sum has no softening argument, so it is timed without
        f(pos, m, 1.0, 1e-12, **kw)
        out = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f(pos, m, 1.0, 1e-12, **kw)
            out.append(time.perf_counter() - t0)
        return min(out), max(out)

    rows = []
    gains = {}
    for label, old, new, n, reps, kw in [("direct sum", direct_old, direct_new, 1000, 5, {}),
                                         ("direct sum", direct_old, direct_new, 10000, 2, {}),
                                         ("Barnes--Hut", bh_old, bh_new, 10000, 5, {"softening": 0.05}),
                                         ("Barnes--Hut", bh_old, bh_new, 100000, 3, {"softening": 0.05})]:
        pos, m = cloud(n)
        t_old = timings(old.calculate_forces, pos, m, reps, **kw)[0]
        numba.set_num_threads(1)
        t_one = timings(new.calculate_forces, pos, m, reps, **kw)[0]
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
        t_all = timings(new.calculate_forces, pos, m, reps, **kw)[0]
        rows.append(f"{label} & {n} & {t_old * 1e3:.0f} & {t_one * 1e3:.0f} & {t_all * 1e3:.0f} & "
                    f"{t_old / t_all:.0f}$\\times$ \\\\")
        gains[(label, n)] = t_old / t_all

    # thread scaling, fastest and slowest of the repeats
    threads = [1, 2, 4, 8]
    scaling = {}
    for label, f, n, reps in [("direct sum, N = 10^4", direct_new.calculate_forces, 10000, 3),
                              ("Barnes-Hut, N = 10^5", bh_new.calculate_forces, 100000, 3)]:
        pos, m = cloud(n)
        res = []
        for k in threads:
            numba.set_num_threads(k)
            res.append(timings(f, pos, m, reps, softening=0.05))
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
        scaling[label] = res

    # time per tree interaction, before (unsorted) and after sorting, one thread
    ns_list, per_old, per_new, inter = [1000, 10000, 100000], [], [], []
    numba.set_num_threads(1)
    for n in ns_list:
        pos, m = cloud(n)
        count = bh_old.count_interactions(pos, m).sum()
        reps = 3 if n < 100000 else 2
        per_old.append(timings(bh_old.calculate_forces, pos, m, reps, softening=0.05)[0] / count * 1e9)
        per_new.append(timings(bh_new.calculate_forces, pos, m, reps, softening=0.05)[0] / count * 1e9)
        inter.append(count / n)
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    return {"rows": rows, "gains": {f"{k[0]}|{k[1]}": v for k, v in gains.items()}, "threads": threads,
            "scaling": scaling, "ns_list": ns_list, "per_old": [float(x) for x in per_old],
            "per_new": [float(x) for x in per_new], "inter": [float(x) for x in inter]}


def parallel():
    print("parallel")
    data = measured("parallel", _measure_parallel)
    NUMBERS["speedTable"] = "\n".join(data["rows"])
    gains = data["gains"]
    num("directGain", gains["direct sum|10000"], ".0f")
    num("bhGainSmall", gains["Barnes--Hut|10000"], ".0f")
    num("bhGainLarge", gains["Barnes--Hut|100000"], ".0f")
    threads, scaling = data["threads"], data["scaling"]
    num("scaleDirect", scaling["direct sum, N = 10^4"][0][0] / scaling["direct sum, N = 10^4"][-1][0], ".1f")
    num("scaleBH", scaling["Barnes-Hut, N = 10^5"][0][0] / scaling["Barnes-Hut, N = 10^5"][-1][0], ".1f")
    num("scaleSpread", max(r[1] / r[0] for res in scaling.values() for r in res), ".1f")
    num("scaleFourDirect", scaling["direct sum, N = 10^4"][0][0] / scaling["direct sum, N = 10^4"][2][0], ".1f")
    num("scaleFourBH", scaling["Barnes-Hut, N = 10^5"][0][0] / scaling["Barnes-Hut, N = 10^5"][2][0], ".1f")
    ns_list, per_old, per_new, inter = data["ns_list"], data["per_old"], data["per_new"], data["inter"]
    num("nsOldSmall", per_old[0], ".0f")
    num("nsOldLarge", per_old[-1], ".0f")
    num("nsNewLarge", per_new[-1], ".0f")
    num("interSmall", inter[0], ".0f")
    num("interLarge", inter[-1], ".0f")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for label, res in scaling.items():
        best = np.array([r[0] for r in res])
        worst = np.array([r[1] for r in res])
        ax1.errorbar(threads, best[0] / best, yerr=[np.zeros(4), best[0] / best - best[0] / worst],
                     fmt="o-", capsize=3, label=label)
    ax1.plot(threads, threads, ls=":", color=FG, lw=1, label="ideal")
    ax1.axvline(4, color="0.6", lw=1, ls="--")
    ax1.text(4.1, 1.2, "4 physical cores", fontsize=8, color="0.4")
    ax1.set_xlabel("threads")
    ax1.set_ylabel("speed-up against 1 thread")
    ax1.set_title("Thread scaling (bars: slowest repeat)")
    ax1.legend(fontsize=8)
    ax2.semilogx(ns_list, per_old, "o-", label="phase 1: bodies in insertion order")
    ax2.semilogx(ns_list, per_new, "s-", label="phase 2: bodies sorted in tree order")
    ax2.set_xlabel("number of bodies N")
    ax2.set_ylabel("ns per interaction, one thread")
    ax2.set_title("Barnes-Hut: cost of one tree interaction")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "parallel.pdf")
    plt.close(fig)

# ---------------------------------------------------------------- phase 1 leftovers
def p3m_fix():
    print("p3m")
    from nbody_sim.integrators.force_calculators import numba_jit, p3m

    # first version: run with its own package from the tag, against its own exact direct sum
    snippet = (
        "import time, numpy as np\n"
        "from nbody_sim.integrators.force_calculators import p3m, vectorized\n"
        "rng = np.random.default_rng(0)\n"
        "pos = rng.standard_normal((1000, 3)); m = rng.uniform(0.5, 2.0, 1000)\n"
        "ref = vectorized.calculate_forces(pos, m, 1.0, 1e-12)\n"
        "t0 = time.perf_counter(); a = p3m.calculate_forces(pos, m, 1.0, 1e-12); t = time.perf_counter() - t0\n"
        "e = np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)\n"
        "print(np.median(e), np.percentile(e, 99), t)\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "archive", OLD], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        r = subprocess.run([str(Path(".venv/bin/python").absolute()), "-c", snippet], cwd=tmp,
                           env={"PYTHONPATH": str(Path(tmp) / "src"), "PATH": "", "MPLBACKEND": "Agg"},
                           capture_output=True, text=True, check=True)
    old_med, old_p99, old_t = (float(x) for x in r.stdout.split()[-3:])

    rng = np.random.default_rng(0)
    pos, m = rng.standard_normal((1000, 3)), rng.uniform(0.5, 2.0, 1000)
    ref = numba_jit.calculate_forces(pos, m, 1.0, 1e-12)
    p3m.calculate_forces(pos, m, 1.0, 1e-12)
    t0 = time.perf_counter()
    a = p3m.calculate_forces(pos, m, 1.0, 1e-12)
    new_t = time.perf_counter() - t0
    e = np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)
    num("pmOldMed", old_med, ".1e")
    num("pmOldMax", old_p99, ".1e")
    num("pmOldTime", old_t * 1e3, ".0f")
    num("pmNewMed", np.median(e), ".1e")
    num("pmNewMax", np.percentile(e, 99), ".1e")
    num("pmNewTime", new_t * 1e3, ".0f")

    # fixed 32^3 grid against the automatic grid, normal cloud, N = 10^5
    pos = np.random.default_rng(0).standard_normal((100000, 3))
    m = np.full(100000, 1e-5)
    for label, ng in [("Fixed", 32), ("Auto", None)]:
        p3m.calculate_forces(pos[:100], m[:100], 1.0, 1e-12, grid_size=ng)
        t0 = time.perf_counter()
        p3m.calculate_forces(pos, m, 1.0, 1e-12, grid_size=ng)
        num(f"grid{label}Time", time.perf_counter() - t0, ".1f")
    num("gridAutoSize", str(p3m.auto_grid_size(100000)), "")

    # uniform against concentrated bodies, N = 10^4
    from nbody_sim.integrators.force_calculators import barnes_hut
    for label, make in [("Uniform", lambda r: r.uniform(-1, 1, (10000, 3))), ("Normal", lambda r: r.standard_normal((10000, 3)))]:
        pos = make(np.random.default_rng(0))
        m = np.full(10000, 1e-4)
        ref = numba_jit.calculate_forces(pos, m, 1.0, 1e-12)
        for name, f in [("Pm", p3m.calculate_forces), ("Bh", barnes_hut.calculate_forces)]:
            f(pos, m, 1.0, 1e-12)
            t0 = time.perf_counter()
            a = f(pos, m, 1.0, 1e-12)
            num(f"dist{label}{name}Time", (time.perf_counter() - t0) * 1e3, ".0f")
            num(f"dist{label}{name}Err", np.median(np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)), ".1e")


def bh_momentum():
    print("barnes-hut momentum")
    from nbody_sim.galaxy import generate_galaxy_disk_scenario
    from nbody_sim.integrators.force_calculators import barnes_hut, numba_jit

    s = generate_galaxy_disk_scenario(n_stars=2000)
    a = s["integrator_args"]
    m = np.array(s["masses"])
    out = {}
    for name, f in [("Exact", numba_jit.calculate_forces),
                    ("Raw", lambda p, mm, **kw: barnes_hut.calculate_forces(p, mm, remove_net_force=False, **kw)),
                    ("Fix", lambda p, mm, **kw: barnes_hut.calculate_forces(p, mm, remove_net_force=True, **kw))]:
        nv = np.zeros((len(m), 2, 3, 1001))
        nv[:, 0, :, 0] = s["initial_positions"]
        nv[:, 1, :, 0] = s["initial_momenta"]
        out[name] = VelocityVerlet().set_force_calculator(f).run(
            nv, m, 1001, a["dt"], show_progress=False, save_every=2, G=1.0, tolerance=1e-12, softening=a["softening"])
        num(f"mom{name}P", np.linalg.norm(out[name][:, 1].sum(0), axis=0).max(), ".0e" if name != "Raw" else ".2f")
        num(f"mom{name}E", rel_energy_error(out[name], m, a["softening"]).max(), ".1e")
    for name in ["Raw", "Fix"]:
        d = np.linalg.norm(out[name][:, 0, :, -1] - out["Exact"][:, 0, :, -1], axis=1)
        num(f"mom{name}Centre", d[0], ".1e")
        num(f"mom{name}Star", np.median(d), ".2f")

# ---------------------------------------------------------------- phase 2: where the time goes
def profile():
    print("profile")
    import math

    import numba
    from numba import njit, prange

    from nbody_sim import graphing
    from nbody_sim.integrators.compiled import verlet_direct
    from nbody_sim.integrators.force_calculators import numba_jit
    from nbody_sim.integrators.registry import get_force_calculator
    from nbody_sim.simulation import calculate_jacobian_determinant_in_time

    # 1) share of the force in one integrator step (Python loop)
    rows = []
    for name, force, steps in [("dragonfly", "vectorized", 20000), ("dragonfly", "numba", 20000),
                               ("disk-galaxy-200", "numba", 500), ("disk-galaxy-5000", "barnes-hut", 40)]:
        nv, m, a = scenarios.consult_scenario(name)
        kernel = get_force_calculator(force)
        spent = [0.0]

        def timed(pos, masses, kernel=kernel, spent=spent, **kw):
            t0 = time.perf_counter()
            r = kernel(pos, masses, **kw)
            spent[0] += time.perf_counter() - t0
            return r

        x = np.zeros(nv.shape[:3] + (steps,))
        x[..., 0] = nv[..., 0]
        kw = {k: v for k, v in a.items() if k in ("tolerance", "softening")}
        kernel(nv[:, 0, :, 0], m.reshape(-1, 1), G=1.0, **kw)
        t0 = time.perf_counter()
        VelocityVerlet().set_force_calculator(timed).run(x, m, steps, a["dt"], show_progress=False, G=1.0, **kw)
        total = time.perf_counter() - t0
        per_step = total / (steps - 1) * 1e6
        rows.append(f"{name} & {len(m)} & {force} & {per_step:.1f} & {spent[0] / total * 100:.0f}\\,\\% \\\\")
    NUMBERS["stepTable"] = "\n".join(rows)

    # 2) compiled time loop against the Python loop, 3 bodies (dragonfly)
    nv, m, a = scenarios.consult_scenario("dragonfly")
    x = np.zeros(nv.shape[:3] + (20001,))
    x[..., 0] = nv[..., 0]
    y = x.copy()
    t0 = time.perf_counter()
    VelocityVerlet().set_force_calculator(numba_jit.calculate_forces).run(x, m, 20001, a["dt"], show_progress=False,
                                                                         G=1.0, tolerance=a["tolerance"])
    t_py = (time.perf_counter() - t0) / 20000
    verlet_direct(y[..., :3].copy(), m, 3, a["dt"], 1.0, a["tolerance"])
    t0 = time.perf_counter()
    verlet_direct(y, m, 20001, a["dt"], 1.0, a["tolerance"])
    t_c = (time.perf_counter() - t0) / 20000
    num("loopPy", t_py * 1e6, ".1f")
    num("loopC", t_c * 1e6, ".2f")
    num("loopGain", t_py / t_c, ".0f")
    num("loopSame", "yes" if np.array_equal(x, y) else "no", "")
    nv, m, a = scenarios.consult_scenario("dragonfly")
    t0 = time.perf_counter()
    velocity_verlet_integrator(nv.copy(), m, nv.shape[-1], G=1.0, show_progress=False, force_calculator="numba", **a)
    num("dragonflyNow", time.perf_counter() - t0, ".1f")
    num("dragonflySteps", (nv.shape[-1] - 1) * a["save_every"] / 1e6, ".1f")

    # 3) SIMD through fastmath, direct sum N = 10^4
    def make(fast):
        @njit(parallel=True, fastmath=fast)
        def k(pos, m, G, tol, eps2):
            n = pos.shape[0]
            acc = np.zeros_like(pos)
            for i in prange(n):
                ax = 0.0
                ay = 0.0
                az = 0.0
                for j in range(n):
                    if i != j:
                        dx = pos[j, 0] - pos[i, 0]
                        dy = pos[j, 1] - pos[i, 1]
                        dz = pos[j, 2] - pos[i, 2]
                        d = max(math.sqrt(dx * dx + dy * dy + dz * dz + eps2), tol)
                        f = G * m[j] / (d * d * d)
                        ax += f * dx
                        ay += f * dy
                        az += f * dz
                acc[i, 0] = ax
                acc[i, 1] = ay
                acc[i, 2] = az
            return acc
        return k

    pos = np.random.default_rng(0).standard_normal((10000, 3))
    m = np.full(10000, 1e-4)
    res = {}
    for label, k in [("Plain", make(False)), ("Fast", make(True))]:
        k(pos, m, 1.0, 1e-12, 0.0025)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            acc = k(pos, m, 1.0, 1e-12, 0.0025)
            ts.append(time.perf_counter() - t0)
        res[label] = (min(ts), acc)
    num("simdGain", res["Plain"][0] / res["Fast"][0], ".1f")
    num("simdDiff", np.abs(res["Fast"][1] - res["Plain"][1]).max() / np.abs(res["Plain"][1]).max(), ".0e")
    num("threads", str(numba.config.NUMBA_NUM_THREADS), "")

    # 4) whole runs: where the time goes
    rows = []
    for name in ["figure-8", "disk-galaxy-200"]:
        nv, m, a = scenarios.consult_scenario(name)
        steps = nv.shape[-1]
        dtf = a["dt"] * a.get("save_every", 1)
        part_t = {}
        t0 = time.perf_counter()
        out = velocity_verlet_integrator(nv.copy(), m, steps, G=1.0, show_progress=False, force_calculator="numba", **a)
        part_t["integration"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        h, k, u = total_energy(out, m, steps, 1.0, a.get("softening", 0.0))
        part_t["energy"] = time.perf_counter() - t0
        if len(m) <= 10:
            t0 = time.perf_counter()
            calculate_jacobian_determinant_in_time(velocity_verlet_integrator, len(m), steps, a["dt"],
                                                   initial_state=nv[..., 0], masses=m, force_calculator="numba",
                                                   save_every=a.get("save_every", 1))
            part_t["Jacobian"] = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as tmp:
            old_plot, old_anim = graphing.PLOT_DIR, graphing.ANIMATION_DIR
            graphing.PLOT_DIR, graphing.ANIMATION_DIR = Path(tmp) / "p", Path(tmp) / "a"
            try:
                t0 = time.perf_counter()
                graphing.create_visualizations(n_vars=out, n_mass=m, hamiltonian=h, kinetic_energy=k,
                                               potential_energy=u, jacobian_determinants=None, dt=dtf,
                                               time_steps=steps, run_name="p", show_plots=False, animate=False)
                part_t["plots"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                stride = max(1, round(steps / 400))
                fn = animation.animate_many_bodies if len(m) > 50 else animation.animate_few_bodies
                fn(out[..., ::stride], m, dtf * stride, Path(tmp) / "a.mp4", hamiltonian=h[::stride])
                part_t["animation"] = time.perf_counter() - t0
            finally:
                graphing.PLOT_DIR, graphing.ANIMATION_DIR = old_plot, old_anim
        total = sum(part_t.values())
        cells = " & ".join(f"{part_t[p]:.1f} ({part_t[p] / total * 100:.0f}\\,\\%)" if p in part_t else "--"
                           for p in ["integration", "energy", "Jacobian", "plots", "animation"])
        rows.append(f"{name} ({len(m)} bodies) & {cells} \\\\")
    NUMBERS["profileTable"] = "\n".join(rows)

# ---------------------------------------------------------------- verlet speed
def verlet_speed():
    print("verlet speed")

    class OldVerlet(VelocityVerlet):
        def step(self, *args, **kw):
            self._cache = None  # forget a(t+1): two force evaluations per step as before
            super().step(*args, **kw)

    nv, m, a = scenarios.consult_scenario("disk-galaxy-200")
    res = {}
    for label, cls in [("old", OldVerlet), ("new", VelocityVerlet)]:
        x = np.zeros(nv.shape[:3] + (1000,))
        x[..., 0] = nv[..., 0]
        t0 = time.perf_counter()
        res[label] = cls().set_force_calculator(vectorized.calculate_forces).run(
            x, m, 1000, a["dt"], show_progress=False, G=1.0, tolerance=1e-12, softening=a["softening"])
        num(f"speed{label.title()}", time.perf_counter() - t0, ".1f")
    num("speedSame", "yes" if np.array_equal(res["old"], res["new"]) else "no", "")


# ---------------------------------------------------------------- phase 3: solar system stability
def _solar_merged():
    """Solar system 2024-02-01 with Earth and Moon as one body, and the time unit in days."""
    from nbody_sim.analytics import stability

    nv, m, _ = scenarios.consult_scenario("solar-system-2024-02-01")
    m, state = stability.merge_bodies(m, nv[..., 0].copy(), 3, 4)
    raw = json.loads(Path("assets/jpl_data_20240201.json").read_text())["scenarios"]["solar-system-2024-02-01"]
    unit_days = np.sqrt(raw["length_scale"] ** 3 / (6.67430e-11 * raw["mass_scale"])) / 86400
    return m, state, unit_days


def _mercury_precession(out, m, every_years):
    """Arcsec per century, angle of mercury's eccentricity vector in the reference (x-y) plane."""
    r = out[1, 0] - out[0, 0]
    v = out[1, 1] / m[1] - out[0, 1] / m[0]
    h = np.cross(r, v, axis=0)
    e = np.cross(v, h, axis=0) / (m[0] + m[1]) - r / np.linalg.norm(r, axis=0)
    angle = np.unwrap(np.arctan2(e[1], e[0]))
    return np.polyfit(np.arange(len(angle)) * every_years, angle, 1)[0] * 100 * 206265


def precession():
    print("mercury precession, mars eccentricity")
    from nbody_sim.analytics import stability
    from nbody_sim.integrators.compiled import verlet_direct
    from nbody_sim.integrators.wisdom_holman import wisdom_holman_integrator

    m, state, unit_days = _solar_merged()

    def integrate(method, dt_days, years, every_years):
        every = round(every_years * 365.25 / dt_days)
        n = round(years / every_years) + 1
        x = np.zeros(state.shape + (n,))
        x[..., 0] = state
        if method == "wh":
            return wisdom_holman_integrator(x, m, n, dt_days / unit_days, save_every=every)
        return verlet_direct(x, m, n, dt_days / unit_days, 1.0, 1e-20, save_every=every)

    # 10-year samples: even Verlet with dt = 1 day turns mercury's perihelion by only ~0.4 rad between two
    # samples, well below the pi at which np.unwrap would pick the wrong branch
    rates = {}
    for method, dts in [("verlet", [1, 0.5, 0.25, 0.125]), ("wh", [8, 4, 2, 1])]:
        for dt_days in dts:
            rates[(method, dt_days)] = _mercury_precession(integrate(method, dt_days, 1000, 10), m, 10)
    ref = rates[("wh", 1)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for method, label, marker in [("verlet", "velocity Verlet", "o"), ("wh", "Wisdom-Holman", "s")]:
        dts = np.array([d for (k, d) in rates if k == method])
        err = np.array([abs(rates[(method, d)] - ref) for d in dts])
        keep = err > 0
        axes[0].loglog(dts[keep], err[keep], marker + "-", label=label)
    d = np.array([0.125, 8])
    axes[0].loglog(d, abs(rates[("verlet", 0.25)] - ref) * (d / 0.25) ** 2, ls=":", color=FG, lw=0.8, label=r"$\propto dt^2$")
    axes[0].axhline(43, color="tab:red", lw=0.8, ls="--", label="general relativity (43)")
    ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8]
    axes[0].set_xticks(ticks, [f"{x:g}" for x in ticks])
    axes[0].minorticks_off()
    axes[0].set_xlabel("time step (days)")
    axes[0].set_ylabel(f"|precession - {ref:.1f}| (arcsec / century)")
    axes[0].set_title("Mercury's perihelion precession, 1000 years")
    axes[0].legend(fontsize=7)

    for method, dt_days, label in [("verlet", 1, "velocity Verlet, dt = 1 day"), ("wh", 4, "Wisdom-Holman, dt = 4 days")]:
        out = integrate(method, dt_days, 2e5, 1000)
        _, e = stability.heliocentric_elements(out, m)
        axes[1].plot(np.arange(out.shape[-1]), e[4], label=label)  # one sample per 1000 years
        num("marsEmax" + ("Verlet" if method == "verlet" else "WH"), e[4].max(), ".2f")
    axes[1].set_xlabel("thousand years")
    axes[1].set_ylabel("eccentricity of Mars")
    axes[1].set_title("Mars over 200 000 years")
    axes[1].legend(fontsize=7)
    save(fig, "precession.pdf")
    plt.close(fig)
    num("precRef", ref, ".0f")
    num("precWHEight", rates[("wh", 8)], ".1f")
    num("precWHFour", rates[("wh", 4)], ".1f")
    num("precWHTwo", rates[("wh", 2)], ".1f")
    num("precVerletOne", rates[("verlet", 1)], ".0f")
    num("precVerletHalf", rates[("verlet", 0.5)], ".0f")
    num("precVerletQuarter", rates[("verlet", 0.25)], ".0f")
    num("precVerletEighth", rates[("verlet", 0.125)], ".0f")
    num("precVerletCoef", (rates[("verlet", 0.25)] - ref) / 0.25**2, ".0f")


def false_chaos():
    print("false chaos of two nearby orbits")
    from nbody_sim.analytics import stability

    m, state, unit_days = _solar_merged()
    keep = [0, 1]
    m2, s2 = m[keep], state[keep].copy()
    s2[:, 0], s2[:, 1] = to_com(m2, s2)
    dev = stability.perturb(m2, s2, 1e-8, np.random.default_rng(0)) - s2
    dt = 4 / unit_days
    steps = round(1000 * 365.25 / 4)
    n = 100
    t = np.arange(1, n + 1) * steps * dt
    years = t * unit_days / 365.25
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for f, label in [(stability.lyapunov_benettin, "two nearby orbits"), (stability.lyapunov_variational, "tangent vector")]:
        lam = f(m2, s2, dev, n, steps, dt)[0]
        log_sum = lam * t
        ax.plot(years / 1000, log_sum, label=label)
        num("falseLogSum" if f is stability.lyapunov_benettin else "tangentLogSum", log_sum[-1], ".1f")
    ax.set_xlabel("thousand years")
    ax.set_ylabel(r"$\sum \ln(d_k / d_0)$")
    ax.set_title("Sun and Mercury only (no chaos possible)")
    ax.legend(fontsize=8)
    save(fig, "false_chaos.pdf")
    plt.close(fig)


def to_com(m, state):
    from nbody_sim.utils import to_com_frame

    return to_com_frame(m, state[:, 0], state[:, 1])


def euler_instability():
    print("euler collinear instability")
    from nbody_sim.analytics import EulerCollinearSolution
    from nbody_sim.integrators.compiled import verlet_direct

    m = np.array([10.0, 1.0, 5.0])
    exact = EulerCollinearSolution().generate_analytical_trajectory(m, 2.0, 1.0, 1, 0.0)[..., 0]
    omega = exact[2, 1, 1] / m[2] / exact[2, 0, 0]
    period = 2 * np.pi / omega

    def advance(x, steps, dt):
        nv = np.zeros(x.shape + (2,))
        nv[..., 0] = x
        return verlet_direct(nv, m, 2, dt, 1.0, 1e-12, save_every=steps)[..., 1]

    # largest Floquet multiplier: eigenvalue of the one-period map, by central differences
    dt = period / round(period / 5e-4)
    steps = round(period / dt)
    h = 1e-11
    cols = [(advance(exact + h * e.reshape(exact.shape), steps, dt) - advance(exact - h * e.reshape(exact.shape), steps, dt)).ravel()
            / (2 * h) for e in np.eye(exact.size)]
    multiplier = np.abs(np.linalg.eigvals(np.array(cols).T)).max()
    lam = np.log(multiplier) / period

    old = git_json(OLD, "assets/special_three_body_scenarios.json")["scenarios"]["euler-collinear"]
    old_state = np.stack([np.array(old["initial_positions"]), np.array(old["initial_momenta"])], axis=1)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    chunk = round(0.05 * period / dt)
    t = np.arange(1, 61) * chunk * dt
    errors = {}
    for x0, label, key in [(old_state, "8-digit initial data (before)", "eulerBreakOld"), (exact, "exact initial data (now)", "eulerBreakNew")]:
        x, err = x0.copy(), []
        for k in range(60):
            x = advance(x, chunk, dt)
            th = omega * t[k]
            rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            err.append(np.abs(x[:, 0] - exact[:, 0] @ rot.T).max())
        err = errors[key] = np.array(err)
        ax.semilogy(t / period, err, label=label)
        num(key, t[np.argmax(err > 0.1)] / period, ".1f")
    # growth e^(lambda t) of the most unstable direction, drawn through the 8-digit curve at 1e-4: the error
    # needs a while to turn into that direction, so a line from t = 0 would sit too high
    k = np.argmax(errors["eulerBreakOld"] > 1e-4)
    ax.semilogy(t / period, 1e-4 * np.exp(lam * (t - t[k])), ls=":", color=FG, lw=0.8,
                label=rf"growth $e^{{\lambda t}}$, $\lambda = {lam:.2f}$ (Floquet)")
    ax.set_ylim(1e-10, 10)
    ax.set_xlabel("periods")
    ax.set_ylabel("largest position error")
    ax.set_title("Euler's collinear orbit (masses 10, 1, 5)")
    ax.legend(fontsize=7)
    save(fig, "euler_instability.pdf")
    plt.close(fig)
    num("eulerMultiplier", multiplier, ".1e")
    num("eulerLambda", lam, ".2f")
    num("eulerEfold", 1 / lam, ".2f")
    num("eulerPeriod", period, ".2f")
    num("eulerOldError", np.abs(old_state - exact).max(), ".1e")


def stability():
    print("solar system stability (needs the 50 Myr runs of scripts/stability_study.py)")
    runs = {dt: Path(f"outputs/stability/solar-system-2024-02-01_5e+07y_4copies_dt{dt}d_wisdom-holman/runs.npz")
            for dt in (4, 8)}
    if not all(p.exists() for p in runs.values()):
        print("  skipped: run scripts/stability_study.py --years 5e7 --copies 4 --dt-days 4 (and 8) first")
        return
    data = {dt: np.load(p) for dt, p in runs.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for dt, style in [(4, "-"), (8, "--")]:
        d = data[dt]
        t, lam = d["t_years"][1:], d["lam_per_year"] * 1e6
        for k in range(lam.shape[0]):
            axes[0].loglog(t, lam[k], style, lw=0.8, color=f"C{k}", label=f"dt = {dt} d" if k == 0 else None)
        half = lam.shape[1] // 2 - 1
        num(f"stabLam{'Four' if dt == 4 else 'Eight'}", np.median(lam[:, -1]), ".2f")
        num(f"stabRatio{'Four' if dt == 4 else 'Eight'}", np.median(lam[:, -1] / lam[:, half]), ".2f")
    t = data[4]["t_years"][1:]
    lam4 = data[4]["lam_per_year"] * 1e6
    axes[0].loglog(t, lam4[:, 0].mean() * t[0] / t, ls=":", color=FG, lw=0.8, label=r"$\propto 1/t$ (regular)")
    axes[0].axhspan(1 / 5, 1 / 4, color="tab:red", alpha=0.15, label="Lyapunov time 4-5 Myr (literature)")
    axes[0].set_xlabel("years")
    axes[0].set_ylabel(r"$\lambda(t)$ (1 / Myr)")
    axes[0].set_title("Finite-time Lyapunov exponent, 4 perturbed copies")
    axes[0].legend(fontsize=7)
    d = data[4]
    names = [str(n) for n in d["names"]]
    for i in range(1, len(names)):
        axes[1].plot(d["t_years"] / 1e6, d["e"][i], lw=0.5, label=names[i])
    axes[1].set_xlabel("million years")
    axes[1].set_ylabel("eccentricity")
    axes[1].set_title("Eccentricities (reference run, dt = 4 days)")
    axes[1].legend(fontsize=7, ncol=2)
    save(fig, "stability.png", dpi=160)
    plt.close(fig)
    num("stabMercuryEmax", d["e"][1].max(), ".2f")
    num("stabYears", d["t_years"][-1] / 1e6, ".0f")
    summary = json.loads(runs[4].with_name("summary.json").read_text())
    num("stabEnergy", summary["max_energy_error"], ".1e")


def relativity_precession():
    print("mercury precession with general relativity")
    from nbody_sim.config import DAY, SPEED_OF_LIGHT
    from nbody_sim.integrators.wisdom_holman import wisdom_holman_integrator

    m, state, unit_days = _solar_merged()
    raw = json.loads(Path("assets/jpl_data_20240201.json").read_text())["scenarios"]["solar-system-2024-02-01"]
    light_speed = SPEED_OF_LIGHT * unit_days * DAY / raw["length_scale"]  # model units
    dt_days, every_years, years = 4, 10, 1000
    every = round(every_years * 365.25 / dt_days)
    n = round(years / every_years) + 1
    rates = {}
    for gr in (False, True):
        x = np.zeros(state.shape + (n,))
        x[..., 0] = state
        out = wisdom_holman_integrator(x, m, n, dt_days / unit_days, save_every=every,
                                       light_speed=light_speed if gr else None)
        rates[gr] = _mercury_precession(out, m, every_years)
    num("precNewton", rates[False], ".0f")
    num("precGR", rates[True], ".0f")
    num("precGRDiff", rates[True] - rates[False], ".1f")


def chaos():
    print("MEGNO (needs outputs/stability/chaos_indicators/megno.npz from scripts/chaos_indicators.py)")
    path = Path("outputs/stability/chaos_indicators/megno.npz")
    if not path.exists():
        print("  skipped: run scripts/chaos_indicators.py --no-show first")
        return
    d = np.load(path, allow_pickle=False)
    base = "solar-system-2024-02-01_5e+07y_4copies_"
    runs = [("dt8d_wisdom-holman", "8 days", "Eight"), ("dt4d_wisdom-holman", "4 days", "Four"),
            ("dt4d_wisdom-holman_gr", "4 days, relativity", "FourGR"), ("dt2d_wisdom-holman_gr", "2 days, relativity", "TwoGR")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, (run, label, key) in enumerate(runs):
        t, y = d[f"{base}{run}/t_years"] / 1e6, d[f"{base}{run}/megno_full"]
        for c in range(y.shape[0]):
            axes[0].semilogy(t, y[c], lw=0.8, color=f"C{k}", label=label if c == 0 else None)
        num(f"megno{key}", y[:, -1].mean(), ".2f" if y[:, -1].mean() < 10 else ".0f")
    axes[0].semilogy(d["model_t_years"] / 1e6, d["model_megno"], ls="--", color=FG, lw=0.8,
                     label=r"model: shear + chaos, $\tau$ = 5 Myr")
    axes[0].axhline(2, color=FG, lw=0.5)
    axes[0].set_xlim(0, 200)
    axes[0].set_xlabel("million years")
    axes[0].set_ylabel(r"$\langle Y\rangle$")
    axes[0].set_title("MEGNO of the full tangent vector, 4 copies")
    axes[0].legend(fontsize=7)
    run = f"{base}dt4d_wisdom-holman_gr"
    t, sec = d[f"{run}/t_years"][1:] / 1e6, d[f"{run}/megno_secular"][:, 0]  # mercury, every copy
    for c in range(sec.shape[0]):
        axes[1].plot(t, sec[c], lw=0.8, color=f"C{c}", label=f"copy {c + 1}")
    axes[1].axhline(2, color=FG, lw=0.5)
    axes[1].set_xlabel("million years")
    axes[1].set_ylabel(r"$\langle Y\rangle$")
    axes[1].set_title("MEGNO of Mercury's secular part (4 days, relativity)")
    axes[1].legend(fontsize=7)
    save(fig, "megno.png", dpi=160)
    plt.close(fig)
    half = np.searchsorted(t, t[-1] / 2)
    num("megnoSecYears", t[-1], ".0f")
    num("megnoSecHalfYears", t[half], ".0f")
    num("megnoSecHalfMin", sec[:, half].min(), ".2f")
    num("megnoSecHalfMax", sec[:, half].max(), ".2f")
    num("megnoSecEndMin", sec[:, -1].min(), ".2f")
    num("megnoSecEndMax", sec[:, -1].max(), ".2f")
    num("megnoChaosExpected", 2 + 0.5 * t[-1] / 5, ".0f")


PARTS = [galaxy, animations, softening, jacobian, kepler, convergence, fixed_centres, jpl, periodic, verlet_speed,
         barnes_hut, big_galaxy, validation, parallel, p3m_fix, bh_momentum, profile,
         precession, false_chaos, euler_instability, stability,
         relativity_precession, chaos]

if __name__ == "__main__":
    import resource
    import sys

    if len(sys.argv) == 1:
        # every part in its own process, so the memory of one part (large galaxy, p3m grids) is
        # freed before the next; all in one process ran out of memory on an 8 GB laptop
        for part in PARTS:
            subprocess.run([sys.executable, __file__, part.__name__], check=True,
                           env={**os.environ, "MAKE_FIGURES_ALL": "1"})
        sys.exit(0)

    chosen = sys.argv[1:]
    timing_parts = {"parallel", "profile", "verlet_speed", "barnes_hut", "p3m_fix", "big_galaxy"}
    load = os.getloadavg()[0]
    if timing_parts & set(chosen) and load > 1.5:
        print(f"  warning: load average {load:.1f} before timing; other programs are running and the measured "
              "speeds will be lower and noisier. Rerun these parts when the computer is idle.")
    cache = Path("outputs/report_numbers.json")  # numbers of all parts, shared between the processes
    if cache.exists():
        NUMBERS.update(json.loads(cache.read_text()))
    for part in PARTS:
        if part.__name__ in chosen:
            part()
            if not DARK:
                cache.parent.mkdir(exist_ok=True)
                cache.write_text(json.dumps(NUMBERS))
    if DARK:
        sys.exit(0)  # figures for the website only
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"  {' '.join(chosen)}: peak memory {peak:.1f} GB")
    tables = ["fcOldTable", "periodicTable", "validationTable", "speedTable", "stepTable", "profileTable"]
    if any(k not in NUMBERS for k in tables + ["speedSame"]):
        if not os.environ.get("MAKE_FIGURES_ALL"):
            print("  numbers.tex not written yet: some parts have never run (run the script without arguments once)")
        sys.exit(0)
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUMBERS.items() if k not in tables]
    lines += ["\\newcommand{\\" + k + "}{" + NUMBERS[k] + "}" for k in tables]
    Path("docs/report/numbers.tex").write_text("% generated by make_figures.py\n" + "\n".join(lines) + "\n")
    print("done:", ", ".join(sorted(NUMBERS)))
