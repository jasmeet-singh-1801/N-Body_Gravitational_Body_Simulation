"""
Figures and numbers for the report: old results next to new ones.

The integrators are bit-for-bit the same as in the course version, so old results are
recomputed with the current integrator and the old inputs or old methods:
old scenario files and old animation code are read from git history.

Usage (from the repository root, needs ffmpeg):
    python docs/report/make_figures.py
Writes docs/report/figures/*.pdf|png and docs/report/numbers.tex.
"""
import importlib.util
import json
import subprocess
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

OUT = Path("docs/report/figures")
OUT.mkdir(parents=True, exist_ok=True)
NUMBERS = {}
OLD = "course-submission"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})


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
    out_old = run(nv_old, m_old, 1001, 0.01)  # course defaults: dt = 0.01, no softening

    nv_new, m_new, a = scenarios.consult_scenario("disk-galaxy-sparse")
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
    fig.savefig(OUT / "galaxy_snapshots.png", dpi=150)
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
    fig.savefig(OUT / "galaxy_diagnostics.pdf")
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

        names = ["figure-8", "inner_solar_system_20240201", "euler-collinear"]
        fig, axes = plt.subplots(2, 3, figsize=(12, 9), gridspec_kw={"height_ratios": [1, 1.15]})
        for col, name in enumerate(names):
            nv, m, a = scenarios.consult_scenario(name)
            steps = min(nv.shape[-1], 1000)
            out = run(nv, m, steps, a["dt"])
            frames = out[..., ::10]
            colors = plt.colormaps["viridis"](np.linspace(0, 1, len(m)))
            old_anim.animate_n_bodies_trail(frames, m, frames.shape[-1], a["dt"] * 10, colors,
                                            np.max(frames[:, 0]), 200, tmp / f"old{col}.mp4",
                                            title_text=f"{name.replace('-', ' ').title()} - Orbital Motion")
            plt.close("all")
            h, _, _ = total_energy(out, m, steps)
            animation.animate_few_bodies(frames, m, a["dt"] * 10, tmp / f"new{col}.mp4",
                                         title=animation.pretty_name(name), body_names=scenarios.body_names(name),
                                         hamiltonian=h[::10])
            for row, tag in enumerate(["old", "new"]):
                last_frame(tmp / f"{tag}{col}.mp4", tmp / f"{tag}{col}.png")
                img = plt.imread(tmp / f"{tag}{col}.png")
                axes[row, col].imshow(crop_to_content(img) if tag == "old" else img)
                axes[row, col].axis("off")
            axes[0, col].set_title(f"before: {name}")
            axes[1, col].set_title(f"after: {name}")
        fig.savefig(OUT / "animation_before_after.png", dpi=170)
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
    fig.savefig(OUT / "softening.pdf")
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
    fig.savefig(OUT / "jacobian.pdf")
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
    fig.savefig(OUT / "kepler.pdf")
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
    fig.savefig(OUT / "convergence.pdf")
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

    nv_new, _, a = scenarios.consult_scenario("two-fixed-centers")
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
    fig.savefig(OUT / "fixed_centres.pdf")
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
    name = "complete_solar_system_20240201"
    old = git_json("5ffdb9f^", "assets/jpl_data_20240201.json")["scenarios"][name]
    m = np.array(old["masses"])
    nv_old = np.zeros((len(m), 2, 3, 1))
    nv_old[:, 0, :, 0] = old["initial_positions"]
    nv_old[:, 1, :, 0] = old["initial_momenta"]
    nv_new, _, a = scenarios.consult_scenario(name)
    steps, dt = nv_new.shape[-1], a["dt"]
    out_old, out_new = run(nv_old, m, steps, dt), run(nv_new, m, steps, dt)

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
    fig.savefig(OUT / "jpl_frame.pdf")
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
    for name in ["figure-8", "butterfly-1", "broucke-r-1", "dragonfly"]:
        old, new = old_all[name], new_all[name]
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
        fmt = lambda v: latex_number(format(v, ".1e"))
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

    limits = {"vectorized": 3000, "numba": 10000, "p3m": 1000, "barnes-hut": 100000}
    ns = [100, 300, 1000, 3000, 10000, 30000, 100000]
    times = {}
    for name, n_max in limits.items():
        f = get_force_calculator(name)
        kw = {} if name == "p3m" else {"softening": 0.05}
        times[name] = {n: timed(f, *cloud(n), **kw) for n in ns if n <= n_max}
    slopes = {k: np.polyfit(np.log([n for n in d if n >= 1000]), np.log([d[n] for n in d if n >= 1000]), 1)[0]
              for k, d in times.items() if sum(n >= 1000 for n in d) >= 2}

    pos, m = cloud(10000, seed=1)
    ref = get_force_calculator("numba")(pos, m, 1.0, 1e-12, softening=0.05)
    bh = get_force_calculator("barnes-hut")
    thetas = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    med, p99, cost = [], [], []
    for th in thetas:
        err = np.linalg.norm(bh(pos, m, 1.0, 1e-12, softening=0.05, theta=th) - ref, axis=1) / np.linalg.norm(ref, axis=1)
        med.append(np.median(err))
        p99.append(np.percentile(err, 99))
        cost.append(timed(bh, pos, m, softening=0.05, theta=th) / times["numba"][10000])
    force = m[:, None] * bh(pos, m, 1.0, 1e-12, softening=0.05)
    num("bhMomentum", np.linalg.norm(force.sum(0)) / np.abs(force).sum(), ".0e")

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
    fig.savefig(OUT / "barnes_hut.pdf")
    plt.close(fig)

    num("bhSlope", slopes["barnes-hut"], ".2f")
    num("directSlope", slopes["numba"], ".2f")
    num("bhTenK", times["barnes-hut"][10000] * 1e3, ".0f")
    num("directTenK", times["numba"][10000], ".1f")
    num("bhHundredK", times["barnes-hut"][100000], ".1f")
    num("bhSpeedup", times["numba"][10000] / times["barnes-hut"][10000], ".0f")
    num("pmThousand", times["p3m"][1000], ".1f")
    num("directThousand", times["numba"][1000] * 1e3, ".0f")
    num("bhMedHalf", med[thetas.index(0.5)], ".1e")
    num("bhPHalf", p99[thetas.index(0.5)], ".1e")
    num("bhMedTenth", med[0], ".1e")


def big_galaxy():
    print("big galaxy")
    runs = {}
    for name, force in [("disk-galaxy-sparse", "vectorized"), ("disk-galaxy", "barnes-hut")]:
        nv, m, a = scenarios.consult_scenario(name)
        t0 = time.perf_counter()
        out = velocity_verlet_integrator(nv.copy(), m, nv.shape[-1], G=1.0, show_progress=False,
                                         force_calculator=force, **a)
        runs[name] = (out, m, a, time.perf_counter() - t0)
    out, m, a, seconds = runs["disk-galaxy"]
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
    fig.savefig(OUT / "big_galaxy.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for name, label in [("disk-galaxy-sparse", "200 stars, direct sum"), ("disk-galaxy", "5000 stars, Barnes-Hut")]:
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
    fig.savefig(OUT / "big_galaxy_diagnostics.pdf")
    plt.close(fig)

    o_s = runs["disk-galaxy-sparse"][0]
    num("bigSeconds", seconds / 60, ".1f")
    num("bigE", rel_energy_error(out, m, a["softening"]).max(), ".1e")
    num("bigZstart", out[1:, 0, 2, 0].std(), ".3f")
    num("bigZend", out[1:, 0, 2, -1].std(), ".3f")
    num("sparseZend", o_s[1:, 0, 2, -1].std(), ".2f")
    num("bigP", np.linalg.norm(out[:, 1].sum(0), axis=0).max(), ".2f")
    num("bigComDrift", np.linalg.norm(out[:, 1].sum(0), axis=0).max() / m.sum() * 10, ".3f")

# ---------------------------------------------------------------- validation script, old and new
def validation():
    print("validation script")
    plots = ["01_two_body_error_analysis", "02_two_body_kepler_verification", "03_euler_error_analysis",
             "04_lagrange_error_analysis", "05_two_body_convergence", "06_two_vs_three_body_comparison"]
    env = {"MPLBACKEND": "Agg", "PATH": ""}
    python = str(Path(".venv/bin/python").absolute())  # resolve() would follow the venv symlink to system python
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old_dir, new_dir = tmp / "old", tmp / "new"
        old_dir.mkdir()
        new_dir.mkdir()
        # the course version, unpacked from the tag (read-only for git)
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
        fig.savefig(OUT / "validation_before_after.png", dpi=170)
        plt.close(fig)

# ---------------------------------------------------------------- verlet speed
def verlet_speed():
    print("verlet speed")

    class OldVerlet(VelocityVerlet):
        def step(self, *args, **kw):
            self._cache = None  # forget a(t+1): two force evaluations per step as before
            super().step(*args, **kw)

    nv, m, a = scenarios.consult_scenario("disk-galaxy-sparse")
    res = {}
    for label, cls in [("old", OldVerlet), ("new", VelocityVerlet)]:
        x = np.zeros(nv.shape[:3] + (1000,))
        x[..., 0] = nv[..., 0]
        t0 = time.perf_counter()
        res[label] = cls().set_force_calculator(vectorized.calculate_forces).run(
            x, m, 1000, a["dt"], show_progress=False, G=1.0, tolerance=1e-12, softening=a["softening"])
        num(f"speed{label.title()}", time.perf_counter() - t0, ".1f")
    num("speedSame", "yes" if np.array_equal(res["old"], res["new"]) else "no", "")


PARTS = [galaxy, animations, softening, jacobian, kepler, convergence, fixed_centres, jpl, periodic, verlet_speed,
         barnes_hut, big_galaxy, validation]

if __name__ == "__main__":
    import sys
    chosen = sys.argv[1:] or [p.__name__ for p in PARTS]
    cache = Path("outputs/report_numbers.json")  # lets single parts be rerun
    if cache.exists():
        NUMBERS.update(json.loads(cache.read_text()))
    for part in PARTS:
        if part.__name__ in chosen:
            part()
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(NUMBERS))
    tables = ["fcOldTable", "periodicTable", "validationTable"]
    if any(k not in NUMBERS for k in tables + ["speedSame"]):
        sys.exit("numbers.tex not written: some parts have never run, run the script without arguments once")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUMBERS.items() if k not in tables]
    lines += ["\\newcommand{\\" + k + "}{" + NUMBERS[k] + "}" for k in tables]
    Path("docs/report/numbers.tex").write_text("% generated by make_figures.py\n" + "\n".join(lines) + "\n")
    print("done:", ", ".join(sorted(NUMBERS)))
