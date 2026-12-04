"""
MEGNO (Cincotta & Simo 2000, stability.megno) for every saved stability run, from the full tangent vector and,
where stored, from its secular part (eccentricity vector and orbit normal, stability.secular_deviation).
Reads runs.npz of finished runs and the checkpoints of unfinished ones; runs shorter than 0.9 Myr are skipped.

<Y> -> 2 for regular motion (linear shear), 2 + lambda t / 2 for chaos. The chaotic part only shows once it
is larger than the shear part: the full vector has |delta| ~ n t + exp(lambda t) with n Mercury's mean
motion, so with a Lyapunov time of 5 Myr the exponential is hidden until about 125 Myr (dashed curve; it
assumes both parts start at the same size). The secular part has a much smaller shear (secular
frequencies instead of orbital ones), so it shows chaos earlier.

Usage:
    python scripts/chaos_indicators.py
    python scripts/chaos_indicators.py --no-show
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from nbody_sim.analytics import stability

sys.path.insert(0, str(Path(__file__).parent))
from stability_study import OUT, setup  # noqa: E402

SCENARIO = "solar-system-2024-02-01"
TAU_MYR = 5.0  # Lyapunov time of the inner solar system, Laskar (1989), Sussman & Wisdom (1992)


def load_runs(unit_years):
    """Yields (name, t_years with 0 first, log growth (copies, intervals + 1), secular log or None, finished)."""
    for run in sorted(OUT.iterdir()):
        if (run / "runs.npz").exists():
            with np.load(run / "runs.npz") as d:
                if "lam_per_year" not in d.files or d["t_years"][-1] < 9e5:
                    continue
                t, lam = d["t_years"], d["lam_per_year"]
                secular = d["secular_log"] if "secular_log" in d.files else None
            yield run.name, t, np.concatenate([np.zeros((len(lam), 1)), lam * t[1:]], axis=1), secular, True
        elif checkpoints := sorted(run.glob("copy*.checkpoint.npz")):
            logs, secular = [], []
            for c in checkpoints:
                with np.load(c) as ck:
                    interval = ck["params"][1] * ck["params"][2] * unit_years
                    done = int(ck["done"])
                    t = np.arange(done + 1) * interval
                    logs.append(np.concatenate([[0.0], ck["lam"] / unit_years * t[1:]]))
                    secular.append(ck["secular"])
            n = min(len(x) for x in logs)  # copies may stop at different checkpoints
            yield run.name, t[:n], np.array([x[:n] for x in logs]), np.array([s[:n - 1] for s in secular]), False


def hidden_until(n_per_year, tau_years):
    """Time at which exp(t / tau) catches up with n t."""
    t = np.logspace(5, 10, 100001)
    return t[np.argmax(t / tau_years > np.log(n_per_year * t))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-show", action="store_true")
    opts = parser.parse_args()

    _, _, names, _, unit_years, _ = setup(SCENARIO)
    results = {}
    print(f"{'run':70s} {'Myr':>5s}  <Y> full vector per copy          <Y> secular (largest planet)")
    for name, t, log, secular, finished in load_runs(unit_years):
        full = np.array([stability.megno(t, x)[1] for x in log])
        sec = None
        if secular is not None and np.isfinite(secular).all():
            sec = np.array([[stability.megno(t[1:], s[:, i])[1] for i in range(s.shape[1])] for s in secular])
        results[name] = t, full, sec
        label = name if finished else name + " (unfinished)"
        sec_text = ""
        if sec is not None:
            i = sec[:, :, -1].max(0).argmax()
            sec_text = f"{sec[:, i, -1].min():.2f}-{sec[:, i, -1].max():.2f} ({names[i + 1]})"
        print(f"{label:70s} {t[-1] / 1e6:5.1f}  " + " ".join(f"{y:7.2f}" for y in full[:, -1]) + f"   {sec_text}")

    mercury = names.index("mercury")
    with np.load(OUT / "solar-system-2024-02-01_5e+07y_4copies_dt4d_wisdom-holman" / "runs.npz") as d:
        a = d["a"][mercury].mean()
    n_mercury = 2 * np.pi / a**1.5  # rad per year, Kepler's third law in AU, years and solar masses
    t_model = np.linspace(0, 2e8, 20001)
    _, y_model = stability.megno(t_model, np.log(1 + n_mercury * t_model + np.exp(t_model / (TAU_MYR * 1e6))))
    print(f"\nwith tau = {TAU_MYR} Myr the exponential overtakes Mercury's shear (n = {n_mercury:.1f} / yr) at "
          f"{hidden_until(n_mercury, TAU_MYR * 1e6) / 1e6:.0f} Myr; model <Y> at 50 Myr: "
          f"{np.interp(5e7, t_model, y_model):.2f}")

    out = OUT / "chaos_indicators"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "megno.npz", **{f"{k}/t_years": v[0] for k, v in results.items()},
                        **{f"{k}/megno_full": v[1] for k, v in results.items()},
                        **{f"{k}/megno_secular": v[2] for k, v in results.items() if v[2] is not None},
                        model_t_years=t_model, model_megno=y_model)
    plot(results, t_model, y_model, names, out, show=not opts.no_show)
    print(f"saved {out}")


def plot(results, t_model, y_model, names, out, show):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    long_runs = [k for k in results if results[k][0][-1] > 1e7]
    for c, name in zip(colours, long_runs):
        t, full, _ = results[name]
        short = name.replace("solar-system-2024-02-01_", "").replace("_wisdom-holman", "")
        for k, y in enumerate(full):
            axes[0].semilogy(t[1:] / 1e6, y[1:], color=c, lw=0.8, label=short if k == 0 else None)
    axes[0].semilogy(t_model[1:] / 1e6, y_model[1:], "k--", lw=1,
                     label=f"model: shear + chaos with $\\tau$ = {TAU_MYR:g} Myr")
    axes[0].axhline(2, color="grey", lw=0.6)
    axes[0].set_xlim(0, 200)
    axes[0].set_xlabel("million years")
    axes[0].set_ylabel(r"$\langle Y \rangle$")
    axes[0].set_title("MEGNO of the full tangent vector (all copies)")
    axes[0].legend(fontsize=7)

    with_secular = [k for k in long_runs if results[k][2] is not None]
    if with_secular:
        name = with_secular[0]
        t, _, sec = results[name]
        for i, planet in enumerate(names[1:]):
            axes[1].plot(t[1:] / 1e6, sec[0, i], lw=0.8, label=planet)
        axes[1].axhline(2, color="grey", lw=0.6)
        axes[1].set_title("MEGNO of the secular part (copy 0)\n" + name.replace("solar-system-2024-02-01_", ""),
                          fontsize=9)
        axes[1].set_xlabel("million years")
        axes[1].set_ylabel(r"$\langle Y \rangle$")
        axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "megno.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
