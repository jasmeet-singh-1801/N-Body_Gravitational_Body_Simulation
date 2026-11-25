"""
Cost of one force evaluation against the number of bodies N, and the accuracy of Barnes-Hut
against the opening angle theta.

Bodies: Plummer-like random cloud (standard normal positions), equal masses, softening 0.05.
Each calculator is timed up to the largest N where one call stays below about MAX_SECONDS.
The fitted slope uses the points with N >= 1000, where the asymptotic cost dominates.

Usage:
    python scripts/scaling_study.py            # about 2 minutes
    python scripts/scaling_study.py --no-show
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nbody_sim.integrators.registry import get_force_calculator

N_VALUES = [100, 300, 1000, 3000, 10000, 30000, 100000]
MAX_SECONDS = 5.0
SOFTENING = 0.05
THETAS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
THETA_N = 10000
OUT_DIR = Path("outputs/benchmarks")


def cloud(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 3)), np.full(n, 1.0 / n)


def time_call(f, pos, m, **kw):
    f(pos, m, 1.0, 1e-12, softening=SOFTENING, **kw)  # compile / warm up
    repeats = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(repeats):
            f(pos, m, 1.0, 1e-12, softening=SOFTENING, **kw)
        elapsed = time.perf_counter() - t0
        if elapsed > 0.2 or repeats >= 64:
            return elapsed / repeats
        repeats *= 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # p3m does not support softening, it is timed without
    names = ["vectorized", "numba", "p3m", "barnes-hut"]
    times = {name: {} for name in names}
    for name in names:
        f = get_force_calculator(name)
        for n in N_VALUES:
            if name == "vectorized" and n > 3000:
                break  # needs an (N, N, 3) array: 2 GB at N = 10000
            pos, m = cloud(n)
            if name == "p3m":
                f(pos, m, 1.0, 1e-12)
                t0 = time.perf_counter()
                f(pos, m, 1.0, 1e-12)
                t = time.perf_counter() - t0
            else:
                t = time_call(f, pos, m)
            times[name][n] = t
            print(f"{name:11s} N={n:6d}  {t * 1e3:10.2f} ms", flush=True)
            if t > MAX_SECONDS:
                break

    slopes = {}
    for name, d in times.items():
        ns = np.array([n for n in d if n >= 1000])
        if len(ns) >= 2:
            slopes[name] = np.polyfit(np.log(ns), np.log([d[n] for n in ns]), 1)[0]

    # accuracy against theta, reference: exact direct sum
    pos, m = cloud(THETA_N, seed=1)
    ref = get_force_calculator("numba")(pos, m, 1.0, 1e-12, softening=SOFTENING)
    bh = get_force_calculator("barnes-hut")
    rows = []
    for theta in THETAS:
        a = bh(pos, m, 1.0, 1e-12, softening=SOFTENING, theta=theta)
        err = np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)
        rows.append((theta, np.median(err), np.percentile(err, 99), time_call(bh, pos, m, theta=theta)))
        print(f"theta={theta:.1f}  median error {rows[-1][1]:.1e}  99% {rows[-1][2]:.1e}  {rows[-1][3] * 1e3:.1f} ms")
    t_direct = time_call(get_force_calculator("numba"), pos, m)

    with open(OUT_DIR / "scaling.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["calculator", "N", "seconds"])
        for name, d in times.items():
            for n, t in d.items():
                w.writerow([name, n, f"{t:.6g}"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, d in times.items():
        ns = np.array(list(d))
        label = f"{name} (slope {slopes[name]:.2f})" if name in slopes else name
        ax1.loglog(ns, [d[n] for n in ns], "o-", label=label)
    n_ref = np.array([1e3, 1e5])
    t_ref = times["barnes-hut"][1000]
    ax1.loglog(n_ref, t_ref * (n_ref / 1e3) ** 2, "k:", lw=1, label=r"$\propto N^2$")
    ax1.loglog(n_ref, t_ref * (n_ref / 1e3) * np.log(n_ref) / np.log(1e3), "k--", lw=1, label=r"$\propto N \log N$")
    ax1.set_xlabel("number of bodies N")
    ax1.set_ylabel("seconds per force evaluation")
    ax1.set_title("Cost of one force evaluation")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", alpha=0.3)

    th = [r[0] for r in rows]
    ax2.semilogy(th, [r[1] for r in rows], "o-", label="median relative force error")
    ax2.semilogy(th, [r[2] for r in rows], "s-", label="99th percentile")
    ax2.set_xlabel(r"opening angle $\theta$")
    ax2.set_title(f"Barnes-Hut accuracy, N = {THETA_N}")
    ax2.grid(True, which="both", alpha=0.3)
    ax3 = ax2.twinx()
    ax3.plot(th, [r[3] / t_direct for r in rows], "^--", color="C3", label="time / direct sum")
    ax3.set_ylabel("time relative to direct sum", color="C3")
    lines = ax2.get_legend_handles_labels()[0] + ax3.get_legend_handles_labels()[0]
    ax2.legend(lines, [h.get_label() for h in lines], fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "scaling.png", dpi=150)
    print("fitted slopes (N >= 1000):", {k: round(v, 2) for k, v in slopes.items()})
    print(f"saved {OUT_DIR / 'scaling.png'} and scaling.csv")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
