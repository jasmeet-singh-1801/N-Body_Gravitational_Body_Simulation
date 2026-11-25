"""
Error analysis of the finite-difference Jacobian determinant.

Left:  per-step error |det J - 1| for velocity verlet (exact value 1) against the
       relative step h, for forward and central differences. Truncation error
       falls with h (slope 1 or 2), round-off grows like eps/h.
Right: volume change prod(det J) - 1 over a run for the three integrators.
       Only explicit euler should leave the noise floor.

Usage:
    python scripts/jacobian_error_analysis.py
    python scripts/jacobian_error_analysis.py -s euler-collinear --steps 2000 --no-show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nbody_sim import scenarios
from nbody_sim.simulation import (
    calculate_jacobian_determinant_in_time,
    explicit_euler_integrator,
    symplectic_euler_integrator,
    velocity_verlet_integrator,
)

OUT_DIR = Path("outputs/validation")


def parse_args():
    parser = argparse.ArgumentParser(description="Error analysis of the Jacobian determinant.")
    parser.add_argument("-s", "--scenario", default="figure-8")
    parser.add_argument("--steps", type=int, default=1000, help="steps for the volume-over-time panel")
    parser.add_argument("--samples", type=int, default=40, help="steps averaged per h")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def dets(integrator, n_vars, m, args, steps, **kw):
    return calculate_jacobian_determinant_in_time(
        integrator, len(m), steps, args["dt"], initial_state=n_vars[..., 0], masses=m,
        tolerance=args["tolerance"], softening=args.get("softening", 0.0),
        force_calculator="vectorized", **kw)


def main():
    opts = parse_args()
    n_vars, m, args = scenarios.consult_scenario(opts.scenario)

    hs = np.logspace(-11, -2, 19)
    print(f"{opts.scenario}: per-step |det J - 1|, velocity verlet, mean over {opts.samples} steps")
    print(f"{'h':>8s} {'forward':>10s} {'central':>10s}")
    err = {}
    for central in (False, True):
        err[central] = np.array([
            np.abs(dets(velocity_verlet_integrator, n_vars, m, args, opts.samples + 1,
                        perturbation=h, central=central)[1:] - 1).mean()
            for h in hs
        ])
    for h, f, c in zip(hs, err[False], err[True]):
        print(f"{h:8.0e} {f:10.2e} {c:10.2e}")

    print(f"\nvolume change over {opts.steps} steps (central, h = 1e-5)")
    volume = {}
    for label, integrator in [("velocity verlet", velocity_verlet_integrator),
                              ("symplectic euler", symplectic_euler_integrator),
                              ("explicit euler", explicit_euler_integrator)]:
        volume[label] = np.cumprod(dets(integrator, n_vars, m, args, opts.steps)) - 1
        print(f"  {label:17s} max |prod det - 1| = {np.abs(volume[label]).max():.2e}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.loglog(hs, err[False], "o-", label="forward")
    ax1.loglog(hs, err[True], "s-", label="central")
    # reference slopes through the smallest-h point
    ax1.loglog(hs, err[True][0] * hs[0] / hs, "k:", lw=1, label=r"$\propto \epsilon / h$ (round-off)")
    # truncation slopes through the largest-h point
    ax1.loglog(hs[-6:], err[False][-1] * hs[-6:] / hs[-1], "C0--", lw=1, label=r"$\propto h$")
    ax1.loglog(hs[-6:], err[True][-1] * (hs[-6:] / hs[-1]) ** 2, "C1--", lw=1, label=r"$\propto h^2$")
    ax1.axvline(1e-5, color="0.6", lw=1, ls="--")
    ax1.set_xlabel("relative step h")
    ax1.set_ylabel(r"mean per-step $|\det J - 1|$")
    ax1.set_title("Finite-difference error, velocity Verlet")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    t = np.arange(opts.steps) * args["dt"]
    for label, v in volume.items():
        ax2.semilogy(t, np.abs(v) + 1e-17, label=label)
    ax2.set_xlabel("time")
    ax2.set_ylabel(r"$|\prod \det J - 1|$")
    ax2.set_title("Phase-space volume change")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)
    fig.suptitle(opts.scenario)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"jacobian_error_{opts.scenario}.png"
    fig.savefig(path, dpi=150)
    print(f"\nsaved {path}")
    if not opts.no_show:
        plt.show()


if __name__ == "__main__":
    main()
