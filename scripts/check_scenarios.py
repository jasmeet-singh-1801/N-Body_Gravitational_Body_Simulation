"""
Run every scenario with its own settings and check the conserved quantities.

Per scenario: run time, largest relative energy error, drift of total momentum and angular
momentum, and for periodic orbits the distance to the initial state after one period.
Momentum and angular momentum are not checked when bodies are fixed (an external force).

Usage:
    python scripts/check_scenarios.py              # all scenarios, about 7 minutes
    python scripts/check_scenarios.py figure-8 dragonfly
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from nbody_sim import config, scenarios
from nbody_sim.simulation import total_energy, velocity_verlet_integrator

OUT = Path("outputs/checks")


def check(name):
    n_vars, m, args = scenarios.consult_scenario(name)
    force = scenarios.recommended_force_calculator(name) or config.FORCE_CALCULATOR
    t0 = time.perf_counter()
    out = velocity_verlet_integrator(n_vars.copy(), m, n_vars.shape[-1], G=1.0, show_progress=False,
                                     force_calculator=force, **args)
    seconds = time.perf_counter() - t0

    h, _, _ = total_energy(out, m, out.shape[-1], 1.0, args.get("softening", 0.0))
    row = {"scenario": name, "bodies": len(m), "force": force, "seconds": seconds,
           "energy": np.abs(h - h[0]).max() / abs(h[0])}

    if "frozen_bodies" in args:
        row["momentum"] = row["angular_momentum"] = np.nan
    else:
        p = out[:, 1]
        P = p.sum(axis=0)
        row["momentum"] = np.linalg.norm(P - P[:, :1], axis=0).max() / np.abs(p[..., 0]).sum()
        L = np.cross(out[:, 0], p, axis=1).sum(axis=0)
        L0 = np.linalg.norm(L[:, 0])
        row["angular_momentum"] = np.linalg.norm(L - L[:, :1], axis=0).max() / L0 if L0 > 1e-12 else np.nan

    raw = {}
    for path in config.ASSETS_DIR.glob("*.json"):
        raw.update(json.loads(path.read_text())["scenarios"])
    if "period" in raw.get(name, {}):
        x = out.reshape(-1, out.shape[-1])
        row["closure"] = np.linalg.norm(x[:, -1] - x[:, 0]) / np.linalg.norm(x[:, 0])
    else:
        row["closure"] = np.nan
    return row


def fmt(v):
    return "-" if isinstance(v, float) and np.isnan(v) else f"{v:.1e}"


def main():
    names = sys.argv[1:] or [n for n in scenarios.list_scenarios() if n != "random"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'scenario':32s} {'N':>5s} {'force':>11s} {'time':>7s} {'energy':>8s} {'momentum':>9s} "
          f"{'ang.mom.':>8s} {'closure':>8s}")
    for name in names:
        r = check(name)
        rows.append(r)
        print(f"{r['scenario']:32s} {r['bodies']:5d} {r['force']:>11s} {r['seconds']:6.1f}s {fmt(r['energy']):>8s} "
              f"{fmt(r['momentum']):>9s} {fmt(r['angular_momentum']):>8s} {fmt(r['closure']):>8s}", flush=True)
    with open(OUT / "scenarios.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nrelative errors: energy |E-E0|/|E0|, momentum |P-P0| / sum|p_i|, angular momentum |L-L0|/|L0|,")
    print(f"closure |x(T)-x(0)|/|x(0)| after one period. Saved {OUT / 'scenarios.csv'}")


if __name__ == "__main__":
    main()
