"""
Time the direct-sum force calculators (and P3M) for small N: cost against N, and the spread of
repeated calls at N = 50. For large N see scaling_study.py.

Usage:
    python scripts/benchmark_force_calculators.py [--no-show]
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from nbody_sim.integrators.force_calculators import loop_based, numba_jit, p3m, vectorized

SCALING_N_VALUES = [3, 5, 10, 20, 50, 100, 200]
SCALING_REPEATS = 5
THROUGHPUT_N = 50
THROUGHPUT_REPEATS = 20
G = 1.0
TOLERANCE = 1e-10
RNG_SEED = 42

OUTPUT_DIR = Path("outputs/benchmarks")

CALCULATORS = {
    "vectorized": vectorized.calculate_forces,
    "loop-based": loop_based.calculate_forces,
    "p3m": p3m.calculate_forces,
    "numba": numba_jit.calculate_forces,
}

COLORS = {"vectorized": "#4F86C6", "loop-based": "#E8654A", "numba": "#57A55A", "p3m": "#9B6BB5"}


def _random_inputs(N, rng):
    return rng.standard_normal((N, 3)), rng.uniform(0.1, 10.0, N)


def _time_call(fn, positions, masses):
    t0 = time.perf_counter()
    fn(positions, masses, G, TOLERANCE)
    return time.perf_counter() - t0


def _warm_up(rng):
    # compile the numba kernels (and fill their cache) before timing
    for name in ("numba", "p3m"):
        CALCULATORS[name](*_random_inputs(20, rng), G, TOLERANCE)


def run_scaling_benchmark(rng):

    results = {name: {} for name in CALCULATORS}
    for N in SCALING_N_VALUES:
        positions, masses = _random_inputs(N, rng)
        for name, fn in CALCULATORS.items():
            times = [_time_call(fn, positions, masses) for _ in range(SCALING_REPEATS)]
            results[name][N] = float(np.mean(times))

    return results


def run_throughput_benchmark(rng):
    positions, masses = _random_inputs(THROUGHPUT_N, rng)
    results = {}
    for name, fn in CALCULATORS.items():
        times = [_time_call(fn, positions, masses) for _ in range(THROUGHPUT_REPEATS)]
        results[name] = (float(np.mean(times)), float(np.std(times, ddof=1)))

    return results


def save_csv(scaling, throughput, path):
    rows = []
    for name, n_dict in scaling.items():
        for N, mean_t in n_dict.items():
            rows.append({"benchmark": "scaling", "calculator": name, "N": N, "mean_s": mean_t, "std_s": ""})
    for name, (mean_t, std_t) in throughput.items():
        rows.append({"benchmark": "throughput", "calculator": name, "N": THROUGHPUT_N, "mean_s": mean_t, "std_s": std_t})

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["benchmark", "calculator", "N", "mean_s", "std_s"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}")


def plot_results(scaling, throughput, path, show):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Force Calculator Benchmark", fontsize=14, fontweight="bold")

    for name, n_dict in scaling.items():
        Ns = sorted(n_dict)
        times = [n_dict[N] * 1e6 for N in Ns]
        ax1.plot(Ns, times, marker="o", label=name, color=COLORS.get(name), linewidth=2, markersize=5)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Number of bodies (N)")
    ax1.set_ylabel("Mean time per call (µs)")
    ax1.set_title("Scaling: time vs. N  (log-log)")
    ax1.legend()
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(ticker.NullFormatter())

    names = sorted(throughput, key=lambda n: throughput[n][0])
    means = [throughput[n][0] * 1e6 for n in names]
    stds = [throughput[n][1] * 1e6 for n in names]
    y_pos = np.arange(len(names))

    bars = ax2.barh(y_pos, means, xerr=stds, color=[COLORS.get(n, "#999") for n in names],
                    capsize=5, height=0.5, error_kw={"elinewidth": 1.5})
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names)
    ax2.set_xlabel("Mean time per call (µs)")
    ax2.set_title(f"Throughput at N={THROUGHPUT_N}  (mean ± std, n={THROUGHPUT_REPEATS})")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.4)

    for bar, mean, std in zip(bars, means, stds):
        ax2.text(mean + std + max(means) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{mean:.1f} µs", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(RNG_SEED)
    _warm_up(rng)
    scaling = run_scaling_benchmark(rng)
    throughput = run_throughput_benchmark(rng)
    save_csv(scaling, throughput, OUTPUT_DIR / "benchmark_force_calculators.csv")
    plot_results(scaling, throughput, OUTPUT_DIR / "benchmark_force_calculators.png", show=not args.no_show)


if __name__ == "__main__":
    main()
