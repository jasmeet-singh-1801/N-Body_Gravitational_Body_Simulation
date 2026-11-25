import time
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from nbody_sim.integrators.force_calculators import p3m, vectorized, loop_based, numba_jit

# Config Values
SCALING_N_VALUES  = [3, 5, 10, 20, 50, 100, 200]
SCALING_REPEATS   = 5

THROUGHPUT_N      = 50
THROUGHPUT_REPEATS = 20

G         = 1.0
TOLERANCE = 1e-10
RNG_SEED  = 42

OUTPUT_DIR = Path("outputs/benchmarks")

CALCULATORS = {
    "vectorized": vectorized.calculate_forces,
    "loop-based": loop_based.calculate_forces,
    "p3m": p3m.calculate_forces,
}
if numba_jit.NUMBA_AVAILABLE:
    CALCULATORS["numba"] = numba_jit.calculate_forces
else:
    print("Numba not available, skipping.")

COLORS = {"vectorized": "#4F86C6", "loop-based": "#E8654A", "numba": "#57A55A", "p3m": "#9B6BB5"}

def _random_inputs(N, rng):
    return rng.standard_normal((N, 3)), rng.uniform(0.1, 10.0, N)

def _time_call(fn, positions, masses):
    t0 = time.perf_counter()
    fn(positions, masses, G, TOLERANCE)
    return time.perf_counter() - t0

def run_scaling_benchmark(rng):
    if "numba" in CALCULATORS:
        pos, m = _random_inputs(SCALING_N_VALUES[len(SCALING_N_VALUES) // 2], rng)
        numba_jit.calculate_forces(pos, m, G, TOLERANCE)  # JIT warm-up

    results = {name: {} for name in CALCULATORS}
    for N in SCALING_N_VALUES:
        positions, masses = _random_inputs(N, rng)
        for name, fn in CALCULATORS.items():
            times = [_time_call(fn, positions, masses) for _ in range(SCALING_REPEATS)]
            results[name][N] = float(np.mean(times))

    return results


def run_throughput_benchmark(rng):
    positions, masses = _random_inputs(THROUGHPUT_N, rng)
    if "numba" in CALCULATORS:
        numba_jit.calculate_forces(positions, masses, G, TOLERANCE)  # JIT warm-up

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
    print(f"\nCSV  → {path}")


def plot_results(scaling, throughput, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Force Calculator Benchmark", fontsize=14, fontweight="bold")

    for name, n_dict in scaling.items():
        Ns    = sorted(n_dict)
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

    names  = list(throughput)
    means  = [throughput[n][0] * 1e6 for n in names]
    stds   = [throughput[n][1] * 1e6 for n in names]
    y_pos  = np.arange(len(names))

    cases = zip(names, means, stds)
    sorted_cases = sorted(cases, key=lambda x: x[1])  # Sort by mean time
    names, means, stds = zip(*sorted_cases)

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

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(RNG_SEED)

    scaling    = run_scaling_benchmark(rng)
    throughput = run_throughput_benchmark(rng)

    save_csv(scaling, throughput, OUTPUT_DIR / "benchmark_force_calculators.csv")
    plot_results(scaling, throughput, OUTPUT_DIR / "benchmark_force_calculators.png")
