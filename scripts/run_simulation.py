"""
Run a simulation. Every option defaults to the value in config.py.

Examples:
    python scripts/run_simulation.py --list
    python scripts/run_simulation.py -s figure-8 -i symplectic-euler
    python scripts/run_simulation.py -s disk-galaxy-200 -f numba --softening 0.05 --no-jacobian
"""
import argparse
import math

import numpy as np

from nbody_sim import config, graphing, scenarios, simulation, utils
from nbody_sim.integrators.registry import list_available


def number(kind, low, strict=False):
    """argparse type: a finite number of at least low (above low if strict)."""
    def parse(text):
        value = kind(text)
        if not math.isfinite(value) or value < low or (strict and value == low):
            raise argparse.ArgumentTypeError(f"{text} must be {'above' if strict else 'at least'} {low}")
        return value
    parse.__name__ = kind.__name__  # argparse names it in "invalid int value"
    return parse


def parse_args():
    available = list_available()
    parser = argparse.ArgumentParser(description="Run an N-body simulation.")
    parser.add_argument("-s", "--scenario", default=config.DEFAULT_SCENARIO)
    parser.add_argument("-i", "--integrator", default=config.CHOSEN_INTEGRATOR,
                        choices=available["integrators"])
    parser.add_argument("-f", "--force", choices=available["force_calculators"],
                        help="default: the scenario's recommendation, else config.py")
    parser.add_argument("--dt", type=number(float, 0, strict=True), help="override the scenario time step")
    parser.add_argument("--steps", type=number(int, 2), help="override the number of time steps")
    parser.add_argument("--softening", type=number(float, 0), help="override the plummer softening")
    parser.add_argument("--save-every", type=number(int, 1), help="store only every n-th step (saves memory)")
    parser.add_argument("--perturb", action="store_true", default=config.ADD_PERTURBATION,
                        help="add a small random perturbation to the initial data")
    parser.add_argument("--no-jacobian", action="store_true", default=config.SKIP_JACOBIAN_COMPUTATION)
    parser.add_argument("--no-plots", action="store_true", default=not config.GENERATE_PLOTS)
    parser.add_argument("--no-animate", action="store_true", default=not config.ANIMATE)
    parser.add_argument("--no-show", action="store_true", help="save plots without opening windows")
    parser.add_argument("--list", action="store_true", help="list scenarios, integrators and force calculators")
    args = parser.parse_args()
    args.scenario = scenarios.resolve_name(args.scenario)
    if args.scenario not in scenarios.list_scenarios():
        parser.error(f"unknown scenario {args.scenario}; choose from {', '.join(scenarios.list_scenarios())}")
    return args


DESCRIPTIONS = {
    "velocity-verlet": "2nd order, symplectic",
    "symplectic-euler": "1st order, symplectic",
    "explicit-euler": "1st order, not symplectic, energy drifts (for comparison)",
    "wisdom-holman": "2nd order, symplectic, exact Kepler orbits around a dominant star (planetary systems)",
    "vectorized": "direct sum with NumPy, O(N^2)",
    "loop-based": "direct sum with Python loops, slow, for reference",
    "numba": "direct sum compiled with Numba",
    "p3m": "particle-particle particle-mesh with FFT, slower than barnes-hut here, no softening",
    "barnes-hut": "octree, O(N log N), approximate (theta in config.py), for many bodies",
}


def print_list():
    rows = scenarios.scenario_summaries()
    width = max(len(r["name"]) for r in rows) + 2
    group = None
    print("SCENARIOS  (-s NAME)")
    print(f"  {'name':{width}s}{'bodies':>6s}  {'time':>8s}  notes")
    for r in rows:
        if r["group"] != group:
            group = r["group"]
            print(f"\n  {group}")
        print(f"    {r['name']:{width - 2}s}{r['bodies']:>6d}  {r['t_end']:>8.4g}  {r['notes']}")
    for title, flag, names in [("INTEGRATORS", "-i", list_available()["integrators"]),
                               ("FORCE CALCULATORS", "-f", list_available()["force_calculators"])]:
        print(f"\n{title}  ({flag} NAME)")
        for name in names:
            default = " [default]" if name in (config.CHOSEN_INTEGRATOR, config.FORCE_CALCULATOR) else ""
            print(f"    {name:18s}{DESCRIPTIONS.get(name, '')}{default}")
    print(f"\nDefault scenario: {config.DEFAULT_SCENARIO}. Example: python scripts/run_simulation.py -s figure-8")


def main():
    args = parse_args()

    if args.list:
        print_list()
        return

    n_vars, n_mass, integrator_args = scenarios.setup_initial_conditions(args.scenario)
    args.force = args.force or scenarios.recommended_force_calculator(args.scenario) or config.FORCE_CALCULATOR
    if args.steps is not None:
        resized = np.zeros(n_vars.shape[:3] + (args.steps,))
        resized[..., 0] = n_vars[..., 0]
        n_vars = resized
    if args.dt is not None:
        integrator_args["dt"] = args.dt
    if args.softening is not None:
        integrator_args["softening"] = args.softening
    if args.save_every is not None:
        integrator_args["save_every"] = args.save_every

    if args.perturb:
        n_vars = utils.add_perturbation(
            n_vars,
            pos_perturbation=config.PERTURBATIONS["position"],
            mom_perturbation=config.PERTURBATIONS["momentum"]
        )

    print(f"scenario={args.scenario} integrator={args.integrator} force={args.force} "
          f"steps={n_vars.shape[3]} {integrator_args}")

    result = simulation.propagate_state(
        n_vars=n_vars,
        n_mass=n_mass,
        G=config.G,
        save_results=True,
        skip_jacobian=args.no_jacobian,
        is_perturbed=args.perturb,
        integrator_name=args.integrator,
        force_calculator=args.force,
        scenario=args.scenario,
        **integrator_args
    )

    run_name = f"{'perturbed_' if args.perturb else ''}{args.scenario}_{args.integrator}_{args.force}".replace('-', '_')

    if not args.no_plots:
        graphing.create_visualizations(
            n_vars=result['n_vars'],
            n_mass=n_mass,
            hamiltonian=result['hamiltonian'],
            kinetic_energy=result['kinetic'],
            potential_energy=result['potential'],
            jacobian_determinants=result['jacobian_determinants'],
            dt=integrator_args.get("dt", 0.01) * integrator_args.get("save_every", 1),
            time_steps=result['n_vars'].shape[3],
            run_name=run_name,
            tolerance=integrator_args.get("tolerance", 0.0),
            chosen_integrator=args.integrator,
            force_calculator=args.force,
            show_plots=not args.no_show,
            animate=not args.no_animate,
            body_names=scenarios.body_names(args.scenario),
            subtitle=f"{args.integrator} · {args.force} · dt = {integrator_args['dt']:g}",
        )


if __name__ == "__main__":
    main()
