"""
Run a simulation. Every option defaults to the value in config.py.

Examples:
    python scripts/run_simulation.py --list
    python scripts/run_simulation.py -s figure-8 -i symplectic-euler
    python scripts/run_simulation.py -s disk-galaxy-200 -f numba --softening 0.05 --no-jacobian
"""
import argparse

import numpy as np

from nbody_sim import config, graphing, scenarios, simulation, utils
from nbody_sim.integrators.registry import list_available


def parse_args():
    available = list_available()
    parser = argparse.ArgumentParser(description="Run an N-body simulation.")
    parser.add_argument("-s", "--scenario", default=config.DEFAULT_SCENARIO)
    parser.add_argument("-i", "--integrator", default=config.CHOSEN_INTEGRATOR,
                        choices=available["integrators"])
    parser.add_argument("-f", "--force", choices=available["force_calculators"],
                        help="default: the scenario's recommendation, else config.py")
    parser.add_argument("--dt", type=float, help="override the scenario time step")
    parser.add_argument("--steps", type=int, help="override the number of time steps")
    parser.add_argument("--softening", type=float, help="override the plummer softening")
    parser.add_argument("--save-every", type=int, help="store only every n-th step (saves memory)")
    parser.add_argument("--perturb", action="store_true", default=config.ADD_PERTURBATION,
                        help="add a small random perturbation to the initial data")
    parser.add_argument("--no-jacobian", action="store_true", default=config.SKIP_JACOBIAN_COMPUTATION)
    parser.add_argument("--no-plots", action="store_true", default=not config.GENERATE_PLOTS)
    parser.add_argument("--no-animate", action="store_true", default=not config.ANIMATE)
    parser.add_argument("--no-show", action="store_true", help="save plots without opening windows")
    parser.add_argument("--list", action="store_true", help="list scenarios, integrators and force calculators")
    return parser.parse_args()


DESCRIPTIONS = {
    "velocity-verlet": "2nd order, symplectic",
    "symplectic-euler": "1st order, symplectic",
    "explicit-euler": "1st order, not symplectic, energy drifts (for comparison)",
    "wisdom-holman": "2nd order, symplectic, exact Kepler orbits around a dominant star (planetary systems)",
    "vectorized": "direct sum with NumPy, O(N^2)",
    "loop-based": "direct sum with Python loops, slow, for reference",
    "numba": "direct sum compiled with Numba",
    "p3m": "particle-particle particle-mesh, slow with the current settings, no softening",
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

    args.scenario = scenarios.resolve_name(args.scenario)
    n_vars, n_mass, integrator_args = scenarios.setup_initial_conditions(args.scenario)
    args.force = args.force or scenarios.recommended_force_calculator(args.scenario) or config.FORCE_CALCULATOR
    if args.steps:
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

    n_vars, hamiltonian, kinetic, potential, jacobian_determinants = simulation.propagate_state(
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
    ).values()

    run_name = args.scenario + '_' + args.integrator + '_' + args.force
    if args.perturb:
        run_name = 'perturbed_' + run_name
    run_name = run_name.replace('-', '_')

    if not args.no_plots:
        graphing.create_visualizations(
            n_vars=n_vars,
            n_mass=n_mass,
            hamiltonian=hamiltonian,
            kinetic_energy=kinetic,
            potential_energy=potential,
            jacobian_determinants=jacobian_determinants,
            dt=integrator_args.get("dt", 0.01) * integrator_args.get("save_every", 1),
            time_steps=n_vars.shape[3],
            run_name=run_name,
            tolerance=integrator_args.get("tolerance", 0.0),
            chosen_integrator=args.integrator,
            show_plots=not args.no_show,
            animate=not args.no_animate,
            body_names=scenarios.body_names(args.scenario),
            subtitle=f"{args.integrator} · {args.force} · dt = {integrator_args['dt']:g}",
        )


if __name__ == "__main__":
    main()
