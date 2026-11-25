from nbody_sim import scenarios, simulation, graphing, utils
from nbody_sim.config import (
    ADD_PERTURBATION,
    G,
    DEFAULT_SCENARIO,
    CHOSEN_INTEGRATOR,
    PERTURBATIONS,
    FORCE_CALCULATOR,
    SKIP_JACOBIAN_COMPUTATION,
    GENERATE_PLOTS,
    ANIMATE,
)   

# --------------------------------------------------
# Main execution
# --------------------------------------------------
if __name__ == "__main__":

    # =========================
    # Global run configuration
    # =========================
    run_scenario = DEFAULT_SCENARIO

    # =========================
    # Initial conditions
    # =========================
    n_vars, n_mass, integrator_args = scenarios.setup_initial_conditions()
    if ADD_PERTURBATION:
        n_vars = utils.add_perturbation(
            n_vars,
            pos_perturbation=PERTURBATIONS["position"],
            mom_perturbation=PERTURBATIONS["momentum"]
        )

    n_vars, hamiltonian, kinetic, potential, jacobian_determinants = simulation.propagate_state(
        n_vars=n_vars,
        n_mass=n_mass,
        G=G,
        save_results=True,
        skip_jacobian=SKIP_JACOBIAN_COMPUTATION,
        is_perturbed=ADD_PERTURBATION,
        **integrator_args
    ).values()

    run_name = run_scenario + '_' + CHOSEN_INTEGRATOR + '_' + FORCE_CALCULATOR
    if ADD_PERTURBATION:
        run_name = 'perturbed_' + run_name
    run_name = run_name.replace('-', '_')

    if GENERATE_PLOTS:
        graphing.create_visualizations(
            n_vars=n_vars,
            n_mass=n_mass,
            hamiltonian=hamiltonian,
            kinetic_energy=kinetic,
            potential_energy=potential,
            jacobian_determinants=jacobian_determinants,
            dt=integrator_args.get("dt", 0.01),
            time_steps=n_vars.shape[3],
            run_name=run_name,
            tolerance=integrator_args.get("tolerance", 0.0),
            chosen_integrator=CHOSEN_INTEGRATOR,
            use_color_sequence=True,
            show_plots=True,
            animate=ANIMATE,
        )