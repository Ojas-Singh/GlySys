//! The preparation minimisation of `glysys-md` (steepest-descent
//! pre-relaxation, then L-BFGS; reaction field 9 A, the explicit default
//! protocol) on prepared boxes, on the CPU. Prints one JSON line per box: the
//! energy of the box as written, the largest energy of a trial point in each
//! phase and the energy after the minimisation.
//!
//! usage: minimisation_trials ITERATIONS DIR...
use glysys::ParameterizedSystem;
use glysys_dynamics::explicit::ExplicitSimulation;
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, SimulationProtocol, SolventModel, Thermostat,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let iterations: usize = args[1].parse().expect("ITERATIONS");
    for directory in &args[2..] {
        let json = std::fs::read_to_string(format!("{directory}/system.snapshot.json"))
            .expect("system.snapshot.json");
        let system = ParameterizedSystem::from_snapshot_json(&json).expect("snapshot");
        let protocol = SimulationProtocol {
            solvent: SolventModel::Explicit,
            constraints: ConstraintModel::Settle,
            timestep_fs: 2.0,
            cutoff_angstrom: Some(9.0),
            rf_dielectric: Some(78.5),
            thermostat: Thermostat::Langevin,
            electrostatics: ElectrostaticsModel::ReactionField,
            equilibration_ensemble: Ensemble::Nvt,
            production_ensemble: Ensemble::Nvt,
            minimization_iterations: iterations,
            ..SimulationProtocol::default()
        };
        let started = std::time::Instant::now();
        let mut initial: Option<(f64, f64)> = None;
        let (mut max_pre_trial, mut max_lbfgs_trial) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let (mut pre_iterations, mut pre_trials, mut lbfgs_trials) = (0, 0, 0);
        let mut last = (f64::NAN, f64::NAN);
        let result = ExplicitSimulation::new_with_progress(
            &system,
            protocol,
            |stage, completed, _total, energy, gradient| match stage {
                "minimize-pre" if completed > 0 => {
                    initial.get_or_insert((energy, gradient));
                    pre_iterations = completed;
                    last = (energy, gradient);
                }
                "minimize-pre-trial" => {
                    pre_trials += 1;
                    max_pre_trial = max_pre_trial.max(energy);
                }
                "minimize-trial" => {
                    lbfgs_trials += 1;
                    max_lbfgs_trial = max_lbfgs_trial.max(energy);
                }
                "minimize-lbfgs" => last = (energy, gradient),
                _ => {}
            },
        );
        let finite = |v: f64| v.is_finite().then_some(v);
        println!(
            "{}",
            serde_json::json!({
                "dir": directory,
                "atoms": system.atom_count(),
                "initial_energy": initial.map(|v| v.0),
                "initial_max_gradient": initial.map(|v| v.1),
                "pre_relaxation_iterations": pre_iterations,
                "pre_relaxation_trials": pre_trials,
                "max_pre_relaxation_trial_energy": finite(max_pre_trial),
                "lbfgs_trials": lbfgs_trials,
                "max_lbfgs_trial_energy": finite(max_lbfgs_trial),
                "minimised_energy": last.0,
                "minimised_max_gradient": last.1,
                "seconds": started.elapsed().as_secs_f64(),
                "error": result.err().map(|e| e.to_string()),
            })
        );
    }
}
