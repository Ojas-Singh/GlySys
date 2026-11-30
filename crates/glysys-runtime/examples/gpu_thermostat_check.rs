//! Langevin NVT (BAOAB or LF-middle) of a prepared solvated bundle through
//! the runtime session, on the GPU or the CPU: rigid water, 2 fs (or
//! `TIMESTEP_FS`), 300 K,
//! 1/ps, reaction field at 9 A without the dispersion correction (the GPU
//! Langevin path has none), 200 minimisation iterations. A frame every 10
//! steps; prints the mean temperature of the stored velocities and the
//! reported one over the production frames.
//!
//! usage: gpu_thermostat_check SNAPSHOT_DIR {baoab,lf-middle} {gpu,cpu} EQUILIBRATION_PS PRODUCTION_PS SEED
use glysys::ParameterizedSystem;
use glysys_dynamics::explicit::{kinetic_energy, kinetic_temperature};
use glysys_dynamics::{
    ConstraintModel, Ensemble, LangevinDiscretization, SimulationProtocol, SimulationStage,
    SolventModel, Thermostat,
};
use glysys_runtime::{AdvanceRequest, BackendPreference, ExecutionOptions, ExecutionSession};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let system = ParameterizedSystem::from_snapshot_json(
        &std::fs::read_to_string(format!("{}/system.snapshot.json", a[1])).unwrap(),
    )
    .unwrap();
    let discretization = match a[2].as_str() {
        "lf-middle" => LangevinDiscretization::LfMiddle,
        _ => LangevinDiscretization::Baoab,
    };
    let backend = if a[3] == "gpu" {
        BackendPreference::Gpu
    } else {
        BackendPreference::Cpu
    };
    let (equil_ps, prod_ps, seed): (f64, f64, u64) = (
        a[4].parse().unwrap(),
        a[5].parse().unwrap(),
        a[6].parse().unwrap(),
    );
    // TIMESTEP_FS sets another step (4 needs a box prepared with --hmr)
    let timestep_fs: f64 = std::env::var("TIMESTEP_FS").map_or(2.0, |v| v.parse().unwrap());
    let steps = |ps: f64| (ps * 1000. / timestep_fs).round() as usize;
    let (equilibration, production) = (steps(equil_ps), steps(prod_ps));
    let save_every = 10;
    let protocol = SimulationProtocol {
        temperature_k: 300.,
        timestep_fs,
        friction_per_ps: 1.,
        langevin_discretization: discretization,
        thermostat: Thermostat::Langevin,
        solvent: SolventModel::Explicit,
        constraints: ConstraintModel::Settle,
        cutoff_angstrom: Some(9.),
        rf_dielectric: Some(78.5),
        // the GPU Langevin path has no dispersion correction
        dispersion_correction: false,
        minimization_iterations: 200,
        save_every,
        seed,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Nvt,
        equilibration_steps: equilibration,
        production_steps: production,
        stages: Some(vec![
            SimulationStage {
                id: "equilibration".into(),
                ensemble: Ensemble::Nvt,
                steps: equilibration,
                barostat_adaptation: false,
            },
            SimulationStage {
                id: "production".into(),
                ensemble: Ensemble::Nvt,
                steps: production,
                barostat_adaptation: false,
            },
        ]),
        ..SimulationProtocol::default()
    };
    let masses: Vec<f64> = system.atoms().iter().map(|atom| atom.mass()).collect();
    pollster::block_on(async {
        let mut session = ExecutionSession::new(
            system,
            protocol,
            ExecutionOptions {
                backend,
                ..ExecutionOptions::default()
            },
        )
        .await
        .unwrap();
        println!("backend {:?}", session.diagnostics().actual_backend);
        let (mut stored, mut reported, mut n) = (0., 0., 0.);
        while session.current_step() < equilibration + production {
            let result = match session
                .advance(AdvanceRequest {
                    steps: save_every,
                    ..AdvanceRequest::default()
                })
                .await
            {
                Ok(result) => result,
                Err(error) => panic!("at step {}: {error:?}", session.current_step()),
            };
            if session.current_step() > equilibration {
                for frame in &result.chunk.frames {
                    let state = session.state();
                    assert_eq!(frame.step, state.step);
                    stored += kinetic_temperature(
                        kinetic_energy(&masses, &state.velocities),
                        state.degrees_of_freedom,
                    );
                    reported += frame.temperature_k;
                    n += 1.;
                }
            }
        }
        println!(
            "{} {} seed {seed}: stored-velocity T {:.2} K, reported T {:.2} K over {n} frames ({prod_ps} ps after {equil_ps} ps)",
            a[2],
            a[3],
            stored / n,
            reported / n
        );
    });
}
