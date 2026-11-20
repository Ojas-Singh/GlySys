//! `ReplicaBatchSession` against single `SimulationSession`s: replica r of a
//! batch has, step for step and bit for bit, the host state of a single GPU
//! session with replica r's seed (same pair-kernel splits), and a batch
//! restored from the replicas' checkpoints continues as single sessions
//! restored from them do.
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, LangevinDiscretization, PressureCoupling,
    SimulationProtocol, SimulationStage, SolventModel, Thermostat, ThermostatGroup,
};
use glysys_runtime::{
    AdvanceRequest, BackendPreference, ExecutionOptions, ReplicaBatchSession, SimulationSession,
};

fn system() -> ParameterizedSystem {
    SystemBuilder::new(BuildOptions {
        add_water: true,
        add_ions: false,
        padding_angstrom: 9.0,
        ..Default::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("../../../tests/fixtures/dipeptide.pdb"))
    .unwrap()
}

/// The GOTW recipe's integrator (PME, Nose-Hoover in two groups,
/// Parrinello-Rahman, two COM groups) with short coupling intervals, or
/// LF-middle Langevin with reaction field.
fn protocol(leapfrog: bool, seed: u64) -> SimulationProtocol {
    let group = |name: &str| ThermostatGroup {
        name: name.into(),
        tau_ps: 0.5,
        reference_temperature_k: 300.0,
    };
    let base = SimulationProtocol {
        temperature_k: 300.0,
        timestep_fs: 2.0,
        solvent: SolventModel::Explicit,
        constraints: ConstraintModel::Settle,
        cutoff_angstrom: Some(6.0),
        minimization_iterations: 100,
        save_every: 50,
        seed,
        ..SimulationProtocol::default()
    };
    if !leapfrog {
        return SimulationProtocol {
            thermostat: Thermostat::Langevin,
            langevin_discretization: LangevinDiscretization::LfMiddle,
            electrostatics: ElectrostaticsModel::ReactionField,
            rf_dielectric: Some(78.5),
            friction_per_ps: 1.0,
            production_steps: 300,
            equilibration_steps: 0,
            ..base
        };
    }
    SimulationProtocol {
        thermostat: Thermostat::NoseHoover,
        electrostatics: ElectrostaticsModel::Pme,
        pressure_coupling: PressureCoupling::ParrinelloRahman,
        dispersion_correction: true,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Npt,
        stages: Some(vec![
            SimulationStage {
                id: "nvt".into(),
                ensemble: Ensemble::Nvt,
                steps: 100,
                barostat_adaptation: false,
            },
            SimulationStage {
                id: "npt".into(),
                ensemble: Ensemble::Npt,
                steps: 200,
                barostat_adaptation: false,
            },
        ]),
        thermostat_groups: vec![group("WAT"), group("System_&_!WAT")],
        pressure_tau_ps: Some(2.0),
        pressure_compressibility_bar_inverse: vec![4.5e-5],
        com_mode: Some("linear".into()),
        com_groups: vec!["WAT".into(), "System_&_!WAT".into()],
        temperature_coupling_interval: Some(5),
        pressure_coupling_interval: Some(4),
        com_removal_interval: Some(10),
        pme_grid: Some([32, 32, 32]),
        ..base
    }
}

fn options() -> ExecutionOptions {
    ExecutionOptions {
        backend: BackendPreference::Gpu,
        max_submission_steps: 50,
        explicit_gpu_pair_splits: 3,
        ..Default::default()
    }
}

fn batch_follows_single_sessions(leapfrog: bool) {
    let system = system();
    let seeds = [31u64, 32, 40];
    pollster::block_on(async {
        let mut batch = ReplicaBatchSession::new(
            system.clone(),
            seeds.map(|seed| protocol(leapfrog, seed)).to_vec(),
            options(),
            None,
        )
        .await
        .unwrap();
        assert!(
            batch
                .diagnostics(0)
                .selected_kernel_variants
                .contains(&"replica-batch:3".to_string())
        );
        let mut singles = Vec::new();
        for seed in seeds {
            let session =
                SimulationSession::new(system.clone(), protocol(leapfrog, seed), options())
                    .await
                    .unwrap();
            assert_eq!(session.diagnostics().actual_backend, "GPU");
            singles.push(session);
        }
        for (replica, single) in singles.iter().enumerate() {
            assert!(
                same(single.state(), batch.state(replica)),
                "start of replica {replica}"
            );
        }
        let mut checkpoints = Vec::new();
        // across the stage boundary at step 100 (NVT to NPT)
        while batch.current_step() < 200 {
            let results = batch
                .advance(AdvanceRequest::default_steps(50))
                .await
                .unwrap();
            for (replica, (result, single)) in results.into_iter().zip(&mut singles).enumerate() {
                let result = result.unwrap();
                let expected = single
                    .advance(AdvanceRequest::default_steps(50))
                    .await
                    .unwrap();
                assert_eq!(result.chunk.last_step, expected.chunk.last_step);
                assert_eq!(result.chunk.frames.len(), expected.chunk.frames.len());
                assert!(
                    same(single.state(), batch.state(replica)),
                    "replica {replica} at step {}",
                    batch.current_step()
                );
            }
            // (at the stage boundary: a single GPU session's checkpoint of
            // this small box taken during NPT, at step 150, does not pass the
            // CPU energy check of `ExplicitSimulation::restore` either)
            if batch.current_step() == 100 {
                checkpoints = (0..seeds.len()).map(|r| batch.checkpoint(r)).collect();
            }
        }
        if leapfrog {
            let boxes: Vec<[f64; 3]> = (0..3).map(|r| batch.state(r).box_angstrom).collect();
            assert!(boxes[0] != boxes[1] && boxes[1] != boxes[2], "{boxes:?}");
        }
        // Restored at step 100: the batch and single sessions restored from
        // the same checkpoints stay together, and the checkpoints are those
        // of single sessions (each resumes alone).
        let mut restored = ReplicaBatchSession::from_checkpoints(
            system.clone(),
            checkpoints.clone(),
            options(),
            None,
        )
        .await
        .unwrap();
        for (replica, checkpoint) in checkpoints.into_iter().enumerate() {
            let mut single =
                SimulationSession::from_checkpoint(system.clone(), checkpoint, options())
                    .await
                    .unwrap();
            single
                .advance(AdvanceRequest::default_steps(50))
                .await
                .unwrap();
            if replica == 0 {
                let results = restored
                    .advance(AdvanceRequest::default_steps(50))
                    .await
                    .unwrap();
                assert!(results.iter().all(Result::is_ok));
            }
            assert!(
                same(single.state(), restored.state(replica)),
                "restored replica {replica}"
            );
        }
    });
}

/// Every field of two host states, bit for bit (as their JSON, which keeps
/// every f64 exactly).
fn same(a: &glysys_dynamics::SimulationState, b: &glysys_dynamics::SimulationState) -> bool {
    serde_json::to_value(a).unwrap() == serde_json::to_value(b).unwrap()
}

trait Steps {
    fn default_steps(steps: usize) -> Self;
}

impl Steps for AdvanceRequest {
    fn default_steps(steps: usize) -> Self {
        AdvanceRequest {
            steps,
            ..Default::default()
        }
    }
}

#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn leapfrog_pme_batch_follows_single_sessions_bitwise() {
    batch_follows_single_sessions(true);
}

#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn lf_middle_batch_follows_single_sessions_bitwise() {
    batch_follows_single_sessions(false);
}

#[test]
fn protocols_that_do_not_batch_are_refused() {
    let system = system();
    pollster::block_on(async {
        let cpu = ReplicaBatchSession::new(
            system.clone(),
            vec![protocol(true, 1), protocol(true, 2)],
            ExecutionOptions {
                backend: BackendPreference::Cpu,
                ..Default::default()
            },
            None,
        )
        .await;
        assert!(cpu.is_err());
        let mut other = protocol(true, 2);
        other.temperature_k = 310.0;
        let mixed =
            ReplicaBatchSession::new(system, vec![protocol(true, 1), other], options(), None).await;
        assert!(mixed.is_err());
    });
}
