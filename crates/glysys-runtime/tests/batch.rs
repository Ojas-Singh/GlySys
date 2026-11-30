//! `ReplicaBatchSession` against single `SimulationSession`s: replica r of a
//! batch has, step for step, the host state of a single GPU session with
//! replica r's seed (same pair-kernel splits; bit for bit unless the driver
//! compiled one run's kernels to other code, see `same_or_last_bit`), and a
//! batch restored from the replicas' checkpoints continues as single
//! sessions restored from them do.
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
            same_or_last_bit(single.state(), batch.state(replica), 0, "start");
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
                same_or_last_bit(
                    single.state(),
                    batch.state(replica),
                    batch.current_step(),
                    &format!("replica {replica}"),
                );
            }
            // in NPT, right after a box scaling (step 150): the energy of
            // such a state takes the rigid waters at their scaled positions
            if batch.current_step() == 150 {
                checkpoints = (0..seeds.len()).map(|r| batch.checkpoint(r)).collect();
            }
        }
        if leapfrog {
            let boxes: Vec<[f64; 3]> = (0..3).map(|r| batch.state(r).box_angstrom).collect();
            assert!(boxes[0] != boxes[1] && boxes[1] != boxes[2], "{boxes:?}");
        }
        // Restored at step 150: the batch and single sessions restored from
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
            same_or_last_bit(
                single.state(),
                restored.state(replica),
                50,
                &format!("restored replica {replica}"),
            );
        }
    });
}

/// Two host states of one replica `steps` steps after a common start: every
/// field bit for bit (as their JSON, which keeps every f64 exactly), or, when
/// the driver compiled a kernel of one of the two runs to other code (on the
/// GB10 after about 17 device contexts in a process; see
/// glysys-gpu/tests/batched.rs), as close as a last-bit difference of the
/// forces grows to.
fn same_or_last_bit(
    a: &glysys_dynamics::SimulationState,
    b: &glysys_dynamics::SimulationState,
    steps: usize,
    what: &str,
) {
    if serde_json::to_value(a).unwrap() == serde_json::to_value(b).unwrap() {
        return;
    }
    assert_eq!(a.step, b.step, "{what}");
    let largest = |x: &[glysys::Vec3], y: &[glysys::Vec3]| {
        x.iter()
            .zip(y)
            .map(|(p, q)| {
                (p.x - q.x)
                    .abs()
                    .max((p.y - q.y).abs())
                    .max((p.z - q.z).abs())
            })
            .fold(0.0f64, f64::max)
    };
    let dx = largest(&a.coordinates, &b.coordinates);
    let dv = largest(&a.velocities, &b.velocities);
    let de = (a.potential_energy - b.potential_energy).abs() / a.potential_energy.abs().max(1.0);
    let (dx_limit, dv_limit) = if steps <= 1 {
        (1e-5, 1e-2)
    } else if steps <= 100 {
        (1e-2, 0.5)
    } else {
        (0.2, 5.0)
    };
    assert!(
        dx <= dx_limit && dv <= dv_limit && de <= 1e-3,
        "{what} at step {}: coordinates {dx:e} A, velocities {dv:e} A/ps, energy {de:e} apart",
        a.step
    );
    eprintln!(
        "{what} at step {}: not bitwise, within the last-bit limits ({dx:.1e} A, {dv:.1e} A/ps)",
        a.step
    );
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
fn leapfrog_pme_batch_follows_single_sessions() {
    batch_follows_single_sessions(true);
}

#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn lf_middle_batch_follows_single_sessions() {
    batch_follows_single_sessions(false);
}

/// A GPU checkpoint taken on a step that scaled the box restores: the CPU
/// energy check of `ExplicitSimulation::restore` recomputes the energy of the
/// scaled positions, whose rigid waters are off their SETTLE geometry until
/// the next step. The device reported the waters' terms at that geometry and
/// failed the check by -E x dlnL (0.5-1.8 kcal/mol on this box from step 110 on).
#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn a_gpu_checkpoint_taken_right_after_a_box_scaling_restores() {
    let system = system();
    pollster::block_on(async {
        let mut session = SimulationSession::new(system.clone(), protocol(true, 31), options())
            .await
            .unwrap();
        assert_eq!(session.diagnostics().actual_backend, "GPU");
        let mut boxes = Vec::new();
        while session.state().step < 170 {
            let before = session.state().box_angstrom;
            session
                .advance(AdvanceRequest::default_steps(1))
                .await
                .unwrap();
            if session.state().step > 100 && session.state().box_angstrom != before {
                boxes.push(session.state().step);
                let checkpoint = session.checkpoint().unwrap();
                glysys_dynamics::explicit::ExplicitSimulation::restore(&system, checkpoint.state)
                    .unwrap_or_else(|error| panic!("step {}: {error}", session.state().step));
            }
        }
        // the box changed on every pressure-coupling step of the NPT stage
        assert!(boxes.len() >= 15, "{boxes:?}");
    });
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
