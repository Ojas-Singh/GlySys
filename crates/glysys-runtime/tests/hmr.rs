//! Hydrogen mass repartitioning asked for by a protocol: the session applies
//! it to its system before it builds a driver, a checkpoint restores it from
//! the unrepartitioned snapshot, and the CPU and GPU integrators run 4 fs.
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, LangevinDiscretization, PressureCoupling,
    SimulationProtocol, SolventModel, Thermostat, ThermostatGroup,
};
use glysys_runtime::{AdvanceRequest, BackendPreference, ExecutionOptions, SimulationSession};

fn solvated_dipeptide() -> ParameterizedSystem {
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

fn lf_middle(steps: usize) -> SimulationProtocol {
    SimulationProtocol {
        solvent: SolventModel::Explicit,
        constraints: ConstraintModel::Settle,
        thermostat: Thermostat::Langevin,
        langevin_discretization: LangevinDiscretization::LfMiddle,
        timestep_fs: 4.0,
        equilibration_steps: 0,
        production_steps: steps,
        minimization_iterations: 100,
        save_every: 10,
        seed: 5,
        cutoff_angstrom: Some(8.0),
        rf_dielectric: Some(78.5),
        mass_repartition_factor: Some(3.0),
        ..Default::default()
    }
}

/// The GOTW recipe (PME, Nose-Hoover per group, Parrinello-Rahman) at 4 fs.
fn leapfrog(steps: usize) -> SimulationProtocol {
    let group = |name: &str| ThermostatGroup {
        name: name.into(),
        tau_ps: 1.0,
        reference_temperature_k: 300.0,
    };
    SimulationProtocol {
        thermostat: Thermostat::NoseHoover,
        langevin_discretization: LangevinDiscretization::Baoab,
        electrostatics: ElectrostaticsModel::Pme,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Npt,
        equilibration_steps: steps / 2,
        production_steps: steps - steps / 2,
        pressure_coupling: PressureCoupling::ParrinelloRahman,
        pressure_tau_ps: Some(5.0),
        pressure_compressibility_bar_inverse: vec![4.5e-5],
        thermostat_groups: vec![group("WAT"), group("System_&_!WAT")],
        com_mode: Some("linear".into()),
        com_groups: vec!["WAT".into(), "System_&_!WAT".into()],
        dispersion_correction: true,
        cutoff_angstrom: Some(9.0),
        // one mesh both engines take as it is (any 2-3-5-7 size since the
        // mixed-radix GPU transform)
        pme_grid: Some([32, 32, 32]),
        rf_dielectric: None,
        ..lf_middle(steps)
    }
}

fn options(backend: BackendPreference) -> ExecutionOptions {
    ExecutionOptions {
        backend,
        max_submission_steps: 50,
        ..Default::default()
    }
}

fn hydrogen_masses(system: &ParameterizedSystem) -> Vec<f64> {
    system
        .atoms()
        .iter()
        .filter(|atom| {
            atom.element() == 1 && system.residues()[atom.residue_index()].name() != "WAT"
        })
        .map(|atom| atom.mass())
        .collect()
}

#[test]
fn the_session_repartitions_and_a_checkpoint_restores_from_the_plain_snapshot() {
    pollster::block_on(async {
        let system = solvated_dipeptide();
        let mut session = SimulationSession::new(
            system.clone(),
            lf_middle(40),
            options(BackendPreference::Cpu),
        )
        .await
        .unwrap();
        assert!(
            hydrogen_masses(session.system())
                .iter()
                .all(|&mass| (mass - 3.024).abs() < 1e-12)
        );
        let total = |s: &ParameterizedSystem| s.atoms().iter().map(|a| a.mass()).sum::<f64>();
        assert!((total(session.system()) - total(&system)).abs() < 1e-9);
        session
            .advance(AdvanceRequest {
                steps: 20,
                ..Default::default()
            })
            .await
            .unwrap();
        let checkpoint = session.checkpoint().unwrap();
        let mut restored = SimulationSession::from_checkpoint(
            system.clone(),
            checkpoint,
            options(BackendPreference::Cpu),
        )
        .await
        .unwrap();
        for running in [&mut session, &mut restored] {
            running
                .advance(AdvanceRequest {
                    steps: 5,
                    ..Default::default()
                })
                .await
                .unwrap();
        }
        // A restored session sorts the clusters of its single-precision pair
        // engine anew, so its force sums differ in the last bits (3.5e-5
        // kcal/mol/A at the first step after the restore, 4.5e-7 A apart
        // after 5 steps on this box). A pair that crosses the cutoff turns
        // that into a jump of the force on the order of the cutoff force: on
        // this box at the 9th step after the restore, 1.1e-4 A apart after 10
        // and 20 steps. The masses are the same.
        assert_eq!(
            restored
                .system()
                .atoms()
                .iter()
                .map(|a| a.mass())
                .collect::<Vec<_>>(),
            session
                .system()
                .atoms()
                .iter()
                .map(|a| a.mass())
                .collect::<Vec<_>>()
        );
        let apart = restored
            .state()
            .coordinates
            .iter()
            .zip(&session.state().coordinates)
            .map(|(a, b)| ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt())
            .fold(0.0, f64::max);
        assert!(apart < 1e-4, "{apart:e} A apart after resuming");

        // the same protocol at 4 fs without the repartitioning is refused
        let mut light = lf_middle(40);
        light.mass_repartition_factor = None;
        assert!(
            SimulationSession::new(system, light, options(BackendPreference::Cpu))
                .await
                .is_err()
        );
    });
}

/// Mean temperature of the second half of `steps` 4 fs steps on one backend,
/// with the largest constrained bond residual seen in the frames.
async fn temperature_on(
    protocol: SimulationProtocol,
    backend: BackendPreference,
    steps: usize,
) -> (f64, f64, String) {
    let system = solvated_dipeptide();
    let mut session = SimulationSession::new(system, protocol, options(backend))
        .await
        .unwrap();
    let backend = session.diagnostics().actual_backend.clone();
    let mut temperatures = Vec::new();
    let mut residual = 0.0f64;
    while session.state().step < steps {
        let result = session
            .advance(AdvanceRequest {
                steps: 50.min(steps - session.state().step),
                ..Default::default()
            })
            .await
            .unwrap();
        for frame in &result.chunk.frames {
            if frame.step > steps / 2 {
                temperatures.push(frame.temperature_k);
            }
        }
        let system = session.system();
        let box_xyz = session.state().box_angstrom;
        for bond in system.bonds() {
            let [a, b] = bond.atoms();
            if system.atoms()[a].element() != 1 && system.atoms()[b].element() != 1 {
                continue;
            }
            let (pa, pb) = (
                session.state().coordinates[a],
                session.state().coordinates[b],
            );
            let mut d = [pa.x - pb.x, pa.y - pb.y, pa.z - pb.z];
            for axis in 0..3 {
                d[axis] -= box_xyz[axis] * (d[axis] / box_xyz[axis]).round();
            }
            let length = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            residual = residual.max((length - bond.length()).abs() / bond.length());
        }
    }
    (
        temperatures.iter().sum::<f64>() / temperatures.len() as f64,
        residual,
        backend,
    )
}

#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn gpu_lf_middle_runs_at_4_fs_with_repartitioned_hydrogens() {
    pollster::block_on(async {
        // 5/ps friction heats the minimised start within the first 1.5 ps
        let protocol = SimulationProtocol {
            friction_per_ps: 5.0,
            ..lf_middle(750)
        };
        let (gpu, residual, backend) =
            temperature_on(protocol.clone(), BackendPreference::Gpu, 750).await;
        assert_eq!(backend, "GPU");
        assert!((gpu - 300.).abs() < 25., "GPU {gpu} K");
        assert!(residual < 5e-4, "X-H residual {residual:e}");
        let (cpu, _, backend) = temperature_on(protocol, BackendPreference::Cpu, 750).await;
        assert_eq!(backend, "CPU");
        assert!((cpu - 300.).abs() < 25., "CPU {cpu} K");
    });
}

#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn gpu_leapfrog_recipe_runs_at_4_fs_with_repartitioned_hydrogens() {
    pollster::block_on(async {
        let (gpu, residual, backend) =
            temperature_on(leapfrog(500), BackendPreference::Gpu, 500).await;
        assert_eq!(backend, "GPU");
        assert!((gpu - 300.).abs() < 25., "GPU {gpu} K");
        // Parrinello-Rahman scales constrained bonds with the box until the
        // next step restores them
        assert!(residual < 5e-3, "X-H residual {residual:e}");
        let (cpu, _, backend) = temperature_on(leapfrog(500), BackendPreference::Cpu, 500).await;
        assert_eq!(backend, "CPU");
        assert!((cpu - 300.).abs() < 25., "CPU {cpu} K");
    });
}
