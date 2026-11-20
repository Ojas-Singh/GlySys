//! Batched replicas (docs/batched-replicas.md): one resident evaluator holds
//! several replicas of one system, every dispatch covering all of them.
//! Replica r of a batch is the same as that replica run alone with the same
//! pair-kernel splits (the arithmetic of each replica is unchanged), and no
//! replica may change another, whatever state it is in.
//!
//! Bit for bit as long as the driver compiles the same kernels to the same
//! code: on the GB10 the NVIDIA driver switched to other code for identical
//! shaders after about 17 device contexts in one process (two single runs of
//! one input, with the engine before batching too, then differ in the last
//! bit of a force), and a test process creates many contexts. So a
//! comparison here is bitwise or, failing that, within what one last-bit
//! difference grows to: 1e-5 A and 0.01 A/ps after one step, which a replica
//! reading another's data or the wrong slot would exceed by orders of
//! magnitude (`same_or_last_bit`).
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder, Vec3};
use glysys_dynamics::coupling::CouplingPlan;
use glysys_dynamics::explicit::{ExplicitSimulation, pme_parameters, rf_backend};
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, LangevinDiscretization, PressureCoupling,
    SimulationProtocol, SimulationStage, SolventModel, Thermostat, ThermostatGroup,
};
use glysys_energy::pbc::NonbondedElectrostatics;
use glysys_gpu::pbc::{PbcKernel, PbcPacking, ResidentPbc};
use glysys_gpu::pbc_leapfrog::{LeapfrogCoupling, LeapfrogVariables};
use glysys_gpu::{GpuContext, GpuContextOptions};
use std::sync::{Mutex, OnceLock};

const CUTOFF: f64 = 6.0;
const SKIN: f64 = 1.5;
/// Workgroups per block of the pair kernel, the same alone and batched (the
/// automatic choice counts the blocks of every replica).
const SPLITS: u32 = 3;

static GPU_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn gpu_test_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn system() -> &'static ParameterizedSystem {
    static SYSTEM: OnceLock<ParameterizedSystem> = OnceLock::new();
    SYSTEM.get_or_init(|| {
        SystemBuilder::new(BuildOptions {
            add_water: true,
            add_ions: false,
            padding_angstrom: 9.0,
            ..Default::default()
        })
        .unwrap()
        .prepare_pdb_str(include_str!("../../../tests/fixtures/dipeptide.pdb"))
        .unwrap()
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Integrator {
    /// Leap-frog with Nose-Hoover (and Parrinello-Rahman in NPT).
    Leapfrog(Ensemble),
    /// Langevin LF-middle NVT.
    LfMiddle,
    /// Langevin BAOAB NVT.
    Baoab,
    /// Velocity Verlet NVE.
    VelocityVerlet,
}

fn protocol(
    electrostatics: ElectrostaticsModel,
    integrator: Integrator,
    seed: u64,
) -> SimulationProtocol {
    let group = |name: &str| ThermostatGroup {
        name: name.into(),
        tau_ps: 0.5,
        reference_temperature_k: 300.0,
    };
    let ensemble = match integrator {
        Integrator::Leapfrog(ensemble) => ensemble,
        Integrator::LfMiddle | Integrator::Baoab => Ensemble::Nvt,
        Integrator::VelocityVerlet => Ensemble::Nve,
    };
    let base = SimulationProtocol {
        temperature_k: 300.0,
        timestep_fs: 2.0,
        solvent: SolventModel::Explicit,
        constraints: ConstraintModel::Settle,
        electrostatics,
        cutoff_angstrom: Some(CUTOFF),
        equilibration_steps: 0,
        production_steps: 10_000,
        equilibration_ensemble: ensemble,
        production_ensemble: ensemble,
        stages: Some(vec![SimulationStage {
            id: "production".into(),
            ensemble,
            steps: 10_000,
            barostat_adaptation: false,
        }]),
        pme_grid: Some([32, 32, 32]),
        minimization_iterations: 100,
        save_every: 1_000_000,
        seed,
        ..SimulationProtocol::default()
    };
    match integrator {
        Integrator::Leapfrog(_) => SimulationProtocol {
            thermostat: Thermostat::NoseHoover,
            pressure_coupling: if ensemble == Ensemble::Npt {
                PressureCoupling::ParrinelloRahman
            } else {
                PressureCoupling::None
            },
            dispersion_correction: true,
            thermostat_groups: vec![group("WAT"), group("System_&_!WAT")],
            pressure_tau_ps: Some(2.0),
            pressure_compressibility_bar_inverse: vec![4.5e-5],
            com_mode: Some("linear".into()),
            com_groups: vec!["WAT".into(), "System_&_!WAT".into()],
            // short intervals, so a short run meets every kind of step
            temperature_coupling_interval: Some(5),
            pressure_coupling_interval: Some(4),
            com_removal_interval: Some(10),
            ..base
        },
        Integrator::LfMiddle | Integrator::Baoab | Integrator::VelocityVerlet => {
            SimulationProtocol {
                thermostat: Thermostat::Langevin,
                langevin_discretization: if integrator == Integrator::LfMiddle {
                    LangevinDiscretization::LfMiddle
                } else {
                    LangevinDiscretization::Baoab
                },
                friction_per_ps: 1.0,
                rf_dielectric: Some(78.5),
                pressure_coupling: PressureCoupling::None,
                ..base
            }
        }
    }
}

fn coupling(
    plan: &CouplingPlan,
    masses: &[f64],
    ensemble: Ensemble,
    tail: f64,
) -> LeapfrogCoupling {
    let mut group_bits = plan.group_of_atom.clone();
    let mut com_mass = [0.0; 2];
    for (index, group) in plan.com_groups.iter().enumerate() {
        for &atom in group {
            group_bits[atom] |= (index as u32) << 1;
            com_mass[index] += masses[atom];
        }
    }
    LeapfrogCoupling {
        group_bits,
        molecule_anchor: Vec::new(),
        inverse_q: [0, 1].map(|g| plan.groups[g].inverse_mass()),
        reference_temperature_k: [0, 1].map(|g| plan.groups[g].reference_temperature_k),
        degrees_of_freedom: [0, 1].map(|g| plan.groups[g].degrees_of_freedom),
        com_mass,
        timestep_ps: 0.002,
        thermostat: ensemble != Ensemble::Nve,
        barostat: ensemble == Ensemble::Npt,
        temperature_interval: plan.temperature_interval,
        pressure_interval: plan.pressure_interval,
        com_interval: plan.com_interval,
        barostat_coefficient: 4.0 * std::f64::consts::PI.powi(2) * plan.compressibility_per_bar
            / (3.0 * plan.pressure_tau_ps * plan.pressure_tau_ps),
        reference_pressure_bar: plan.reference_pressure_bar,
        dispersion_pressure_coefficient: tail,
        box_change_allowance: 0.05,
    }
}

/// The starting state of one replica.
#[derive(Clone)]
struct Start {
    coordinates: Vec<Vec3>,
    velocities: Vec<Vec3>,
    rng: Vec<u32>,
    box_angstrom: [f64; 3],
}

struct Setup {
    electrostatics: ElectrostaticsModel,
    integrator: Integrator,
    backend: NonbondedElectrostatics,
    coupling: Option<LeapfrogCoupling>,
}

/// The CPU engine's minimised, constrained start for each seed.
fn starts(
    electrostatics: ElectrostaticsModel,
    integrator: Integrator,
    seeds: &[u64],
) -> (Setup, Vec<Start>) {
    let system = system();
    let mut setup = None;
    let starts = seeds
        .iter()
        .map(|&seed| {
            let protocol = protocol(electrostatics, integrator, seed);
            let cpu = ExplicitSimulation::new(system, protocol.clone()).unwrap();
            if setup.is_none() {
                let backend = match electrostatics {
                    ElectrostaticsModel::Pme => {
                        let p = pme_parameters(system, &protocol).unwrap();
                        NonbondedElectrostatics::Pme {
                            alpha_per_angstrom: p.alpha_per_angstrom,
                            grid: p.grid,
                            interpolation_order: p.interpolation_order,
                        }
                    }
                    ElectrostaticsModel::ReactionField => {
                        let rf = rf_backend(&protocol).unwrap();
                        NonbondedElectrostatics::ReactionField {
                            cutoff_angstrom: rf.cutoff_angstrom,
                            solvent_dielectric: rf.solvent_dielectric,
                        }
                    }
                };
                let coupling = match integrator {
                    Integrator::Leapfrog(ensemble) => Some(coupling(
                        cpu.coupling_plan().unwrap(),
                        cpu.masses(),
                        ensemble,
                        cpu.dispersion_pressure_coefficient(),
                    )),
                    _ => None,
                };
                setup = Some(Setup {
                    electrostatics,
                    integrator,
                    backend,
                    coupling,
                });
            }
            Start {
                coordinates: cpu.state.coordinates.clone(),
                velocities: cpu.state.velocities.clone(),
                rng: cpu
                    .state
                    .resident_rng
                    .as_ref()
                    .map(|rng| rng.words.clone())
                    .unwrap_or_else(|| vec![0x9E37_79B9; system.atom_count()]),
                box_angstrom: cpu.state.box_angstrom,
            }
        })
        .collect();
    (setup.unwrap(), starts)
}

/// A replica's state after an advance, as the host reads it back.
#[derive(Clone, Debug, PartialEq)]
struct Snapshot {
    coordinates: Vec<Vec3>,
    velocities: Vec<Vec3>,
    rng: Vec<u32>,
    variables: Option<LeapfrogVariables>,
    potential: f64,
    virial: Option<f64>,
    rebuilds: u64,
}

/// `temperatures`: reference temperatures of replicas that do not run at
/// the coupling's (leap-frog only).
async fn evaluator(
    context: &GpuContext,
    setup: &Setup,
    starts: &[Start],
    temperatures: &[(u32, [f64; 2])],
) -> (ResidentPbc, Vec<glysys_gpu::pbc::EnergyResult>) {
    let mut packing = PbcPacking::new(system(), CUTOFF, SKIN).unwrap();
    packing.pair_list_splits = SPLITS;
    if setup.integrator == Integrator::Leapfrog(Ensemble::Npt) {
        packing.tile_density_headroom = 1.4;
    }
    let mut gpu = if starts.len() == 1 {
        ResidentPbc::with_context_kernel(
            context,
            &packing,
            &setup.backend,
            1 << 20,
            PbcKernel::Tiles,
        )
        .await
        .unwrap()
    } else {
        ResidentPbc::with_context_replicas(context, &packing, &setup.backend, starts.len() as u32)
            .await
            .unwrap()
    };
    if let Some(coupling) = &setup.coupling {
        gpu.configure_leapfrog(coupling.clone()).await.unwrap();
    } else {
        gpu.set_timestep(0.002).unwrap();
    }
    for (replica, start) in starts.iter().enumerate() {
        let box_xyz = start.box_angstrom.map(|v| v as f32);
        gpu.upload_replica(replica as u32, &start.coordinates, box_xyz, true)
            .unwrap();
        gpu.set_replica_velocities_with_rng(replica as u32, &start.velocities, &start.rng)
            .unwrap();
    }
    let energies = gpu.energy_and_forces_replicas(true).await.unwrap();
    for &(replica, kelvin) in temperatures {
        gpu.set_replica_reference_temperatures(replica, kelvin)
            .unwrap();
    }
    if setup.coupling.is_some() {
        for (replica, start) in starts.iter().enumerate() {
            gpu.set_replica_leapfrog_variables(
                replica as u32,
                &LeapfrogVariables {
                    box_angstrom: start.box_angstrom,
                    ..LeapfrogVariables::default()
                },
            )
            .unwrap();
        }
    }
    (gpu, energies)
}

/// Advance in packets of the given sizes, reading every replica back after
/// each: per packet, per replica, its snapshot or its error.
async fn run(
    setup: &Setup,
    starts: &[Start],
    packets: &[usize],
) -> Vec<Vec<Result<Snapshot, String>>> {
    run_at(setup, starts, packets, &[]).await
}

async fn run_at(
    setup: &Setup,
    starts: &[Start],
    packets: &[usize],
    temperatures: &[(u32, [f64; 2])],
) -> Vec<Vec<Result<Snapshot, String>>> {
    let context = GpuContext::new(GpuContextOptions::default()).await.unwrap();
    let (gpu, _) = evaluator(&context, setup, starts, temperatures).await;
    let mut done = 0usize;
    let mut out = Vec::new();
    for &steps in packets {
        match setup.integrator {
            Integrator::Leapfrog(_) => gpu
                .dynamics_steps_leapfrog(done as u64, steps)
                .await
                .unwrap(),
            Integrator::LfMiddle => gpu
                .dynamics_steps_lf_middle(steps, 300.0, 1.0)
                .await
                .unwrap(),
            Integrator::Baoab => gpu.dynamics_steps_nvt(steps, 300.0, 1.0).await.unwrap(),
            Integrator::VelocityVerlet => gpu.dynamics_steps(steps).await.unwrap(),
        }
        done += steps;
        let (variables, boxes): (Vec<Option<LeapfrogVariables>>, Vec<[f32; 3]>) =
            if setup.coupling.is_some() {
                gpu.read_leapfrog_variables_replicas()
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|v| (Some(v), v.box_angstrom.map(|b| b as f32)))
                    .unzip()
            } else {
                starts
                    .iter()
                    .map(|s| (None, s.box_angstrom.map(|b| b as f32)))
                    .unzip()
            };
        let snapshots = gpu.read_dynamics_snapshots(&boxes).await.unwrap();
        out.push(
            snapshots
                .into_iter()
                .zip(variables)
                .map(|(snapshot, variables)| {
                    snapshot
                        .map(|(state, energy)| Snapshot {
                            coordinates: state.coordinates,
                            velocities: state.velocities,
                            rng: state.rng_words,
                            variables,
                            potential: energy.lj
                                + energy.rf
                                + energy.bonds
                                + energy.angles
                                + energy.proper_torsions
                                + energy.improper_torsions,
                            virial: energy.virial,
                            rebuilds: state.neighbor_rebuild_count,
                        })
                        .map_err(|error| error.to_string())
                })
                .collect(),
        );
    }
    out
}

/// Two snapshots of one replica after `steps` steps: identical, or as close
/// as a last-bit difference of the forces at the start makes them (it grows
/// by the chaos of the trajectory: up to 0.03 A after 200 steps measured).
/// Panics with the differences otherwise.
fn same_or_last_bit(a: &Snapshot, b: &Snapshot, steps: usize, what: &str) {
    if a == b {
        return;
    }
    let largest = |x: &[Vec3], y: &[Vec3]| {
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
    let (dx, dv) = (
        largest(&a.coordinates, &b.coordinates),
        largest(&a.velocities, &b.velocities),
    );
    let (dx_limit, dv_limit) = if steps <= 1 {
        (1e-5, 1e-2)
    } else if steps <= 100 {
        (1e-2, 0.5)
    } else {
        (0.2, 5.0)
    };
    let de = (a.potential - b.potential).abs() / a.potential.abs().max(1.0);
    let boxes = match (a.variables, b.variables) {
        (Some(x), Some(y)) => (0..3)
            .map(|k| (x.box_angstrom[k] - y.box_angstrom[k]).abs() / x.box_angstrom[k])
            .fold(0.0, f64::max),
        _ => 0.0,
    };
    assert!(
        dx <= dx_limit && dv <= dv_limit && de <= 1e-3 && boxes <= 1e-4 && a.rng == b.rng,
        "{what} after {steps} steps: {}",
        difference(a, b)
    );
    eprintln!(
        "{what} after {steps} steps: not bitwise, within the last-bit limits ({dx:.1e} A, {dv:.1e} A/ps)"
    );
}

/// Where two snapshots differ: the largest coordinate and velocity
/// differences and the atoms, and the scalars.
fn difference(a: &Snapshot, b: &Snapshot) -> String {
    let largest = |x: &[Vec3], y: &[Vec3]| {
        x.iter()
            .zip(y)
            .enumerate()
            .map(|(i, (p, q))| {
                let d = (p.x - q.x)
                    .abs()
                    .max((p.y - q.y).abs())
                    .max((p.z - q.z).abs());
                (d, i)
            })
            .fold((0.0, 0), |m, v| if v.0 > m.0 { v } else { m })
    };
    let differing = |x: &[Vec3], y: &[Vec3]| x.iter().zip(y).filter(|(p, q)| p != q).count();
    format!(
        "coordinates {:?} ({} atoms differ), velocities {:?} ({} differ), rng words differ {}, potential {} / {}, virial {:?} / {:?}, rebuilds {} / {}, variables equal {}",
        largest(&a.coordinates, &b.coordinates),
        differing(&a.coordinates, &b.coordinates),
        largest(&a.velocities, &b.velocities),
        differing(&a.velocities, &b.velocities),
        a.rng.iter().zip(&b.rng).filter(|(x, y)| x != y).count(),
        a.potential,
        b.potential,
        a.virial,
        b.virial,
        a.rebuilds,
        b.rebuilds,
        a.variables == b.variables,
    )
}

/// Packets that cross thermostat, barostat, COM-removal, wrap (every 100
/// steps), resort (every 64) and pair-list rebuild steps.
const PACKETS: [usize; 4] = [1, 36, 50, 113];

fn replicas_match_their_single_runs(electrostatics: ElectrostaticsModel, integrator: Integrator) {
    let _guard = gpu_test_guard();
    let (setup, starts) = starts(electrostatics, integrator, &[11, 12, 13]);
    pollster::block_on(async {
        let batch = run(&setup, &starts, &PACKETS).await;
        for (replica, start) in starts.iter().enumerate() {
            let alone = run(&setup, std::slice::from_ref(start), &PACKETS).await;
            for (packet, (batched, single)) in batch.iter().zip(&alone).enumerate() {
                let single = single[0].as_ref().expect("the replica alone runs");
                let batched = batched[replica].as_ref().expect("the batched replica runs");
                same_or_last_bit(
                    single,
                    batched,
                    PACKETS[..=packet].iter().sum(),
                    &format!(
                        "{:?} {:?} replica {replica} against its single run",
                        setup.electrostatics, setup.integrator
                    ),
                );
            }
            // the replicas really are different trajectories
            if replica > 0 {
                let a = batch[3][0].as_ref().unwrap();
                let b = batch[3][replica].as_ref().unwrap();
                assert!(a.coordinates != b.coordinates);
            }
        }
        // the run met pair-list rebuilds
        assert!(batch[3][0].as_ref().unwrap().rebuilds > 1);
        if setup.integrator == Integrator::Leapfrog(Ensemble::Npt) {
            // and the boxes diverged, replica by replica
            let boxes: Vec<[f64; 3]> = batch[3]
                .iter()
                .map(|s| s.as_ref().unwrap().variables.unwrap().box_angstrom)
                .collect();
            assert!(boxes[0] != boxes[1] && boxes[1] != boxes[2], "{boxes:?}");
        }
    });
}

#[test]
fn pme_npt_leapfrog_replicas_match_their_single_runs() {
    replicas_match_their_single_runs(
        ElectrostaticsModel::Pme,
        Integrator::Leapfrog(Ensemble::Npt),
    );
}

#[test]
fn reaction_field_nvt_leapfrog_replicas_match_their_single_runs() {
    replicas_match_their_single_runs(
        ElectrostaticsModel::ReactionField,
        Integrator::Leapfrog(Ensemble::Nvt),
    );
}

#[test]
fn lf_middle_replicas_match_their_single_runs() {
    replicas_match_their_single_runs(ElectrostaticsModel::ReactionField, Integrator::LfMiddle);
}

#[test]
fn baoab_and_velocity_verlet_replicas_match_their_single_runs() {
    replicas_match_their_single_runs(ElectrostaticsModel::ReactionField, Integrator::Baoab);
    replicas_match_their_single_runs(
        ElectrostaticsModel::ReactionField,
        Integrator::VelocityVerlet,
    );
}

/// Replicas 0 and 2 of a batch are the same whatever replica 1 does: started
/// from another state; from one with two atoms 0.01 A apart, which fails at
/// once (its status word names the reason; a session would stop there, the
/// test runs on); or from one with a non-finite position, which every kernel
/// then meets in that replica on every step.
#[test]
fn a_replica_neither_sees_nor_changes_the_others() {
    let _guard = gpu_test_guard();
    let integrator = Integrator::Leapfrog(Ensemble::Npt);
    let (setup, starts) = starts(ElectrostaticsModel::Pme, integrator, &[11, 12, 13, 21]);
    let mut clash = starts[1].clone();
    clash.coordinates[1] = clash.coordinates[0];
    clash.coordinates[1].x += 0.01;
    let mut nonfinite = starts[1].clone();
    nonfinite.coordinates[5].y = f64::NAN;
    pollster::block_on(async {
        let reference = run(&setup, &starts[..3], &PACKETS).await;
        let with = |replica: &Start| [starts[0].clone(), replica.clone(), starts[2].clone()];
        let other = run(&setup, &with(&starts[3]), &PACKETS).await;
        let clashing = run(&setup, &with(&clash), &PACKETS).await;
        let broken = run(&setup, &with(&nonfinite), &PACKETS).await;
        for packet in 0..PACKETS.len() {
            for replica in [0, 2] {
                let expected = reference[packet][replica].as_ref().unwrap();
                for (label, run) in [("other", &other), ("clash", &clashing), ("nan", &broken)] {
                    same_or_last_bit(
                        expected,
                        run[packet][replica].as_ref().unwrap(),
                        PACKETS[..=packet].iter().sum(),
                        &format!("{label}: replica {replica}"),
                    );
                }
            }
            assert!(other[packet][1].as_ref().unwrap() != reference[packet][1].as_ref().unwrap());
            // whichever kernel met the NaN last: a force or an energy
            let error = broken[packet][1].as_ref().expect_err("the replica fails");
            assert!(
                error.contains("not finite") || error.contains("fixed-point"),
                "{error}"
            );
        }
        let error = clashing[0][1].as_ref().expect_err("the clash fails");
        assert!(error.starts_with("GPU execution failed: "), "{error}");
        eprintln!("the clashing replica reports: {error}");
    });
}

/// A replica of a batch may run at its own temperature (the basis of replica
/// exchange): with 350 K set for replica 1 it follows a single run whose
/// coupling is at 350 K, and replica 0 still its 300 K run.
#[test]
fn a_replica_runs_at_its_own_temperature() {
    let _guard = gpu_test_guard();
    let integrator = Integrator::Leapfrog(Ensemble::Nvt);
    let (setup, starts) = starts(ElectrostaticsModel::Pme, integrator, &[11, 12]);
    let mut hot = Setup {
        coupling: setup.coupling.clone(),
        backend: setup.backend.clone(),
        ..setup
    };
    let coupling = hot.coupling.as_mut().unwrap();
    // as `TemperatureGroup::inverse_mass` gives it for a 350 K group
    let period = 0.5 / std::f64::consts::TAU;
    coupling.reference_temperature_k = [350.0; 2];
    coupling.inverse_q = [1.0 / (period * period * 350.0); 2];
    let packets = [50, 150];
    pollster::block_on(async {
        let batch = run_at(&setup, &starts, &packets, &[(1, [350.0; 2])]).await;
        let cold = run(&setup, &starts[..1], &packets).await;
        let warm = run(&hot, &starts[1..], &packets).await;
        for packet in 0..packets.len() {
            let steps: usize = packets[..=packet].iter().sum();
            same_or_last_bit(
                cold[packet][0].as_ref().unwrap(),
                batch[packet][0].as_ref().unwrap(),
                steps,
                "300 K replica",
            );
            same_or_last_bit(
                warm[packet][0].as_ref().unwrap(),
                batch[packet][1].as_ref().unwrap(),
                steps,
                "350 K replica",
            );
        }
        // and the 350 K replica's thermostat pushes the other way
        let xi = |s: &Result<Snapshot, String>| {
            s.as_ref().unwrap().variables.unwrap().thermostat_position[0]
        };
        assert!(
            xi(&batch[1][1]) < xi(&batch[1][0]),
            "{} {}",
            xi(&batch[1][1]),
            xi(&batch[1][0])
        );
    });
}

/// The device's limits bound the batch: a request beyond them is refused
/// with a capacity error, not a broken evaluator.
#[test]
fn a_batch_beyond_the_device_limits_is_refused() {
    let _guard = gpu_test_guard();
    let (setup, _) = starts(
        ElectrostaticsModel::Pme,
        Integrator::Leapfrog(Ensemble::Npt),
        &[11],
    );
    pollster::block_on(async {
        let context = GpuContext::new(GpuContextOptions::default()).await.unwrap();
        let packing = PbcPacking::new(system(), CUTOFF, SKIN).unwrap();
        let most =
            ResidentPbc::max_batch_replicas(context.limits(), &packing, &setup.backend).unwrap();
        assert!(
            (2..=glysys_gpu::pbc::MAX_REPLICAS).contains(&most),
            "{most}"
        );
        let refused = ResidentPbc::with_context_replicas(
            &context,
            &packing,
            &setup.backend,
            glysys_gpu::pbc::MAX_REPLICAS + 1,
        )
        .await;
        assert!(matches!(refused, Err(glysys_gpu::device::Error::Capacity)));
        // a tighter (browser-like) limit takes fewer
        let mut limits = context.limits().clone();
        limits.max_storage_buffer_binding_size = 1 << 20;
        let few = ResidentPbc::max_batch_replicas(&limits, &packing, &setup.backend).unwrap();
        assert!(few < most, "{few} of {most}");
    });
}
