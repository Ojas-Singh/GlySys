//! 4 fs time steps with hydrogen mass repartitioning (HMR): the time-step
//! limit follows the masses of the system, the protocol can repartition at
//! run time, and each explicit integrator runs a short 4 fs trajectory that
//! keeps its constraints, temperature and (where it applies) density.
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};
use glysys_dynamics::explicit::{ExplicitSimulation, kinetic_energy, timestep_limit_fs};
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, LangevinDiscretization, PressureCoupling,
    SimulationProtocol, SolventModel, Thermostat, ThermostatGroup, apply_mass_repartitioning,
};

fn solvated_dipeptide(padding: f64, factor: f64) -> ParameterizedSystem {
    SystemBuilder::new(BuildOptions {
        add_water: true,
        add_ions: false,
        padding_angstrom: padding,
        mass_repartition_factor: factor,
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
        friction_per_ps: 1.0,
        equilibration_steps: 0,
        production_steps: steps,
        save_every: 10,
        minimization_iterations: 100,
        cutoff_angstrom: Some(6.0),
        seed: 3,
        ..Default::default()
    }
}

fn baoab_npt(steps: usize) -> SimulationProtocol {
    SimulationProtocol {
        langevin_discretization: LangevinDiscretization::Baoab,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Npt,
        equilibration_steps: 50,
        pressure_bar: 1.0,
        barostat_interval: 10,
        pressure_coupling: PressureCoupling::MonteCarlo,
        ..lf_middle(steps)
    }
}

fn leapfrog_npt(steps: usize) -> SimulationProtocol {
    let group = |name: &str| ThermostatGroup {
        name: name.into(),
        tau_ps: 0.5,
        reference_temperature_k: 300.0,
    };
    SimulationProtocol {
        thermostat: Thermostat::NoseHoover,
        langevin_discretization: LangevinDiscretization::Baoab,
        electrostatics: ElectrostaticsModel::Pme,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Npt,
        equilibration_steps: 50,
        pressure_coupling: PressureCoupling::ParrinelloRahman,
        pressure_tau_ps: Some(2.0),
        pressure_compressibility_bar_inverse: vec![4.5e-5],
        thermostat_groups: vec![group("WAT"), group("System_&_!WAT")],
        com_mode: Some("linear".into()),
        com_groups: vec!["WAT".into(), "System_&_!WAT".into()],
        dispersion_correction: true,
        ..lf_middle(steps)
    }
}

#[test]
fn the_time_step_limit_follows_the_hydrogen_masses() {
    let plain = solvated_dipeptide(6.0, 1.0);
    let heavy = solvated_dipeptide(6.0, 3.0);
    assert_eq!(timestep_limit_fs(&plain, ConstraintModel::Settle), 2.0);
    assert_eq!(timestep_limit_fs(&heavy, ConstraintModel::Settle), 4.0);
    // flexible water is not helped by heavier solute hydrogens
    assert_eq!(timestep_limit_fs(&heavy, ConstraintModel::None), 1.0);
    // factor 2 (2.016 Da) is not enough for 4 fs
    assert_eq!(
        timestep_limit_fs(&solvated_dipeptide(6.0, 2.0), ConstraintModel::Settle),
        2.0
    );

    let error = ExplicitSimulation::new(&plain, lf_middle(10))
        .err()
        .expect("4 fs with 1.008 Da hydrogens")
        .to_string();
    assert!(error.contains("limit of 2.0 fs"), "{error}");
    let mut protocol = lf_middle(10);
    protocol.timestep_fs = 4.5;
    assert!(protocol.validate().is_err());
    // implicit solvent stays at 2 fs
    protocol.timestep_fs = 4.0;
    protocol.solvent = SolventModel::Implicit;
    protocol.constraints = ConstraintModel::HBonds;
    assert!(protocol.validate().is_err());
}

#[test]
fn a_protocol_repartitions_at_run_time_and_the_drivers_check_it() {
    let prepared = solvated_dipeptide(6.0, 3.0);
    let mut protocol = lf_middle(10);
    protocol.mass_repartition_factor = Some(3.0);
    // the plain system does not carry the masses the protocol asks for
    let mut system = solvated_dipeptide(6.0, 1.0);
    let error = ExplicitSimulation::new(&system, protocol.clone())
        .err()
        .expect("masses not repartitioned")
        .to_string();
    assert!(error.contains("not repartitioned"), "{error}");
    apply_mass_repartitioning(&mut system, &protocol).unwrap();
    // the same masses as at preparation, and applying again changes nothing
    let masses = |s: &ParameterizedSystem| s.atoms().iter().map(|a| a.mass()).collect::<Vec<_>>();
    assert_eq!(masses(&system), masses(&prepared));
    apply_mass_repartitioning(&mut system, &protocol).unwrap();
    assert_eq!(masses(&system), masses(&prepared));
    let simulation = ExplicitSimulation::new(&system, protocol.clone()).unwrap();
    assert_eq!(simulation.masses(), masses(&prepared).as_slice());
    // the prepared system runs the protocol as it is
    ExplicitSimulation::new(&prepared, protocol.clone()).unwrap();

    // water too, as GROMACS does
    protocol.mass_repartition_water = true;
    let mut system = solvated_dipeptide(6.0, 1.0);
    apply_mass_repartitioning(&mut system, &protocol).unwrap();
    let water: Vec<_> = system
        .atoms()
        .iter()
        .filter(|a| system.residues()[a.residue_index()].name() == "WAT")
        .map(|a| a.mass())
        .collect();
    assert!(
        water
            .chunks(3)
            .all(|w| (w[0] - (16.0 - 2.0 * 2.016)).abs() < 1e-9
                && (w[1] - 3.024).abs() < 1e-12
                && (w[2] - 3.024).abs() < 1e-12)
    );
    ExplicitSimulation::new(&system, protocol).unwrap();

    let mut bad = lf_middle(10);
    bad.mass_repartition_water = true;
    assert!(bad.validate().is_err());
    bad.mass_repartition_factor = Some(0.5);
    assert!(bad.validate().is_err());
}

/// Run `steps` steps at 4 fs and return the mean temperature of the second
/// half and the final density. Constraints must hold after every step that
/// keeps the box; Parrinello-Rahman scales every coordinate with the box, as
/// GROMACS does, which stretches a constraint by its share of the box change
/// until the next step restores it.
fn run(system: &ParameterizedSystem, protocol: SimulationProtocol, steps: usize) -> (f64, f64) {
    let mut simulation = ExplicitSimulation::new(system, protocol).unwrap();
    let mut temperatures = Vec::new();
    for _ in 0..steps {
        let box_before = simulation.state.box_angstrom;
        simulation.step().unwrap();
        let stretch = (simulation.state.box_angstrom[0] / box_before[0] - 1.).abs();
        let violation = simulation.constraint_violation().unwrap();
        assert!(
            violation < 1e-4 + 2.0 * stretch,
            "constraint residual {violation} A (box scaled by {stretch:e})"
        );
        temperatures.push(simulation.frame().temperature_k);
    }
    let tail = &temperatures[steps / 2..];
    let total: f64 = simulation.masses().iter().sum();
    let plain: f64 = system.atoms().iter().map(|a| a.mass()).sum();
    assert!((total - plain).abs() < 1e-9);
    (
        tail.iter().sum::<f64>() / tail.len() as f64,
        simulation.frame().density_g_ml,
    )
}

#[test]
fn lf_middle_runs_at_4_fs_with_repartitioned_hydrogens() {
    let system = solvated_dipeptide(6.0, 3.0);
    let (temperature, _) = run(&system, lf_middle(300), 300);
    assert!(
        (temperature - 300.).abs() < 30.,
        "LF-middle mean temperature {temperature} K"
    );
}

#[test]
fn baoab_with_the_monte_carlo_barostat_runs_at_4_fs() {
    // The kinetic temperature of BAOAB's full-step velocities is below the
    // target by a share that grows with (step x frequency)^2 (water
    // librations at 4 fs: a few percent), and 1/ps friction has not
    // finished heating the minimised start after 1.2 ps; the bound is wide.
    let system = solvated_dipeptide(6.0, 3.0);
    let (temperature, density) = run(&system, baoab_npt(250), 300);
    assert!(
        temperature > 230. && temperature < 330.,
        "BAOAB mean temperature {temperature} K"
    );
    assert!(density > 0.8 && density < 1.2, "density {density}");
}

#[test]
fn leapfrog_nose_hoover_parrinello_rahman_runs_at_4_fs() {
    let system = solvated_dipeptide(9.0, 3.0);
    let mut protocol = leapfrog_npt(250);
    protocol.cutoff_angstrom = Some(9.0);
    let (temperature, density) = run(&system, protocol, 300);
    assert!(
        (temperature - 300.).abs() < 30.,
        "leap-frog mean temperature {temperature} K"
    );
    assert!(density > 0.8 && density < 1.2, "density {density}");
}

/// Change of the total energy per atom over 1 ps of velocity Verlet NVE,
/// after 0.2 ps that let the minimised start settle.
fn nve_drift(timestep_fs: f64, factor: f64) -> f64 {
    let system = solvated_dipeptide(9.0, factor);
    let steps = (1200. / timestep_fs) as usize;
    let protocol = SimulationProtocol {
        equilibration_ensemble: Ensemble::Nve,
        production_ensemble: Ensemble::Nve,
        production_steps: steps,
        cutoff_angstrom: Some(9.0),
        seed: 7,
        minimization_iterations: 50,
        langevin_discretization: LangevinDiscretization::Baoab,
        timestep_fs,
        ..lf_middle(steps)
    };
    let mut simulation = ExplicitSimulation::new(&system, protocol).unwrap();
    let total = |s: &ExplicitSimulation| {
        s.state.potential_energy + kinetic_energy(s.masses(), &s.state.velocities)
    };
    let settle = (200. / timestep_fs) as usize;
    let mut start = 0.;
    for step in 0..steps {
        if step == settle {
            start = total(&simulation);
        }
        simulation.step().unwrap();
        assert!(simulation.constraint_violation().unwrap() < 1e-8);
    }
    (total(&simulation) - start) / simulation.masses().len() as f64
}

#[test]
fn velocity_verlet_conserves_energy_at_4_fs_as_at_2_fs() {
    let two = nve_drift(2.0, 1.0);
    let four = nve_drift(4.0, 3.0);
    assert!(
        four.abs() < 0.005,
        "per-atom change over 1 ps at 4 fs: {four}"
    );
    assert!(
        four.abs() < 2.0 * two.abs() + 0.001,
        "4 fs {four} against 2 fs {two} kcal/mol per atom"
    );
}
