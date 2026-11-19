//! Temperature, potential energy and density of a prepared solvated bundle
//! under the browser laboratory's Langevin protocol: rigid water, 2 fs (or
//! `TIMESTEP_FS`),
//! 300 K, friction 1/ps (`FRICTION` overrides it), reaction field at 9 A,
//! dispersion correction, 200 minimisation iterations, and for NPT a Monte
//! Carlo barostat every 25 steps at 1 bar (adapting during equilibration).
//!
//! usage: thermostat_check SNAPSHOT_DIR MODE EQUILIBRATION_PS PRODUCTION_PS [SEED]
//!
//! MODE: `baoab-nvt`, `baoab-npt`, `lf-middle-nvt`, `vrescale-nvt`,
//! `baoab-nve` (BAOAB without friction) or `vv-nve` (the NVE integrator).
//!
//! Every 10 production steps it records the kinetic temperature of the
//! stored velocities, the reported one (`frame().temperature_k`), the
//! potential energy and the density, and prints their means with standard
//! errors from 10 blocks; then the mean stored-velocity temperature of the
//! water, the ions and the rest (the solute), and the drift of the total
//! energy computed with the stored velocities.
use glysys::ParameterizedSystem;
use glysys_dynamics::explicit::{ExplicitSimulation, kinetic_energy, kinetic_temperature};
use glysys_dynamics::{
    ACCEL, ConstraintModel, Ensemble, LangevinDiscretization, SimulationProtocol, SimulationStage,
    SolventModel, Thermostat,
};
use std::time::Instant;

fn mean_and_error(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let blocks = 10;
    let size = values.len() / blocks;
    if size == 0 {
        return (mean, f64::NAN);
    }
    let block_means: Vec<f64> = (0..blocks)
        .map(|b| values[b * size..(b + 1) * size].iter().sum::<f64>() / size as f64)
        .collect();
    let spread = block_means.iter().map(|m| (m - mean).powi(2)).sum::<f64>()
        / (blocks as f64 * (blocks as f64 - 1.));
    (mean, spread.sqrt())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!(
            "usage: thermostat_check SNAPSHOT_DIR MODE EQUILIBRATION_PS PRODUCTION_PS [SEED]"
        );
        std::process::exit(2);
    }
    let mode = args[2].as_str();
    let equilibration_ps: f64 = args[3].parse().unwrap();
    let production_ps: f64 = args[4].parse().unwrap();
    let seed: u64 = args.get(5).map_or(1, |s| s.parse().unwrap());
    let (ensemble, discretization, thermostat) = match mode {
        "baoab-nvt" => (
            Ensemble::Nvt,
            LangevinDiscretization::Baoab,
            Thermostat::Langevin,
        ),
        "baoab-npt" => (
            Ensemble::Npt,
            LangevinDiscretization::Baoab,
            Thermostat::Langevin,
        ),
        "lf-middle-nvt" => (
            Ensemble::Nvt,
            LangevinDiscretization::LfMiddle,
            Thermostat::Langevin,
        ),
        "vrescale-nvt" => (
            Ensemble::Nvt,
            LangevinDiscretization::Baoab,
            Thermostat::VRescale,
        ),
        // no friction: the BAOAB splitting as a plain constrained integrator
        "baoab-nve" => (
            Ensemble::Nvt,
            LangevinDiscretization::Baoab,
            Thermostat::Langevin,
        ),
        "vv-nve" => (
            Ensemble::Nve,
            LangevinDiscretization::Baoab,
            Thermostat::Langevin,
        ),
        other => panic!("unknown mode {other}"),
    };
    let json = std::fs::read_to_string(format!("{}/system.snapshot.json", args[1])).unwrap();
    let system = ParameterizedSystem::from_snapshot_json(&json).unwrap();
    // TIMESTEP_FS sets another step (4 needs a box prepared with --hmr)
    let timestep_fs: f64 = std::env::var("TIMESTEP_FS").map_or(2.0, |v| v.parse().unwrap());
    let steps = |ps: f64| (ps * 1000. / timestep_fs).round() as usize;
    let (equilibration, production) = (steps(equilibration_ps), steps(production_ps));
    let protocol = SimulationProtocol {
        temperature_k: 300.,
        timestep_fs,
        friction_per_ps: std::env::var("FRICTION")
            .ok()
            .map_or(if mode.ends_with("-nve") { 0. } else { 1. }, |v| {
                v.parse().unwrap()
            }),
        langevin_discretization: discretization,
        thermostat,
        solvent: SolventModel::Explicit,
        constraints: ConstraintModel::Settle,
        cutoff_angstrom: Some(9.),
        rf_dielectric: Some(78.5),
        dispersion_correction: true,
        barostat_interval: 25,
        pressure_bar: 1.,
        minimization_iterations: 200,
        save_every: 1_000_000,
        seed,
        equilibration_ensemble: ensemble,
        production_ensemble: ensemble,
        equilibration_steps: equilibration,
        production_steps: production,
        stages: Some(vec![
            SimulationStage {
                id: "equilibration".into(),
                ensemble,
                steps: equilibration,
                barostat_adaptation: ensemble == Ensemble::Npt,
            },
            SimulationStage {
                id: "production".into(),
                ensemble,
                steps: production,
                barostat_adaptation: false,
            },
        ]),
        ..SimulationProtocol::default()
    };
    let started = Instant::now();
    let mut sim = ExplicitSimulation::new(&system, protocol).unwrap();
    let masses: Vec<f64> = sim.masses().to_vec();
    let dof = sim.state.degrees_of_freedom;
    println!(
        "{mode} seed {seed}: {} atoms, {dof} degrees of freedom, box {:?}, set up in {:.1} s",
        masses.len(),
        sim.state.box_angstrom,
        started.elapsed().as_secs_f64()
    );
    // temperature groups: water, ions, the rest (solute)
    let waters = glysys_energy::pbc::classify_waters(&system);
    let mut group = vec![2usize; masses.len()];
    for w in &waters {
        for &a in w {
            group[a] = 0;
        }
    }
    let mut bonded = vec![false; masses.len()];
    for bond in system.bonds() {
        for a in bond.atoms() {
            bonded[a] = true;
        }
    }
    for i in 0..masses.len() {
        if group[i] == 2 && !bonded[i] {
            group[i] = 1;
        }
    }
    let count = |g: usize| group.iter().filter(|&&x| x == g).count();
    let constraints = 3 * masses.len() - dof;
    let group_dof = [
        (6 * waters.len()) as f64,
        (3 * count(1)) as f64,
        (3 * count(2) - (constraints - 3 * waters.len())) as f64,
    ];
    let mut group_t = [0.; 3];
    let started = Instant::now();
    for _ in 0..equilibration {
        sim.step().unwrap();
    }
    let (mut raw, mut reported, mut potential, mut density, mut total) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..production {
        sim.step().unwrap();
        if sim.state.step.is_multiple_of(10) {
            let frame = sim.frame();
            raw.push(kinetic_temperature(
                kinetic_energy(&masses, &sim.state.velocities),
                dof,
            ));
            reported.push(frame.temperature_k);
            let mut k = [0.; 3];
            for ((m, v), g) in masses.iter().zip(&sim.state.velocities).zip(&group) {
                k[*g] += m * (v.x * v.x + v.y * v.y + v.z * v.z) / (2. * ACCEL);
            }
            for g in 0..3 {
                if group_dof[g] > 0. {
                    group_t[g] += kinetic_temperature(k[g], 1) / group_dof[g];
                }
            }
            potential.push(sim.state.potential_energy);
            total.push(sim.state.potential_energy + kinetic_energy(&masses, &sim.state.velocities));
            density.push(frame.density_g_ml);
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let (t_raw, e_raw) = mean_and_error(&raw);
    let (t_rep, e_rep) = mean_and_error(&reported);
    let (u, e_u) = mean_and_error(&potential);
    let (rho, e_rho) = mean_and_error(&density);
    println!(
        "{mode} seed {seed}: stored-velocity T {t_raw:.2} +- {e_raw:.2} K, reported T {t_rep:.2} +- {e_rep:.2} K, \
         U {u:.1} +- {e_u:.1} kcal/mol, density {rho:.4} +- {e_rho:.4} g/mL, \
         {} samples over {production_ps} ps after {equilibration_ps} ps, {elapsed:.0} s",
        raw.len()
    );
    let samples = raw.len() as f64;
    println!(
        "{mode} seed {seed}: stored-velocity T by group: water {:.2} K ({} dof), ions {:.2} K ({} dof), solute {:.2} K ({} dof)",
        group_t[0] / samples,
        group_dof[0],
        group_t[1] / samples,
        group_dof[1],
        group_t[2] / samples,
        group_dof[2]
    );
    // least-squares slope of the total energy (stored velocities)
    let n = total.len() as f64;
    let mean_t = (n - 1.) / 2.;
    let mean_e = total.iter().sum::<f64>() / n;
    let slope = total
        .iter()
        .enumerate()
        .map(|(i, e)| (i as f64 - mean_t) * (e - mean_e))
        .sum::<f64>()
        / total
            .iter()
            .enumerate()
            .map(|(i, _)| (i as f64 - mean_t).powi(2))
            .sum::<f64>();
    println!(
        "{mode} seed {seed}: total energy drift {:.3} kcal/mol/ps (first {:.1}, last {:.1})",
        slope / (10. * timestep_fs * 0.001),
        total[0],
        total[total.len() - 1]
    );
    if ensemble == Ensemble::Npt {
        println!(
            "barostat {} accepted of {}",
            sim.state.barostat_accepts, sim.state.barostat_attempts
        );
    }
}
