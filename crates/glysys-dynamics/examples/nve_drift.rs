//! Energy conservation of the CPU explicit-solvent integrators.
//!
//! Minimises a prepared box, equilibrates it at 300 K (BAOAB Langevin, 1/ps,
//! for velocity Verlet; Nose-Hoover for the leap-frog integrator), then runs
//! constant energy. Writes `PREFIX.jsonl` (step, time, potential, kinetic and
//! total energy every SAMPLE steps of the NVE stage), `PREFIX.start.json`
//! (coordinates, velocities and box at the start of the NVE stage, for
//! OpenMM) and prints the drift of the total energy from a linear fit, per ns
//! and in kT per ns and degree of freedom.
//!
//! usage: nve_drift DIR vv|leapfrog rf|pme DT_FS EQUIL_PS NVE_PS SAMPLE PREFIX [CUTOFF] [SEED]
//!
//! `GLYSYS_CPU_REFERENCE_PAIRS=1` evaluates pairs with the f64 reference
//! loop instead of the f32 cluster engine. The leap-frog run removes the
//! centre-of-mass motion of water and of the rest separately, as the GOTW
//! recipe does; `NVE_COM=one` removes that of the whole system, `none` none.
use glysys::ParameterizedSystem;
use glysys_dynamics::explicit::{ExplicitSimulation, kinetic_energy};
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, LangevinDiscretization, SimulationProtocol,
    SimulationStage, SolventModel, Thermostat, ThermostatGroup,
};

const KB: f64 = 0.001_987_204_258_640_83;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let system = ParameterizedSystem::from_snapshot_json(
        &std::fs::read_to_string(format!("{}/system.snapshot.json", a[1])).unwrap(),
    )
    .unwrap();
    let leapfrog = a[2] == "leapfrog";
    let pme = a[3] == "pme";
    let dt: f64 = a[4].parse().unwrap();
    let equilibration = (a[5].parse::<f64>().unwrap() * 1000. / dt).round() as usize;
    let nve = (a[6].parse::<f64>().unwrap() * 1000. / dt).round() as usize;
    let sample: usize = a[7].parse().unwrap();
    let prefix = &a[8];
    let cutoff: f64 = a.get(9).map_or(9.0, |s| s.parse().unwrap());
    let seed: u64 = a.get(10).map_or(1, |s| s.parse().unwrap());
    let group = |name: &str| ThermostatGroup {
        name: name.into(),
        tau_ps: 1.0,
        reference_temperature_k: 300.0,
    };
    let mut protocol = SimulationProtocol {
        solvent: SolventModel::Explicit,
        constraints: ConstraintModel::Settle,
        timestep_fs: dt,
        temperature_k: 300.0,
        friction_per_ps: 1.0,
        cutoff_angstrom: Some(cutoff),
        rf_dielectric: (!pme).then_some(78.5),
        electrostatics: if pme {
            ElectrostaticsModel::Pme
        } else {
            ElectrostaticsModel::ReactionField
        },
        thermostat: Thermostat::Langevin,
        langevin_discretization: LangevinDiscretization::Baoab,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Nve,
        equilibration_steps: equilibration,
        production_steps: nve,
        save_every: sample,
        minimization_iterations: 500,
        seed,
        ..SimulationProtocol::default()
    };
    if leapfrog {
        protocol.thermostat = Thermostat::NoseHoover;
        protocol.thermostat_groups = vec![group("WAT"), group("System_&_!WAT")];
        // centre-of-mass removal as the GOTW recipe (two groups), or one
        // group for the whole system (NVE_COM=one), or none (NVE_COM=none)
        match std::env::var("NVE_COM").as_deref() {
            Ok("none") => {
                protocol.com_mode = Some("none".into());
                protocol.com_groups = vec![];
            }
            Ok("one") => {
                protocol.com_mode = Some("linear".into());
                protocol.com_groups = vec!["System".into()];
            }
            _ => {
                protocol.com_mode = Some("linear".into());
                protocol.com_groups = vec!["WAT".into(), "System_&_!WAT".into()];
            }
        }
        protocol.stages = Some(vec![
            SimulationStage {
                id: "nvt".into(),
                ensemble: Ensemble::Nvt,
                steps: equilibration,
                barostat_adaptation: false,
            },
            SimulationStage {
                id: "nve".into(),
                ensemble: Ensemble::Nve,
                steps: nve,
                barostat_adaptation: false,
            },
        ]);
    }
    let mut sim = ExplicitSimulation::new(&system, protocol).unwrap();
    let masses: Vec<f64> = system.atoms().iter().map(|atom| atom.mass()).collect();
    for _ in 0..equilibration {
        sim.step().unwrap();
    }
    let start = &sim.state;
    std::fs::write(
        format!("{prefix}.start.json"),
        serde_json::to_string(&serde_json::json!({
            "step": start.step,
            "box_angstrom": start.box_angstrom,
            "coordinates": start.coordinates.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>(),
            "velocities": start.velocities.iter().map(|v| [v.x, v.y, v.z]).collect::<Vec<_>>(),
            "potential_energy": start.potential_energy,
            "degrees_of_freedom": start.degrees_of_freedom,
            "protocol": start.protocol,
        }))
        .unwrap(),
    )
    .unwrap();
    let dof = start.degrees_of_freedom as f64;
    let mut out = String::new();
    let (mut t, mut e, mut temperature) = (Vec::new(), Vec::new(), Vec::new());
    let started = std::time::Instant::now();
    for step in 0..=nve {
        if step > 0 {
            sim.step().unwrap();
        }
        if step % sample == 0 {
            let kinetic = kinetic_energy(&masses, &sim.state.velocities);
            let potential = sim.state.potential_energy;
            let time = step as f64 * dt * 1e-3;
            out.push_str(&format!(
                "{{\"step\":{step},\"time_ps\":{time},\"potential\":{potential},\"kinetic\":{kinetic},\"total\":{}}}\n",
                potential + kinetic
            ));
            t.push(time);
            e.push(potential + kinetic);
            temperature.push(2. * kinetic / (dof * KB));
        }
    }
    std::fs::write(format!("{prefix}.jsonl"), out).unwrap();
    let n = t.len() as f64;
    let (mt, me) = (t.iter().sum::<f64>() / n, e.iter().sum::<f64>() / n);
    let slope = t
        .iter()
        .zip(&e)
        .map(|(x, y)| (x - mt) * (y - me))
        .sum::<f64>()
        / t.iter().map(|x| (x - mt).powi(2)).sum::<f64>()
        * 1000.;
    let mean_t = temperature.iter().sum::<f64>() / n;
    println!(
        "{}",
        serde_json::json!({
            "prefix": prefix,
            "integrator": a[2],
            "electrostatics": a[3],
            "dt_fs": dt,
            "cutoff": cutoff,
            "nve_ps": nve as f64 * dt * 1e-3,
            "dof": dof,
            "drift_kcal_mol_per_ns": slope,
            "drift_kt_per_ns_per_dof": slope / dof / (KB * mean_t),
            "temperature_start": temperature[0],
            "temperature_end": temperature[temperature.len() - 1],
            "nve_seconds": started.elapsed().as_secs_f64(),
            "reference_pairs": std::env::var_os("GLYSYS_CPU_REFERENCE_PAIRS").is_some(),
            "com_groups": sim.state.protocol.com_groups,
            "com_interval": sim.state.protocol.com_removal_interval,
        })
    );
}
