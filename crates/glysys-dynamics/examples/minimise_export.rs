//! Minimise a prepared box on the CPU with the reference PME evaluator and
//! L-BFGS, CMAP terms and virtual sites included: the path for systems the
//! dynamics engine refuses (ff19SB, OPC, TIP4P-Ew, ...). Every bond is
//! flexible; extra points are placed from their atoms at every evaluation and
//! hand their force to them. Writes the minimised coordinates as JSON
//! (`{"coordinates": [[x, y, z], ...]}`, Å; `pme_snapshot --coordinates`
//! reads it) and prints the energies before and after.
//!
//! usage: minimise_export SNAPSHOT ITERATIONS OUT.json [CUTOFF]
use glysys::{ParameterizedSystem, Vec3};
use glysys_energy::pbc::{BoxVectors, PbcForceField, PbcNeighborList};
use glysys_energy::pme::{PmeEngine, PmeParameters};
use glysys_opt::{DifferentiableObjective, LbfgsConfig, lbfgs_minimize_with_progress};

struct Objective<'a> {
    field: PbcForceField<'a>,
    engine: PmeEngine,
    box_vec: BoxVectors,
    cutoff: f64,
    evaluations: usize,
    engine_atoms: usize,
}

fn points(values: &[f64]) -> Vec<Vec3> {
    values
        .chunks(3)
        .map(|p| Vec3 {
            x: p[0],
            y: p[1],
            z: p[2],
        })
        .collect()
}

impl Objective<'_> {
    fn energy(&mut self, coordinates: &[Vec3]) -> glysys_energy::pbc::PbcEnergy {
        let wrapped: Vec<Vec3> = coordinates.iter().map(|p| self.box_vec.wrap(*p)).collect();
        let pairs = PbcNeighborList::build(&wrapped, &self.box_vec, self.cutoff, 0.0)
            .expect("pair list")
            .pairs;
        self.evaluations += 1;
        self.field
            .evaluate_pme(
                &mut self.engine,
                coordinates,
                &self.box_vec,
                &pairs,
                self.cutoff,
            )
            .expect("PME evaluation")
    }
}

impl DifferentiableObjective for Objective<'_> {
    fn dimension(&self) -> usize {
        3 * self.engine_atoms
    }

    fn value_gradient(&mut self, point: &[f64], gradient: &mut [f64]) -> glysys_opt::Result<f64> {
        let result = self.energy(&points(point));
        for (slot, g) in gradient.chunks_mut(3).zip(&result.gradients) {
            slot.copy_from_slice(&[g.x, g.y, g.z]);
        }
        Ok(result.components.total())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let system = ParameterizedSystem::from_snapshot_json(
        &std::fs::read_to_string(&args[1]).expect("snapshot"),
    )
    .expect("valid snapshot");
    let iterations: usize = args[2].parse().expect("ITERATIONS");
    let cutoff: f64 = args
        .get(4)
        .map_or(9.0, |value| value.parse().expect("CUTOFF"));
    let box_vec = BoxVectors::from_system(&system).expect("periodic box");
    let parameters = PmeParameters::for_box(&box_vec, cutoff, 1e-5, 1.2, 4).expect("PME");
    let mut objective = Objective {
        field: PbcForceField::new(&system, Vec::new()).expect("force field"),
        engine: PmeEngine::new(&system, parameters).expect("PME engine"),
        box_vec,
        cutoff,
        evaluations: 0,
        engine_atoms: system.atom_count(),
    };
    let start = system.coordinates();
    let before = objective.energy(&start).components;
    let initial: Vec<f64> = start.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let config = LbfgsConfig {
        max_iterations: iterations,
        max_coordinate_step: Some(0.1),
        gradient_tolerance: 1e-3,
        ..LbfgsConfig::default()
    };
    let started = std::time::Instant::now();
    let mut last_progress = None;
    let outcome = lbfgs_minimize_with_progress(&mut objective, &initial, &config, |progress| {
        last_progress = Some((progress.rms_gradient, progress.max_gradient));
    })
    .expect("L-BFGS");
    let mut minimised = points(&outcome.point);
    for site in system.virtual_sites() {
        minimised[site.site()] = site.position(&minimised);
    }
    let after = objective.energy(&minimised);
    let max_force = after
        .gradients
        .iter()
        .map(|g| (g.x * g.x + g.y * g.y + g.z * g.z).sqrt())
        .fold(0.0, f64::max);
    std::fs::write(
        &args[3],
        serde_json::to_string(&serde_json::json!({
            "coordinates": minimised.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>()
        }))
        .unwrap(),
    )
    .expect("write coordinates");
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "snapshot": args[1],
            "atoms": system.atom_count(),
            "cmapTerms": system.cmaps().len(),
            "virtualSites": system.virtual_sites().len(),
            "cutoffAngstrom": cutoff,
            "iterations": outcome.iterations,
            "evaluations": objective.evaluations,
            "converged": outcome.converged,
            "seconds": started.elapsed().as_secs_f64(),
            "energyBefore": before,
            "totalBefore": before.total(),
            "energyAfter": after.components,
            "totalAfter": after.components.total(),
            "maxForceAfter": max_force,
            "lastProgressRmsMaxGradient": last_progress,
        }))
        .unwrap()
    );
}
