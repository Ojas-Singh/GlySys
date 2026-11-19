//! The browser laboratory's preparation minimiser (pre-relaxation, then
//! L-BFGS for 200 iterations) on a freshly solvated alanine dipeptide, scored
//! by the CPU evaluator and by the GPU evaluator as the browser scores it
//! (reaction field, skin 1.5 A, default tile kernel), for several paddings.
//! Like the browser's preparation session, the GPU run continues on the CPU
//! after an evaluation the device flags. Both final structures are re-scored
//! on the CPU.
//!
//! usage: preparation_minimisation_check [CUTOFF] [PADDING...]
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder, Vec3};
use glysys_dynamics::minimization::{CpuMinimizationEvaluator, PreparationMinimizer};
use glysys_dynamics::{ConstraintModel, Ensemble, SimulationProtocol, SolventModel};
use glysys_energy::pbc::NonbondedElectrostatics;
use glysys_gpu::pbc::{PbcPacking, ResidentPbc};
use glysys_gpu::{GpuContext, GpuContextOptions};

fn to_vec3(flat: &[f64]) -> Vec<Vec3> {
    flat.as_chunks::<3>()
        .0
        .iter()
        .map(|p| Vec3 {
            x: p[0],
            y: p[1],
            z: p[2],
        })
        .collect()
}

/// Energy at the start, CPU energy of the result, and the evaluations.
async fn minimise(
    system: &ParameterizedSystem,
    protocol: &SimulationProtocol,
    context: Option<&GpuContext>,
) -> Result<(f64, f64, usize), String> {
    let cutoff = protocol.cutoff_angstrom.unwrap();
    let flat: Vec<f64> = system
        .coordinates()
        .iter()
        .flat_map(|p| [p.x, p.y, p.z])
        .collect();
    let mut optimizer = PreparationMinimizer::new(&flat, 200, true).map_err(|e| e.to_string())?;
    let mut cpu = CpuMinimizationEvaluator::new(system, protocol).map_err(|e| e.to_string())?;
    let mut gpu = match context {
        Some(context) => {
            let packing = PbcPacking::new(system, cutoff, 1.5).map_err(|e| e.to_string())?;
            let backend = NonbondedElectrostatics::ReactionField {
                cutoff_angstrom: cutoff,
                solvent_dielectric: 78.5,
            };
            let capacity = (system.atom_count() * 256).max(4096) as u32;
            Some(
                ResidentPbc::with_context(context, &packing, &backend, capacity)
                    .await
                    .map_err(|e| e.to_string())?,
            )
        }
        None => None,
    };
    let b = system.box_angstrom().map(|v| v as f32);
    let (mut first, mut evaluations) = (None, 0);
    while let Some(point) = optimizer.request().map(<[f64]>::to_vec) {
        let mut scored = None;
        if let Some(device) = &gpu {
            if evaluations > 0 {
                device.set_flat_coordinates_f64_reusing_neighbors(&point, b, true);
            } else {
                device.set_flat_coordinates_f64(&point, b, true);
            }
            let e = device
                .energy_and_forces(true)
                .await
                .map_err(|e| e.to_string())?;
            if e.neighbor_overflow {
                let status = device.dynamics_status().await.map_err(|e| e.to_string())?;
                println!(
                    "  evaluation {}: GPU flagged ({}); CPU from here",
                    evaluations + 1,
                    status.unwrap_or_default()
                );
            } else {
                scored = Some((
                    e.lj + e.rf + e.bonds + e.angles + e.proper_torsions + e.improper_torsions,
                    e.gradients
                        .ok_or("no gradient")?
                        .iter()
                        .flat_map(|g| [g[0] as f64, g[1] as f64, g[2] as f64])
                        .collect::<Vec<_>>(),
                ));
            }
        }
        let (value, gradient) = match scored {
            Some(scored) => scored,
            None => {
                gpu = None;
                let (value, gradient) =
                    cpu.evaluate(&to_vec3(&point)).map_err(|e| e.to_string())?;
                (
                    value,
                    gradient.iter().flat_map(|g| [g.x, g.y, g.z]).collect(),
                )
            }
        };
        first.get_or_insert(value);
        evaluations += 1;
        optimizer
            .submit(value, gradient)
            .map_err(|e| e.to_string())?;
    }
    let outcome = to_vec3(&optimizer.outcome().ok_or("no outcome")?);
    let (last, _) = cpu.evaluate(&outcome).map_err(|e| e.to_string())?;
    Ok((first.unwrap_or(f64::NAN), last, evaluations))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cutoff: f64 = args.get(1).map_or(9.0, |v| v.parse().unwrap());
    let paddings: Vec<f64> = if args.len() > 2 {
        args[2..].iter().map(|v| v.parse().unwrap()).collect()
    } else {
        vec![7.0, 8.0, 9.0, 10.0, 12.0]
    };
    pollster::block_on(async {
        let context = GpuContext::new(GpuContextOptions::default()).await.unwrap();
        println!("adapter {}", context.adapter_info().name);
        for padding in paddings {
            let system = SystemBuilder::new(BuildOptions {
                add_water: true,
                add_ions: false,
                padding_angstrom: padding,
                ..Default::default()
            })
            .unwrap()
            .prepare_pdb_str(include_str!("../../../tests/fixtures/dipeptide.pdb"))
            .unwrap();
            let b = system.box_angstrom();
            let protocol = SimulationProtocol {
                solvent: SolventModel::Explicit,
                constraints: ConstraintModel::Settle,
                timestep_fs: 2.0,
                cutoff_angstrom: Some(cutoff),
                rf_dielectric: Some(78.5),
                minimization_iterations: 200,
                equilibration_ensemble: Ensemble::Nvt,
                production_ensemble: Ensemble::Nvt,
                ..Default::default()
            };
            println!(
                "padding {padding}: box {:.2} x {:.2} x {:.2} A, {} atoms, cutoff {cutoff}",
                b[0],
                b[1],
                b[2],
                system.atom_count()
            );
            for (label, context) in [("CPU", None), ("GPU", Some(&context))] {
                match minimise(&system, &protocol, context).await {
                    Ok((first, last, evaluations)) => println!(
                        "  {label}-scored: start {first:.1}, end {last:.1} kcal/mol (CPU re-score), {evaluations} evaluations"
                    ),
                    Err(error) => println!("  {label}-scored: refused ({error})"),
                }
            }
        }
    });
}
