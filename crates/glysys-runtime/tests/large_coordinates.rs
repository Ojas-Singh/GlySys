//! A box far from the origin on the GPU. f32 holds a coordinate x to about
//! 2^-24 |x|: above 256 A that is 1.5e-5 A per coordinate, and the distance
//! of two atoms is uncertain by up to 5e-5 A, more than the 2e-5 relative
//! tolerance the GPU constraint checks had. A 2.2M-atom box (8EM4, 256 x 294
//! x 300 A) stopped on its first steps: "GPU SETTLE position projection failed
//! its geometry check". The checks now allow for the rounding.
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};
use glysys_dynamics::{
    ConstraintModel, LangevinDiscretization, SimulationProtocol, SolventModel, Thermostat,
};
use glysys_runtime::{AdvanceRequest, BackendPreference, ExecutionOptions, SimulationSession};

/// The solvated dipeptide moved by 290 A along each axis (its box as it was):
/// every coordinate between about 290 and 320 A.
fn dipeptide_far_from_the_origin() -> ParameterizedSystem {
    let system = SystemBuilder::new(BuildOptions {
        add_water: true,
        add_ions: false,
        padding_angstrom: 9.0,
        ..Default::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("../../../tests/fixtures/dipeptide.pdb"))
    .unwrap();
    let mut snapshot: serde_json::Value =
        serde_json::from_str(&system.snapshot_json().unwrap()).unwrap();
    for atom in snapshot["system"]["atoms"].as_array_mut().unwrap() {
        for axis in ["x", "y", "z"] {
            let value = atom["position"][axis].as_f64().unwrap();
            atom["position"][axis] = serde_json::json!(value + 290.0);
        }
    }
    ParameterizedSystem::from_snapshot_json(&snapshot.to_string()).unwrap()
}

#[test]
#[ignore = "requires an operational native WebGPU adapter"]
fn rigid_water_far_from_the_origin_runs_on_the_gpu() {
    pollster::block_on(async {
        let system = dipeptide_far_from_the_origin();
        let smallest = system
            .coordinates()
            .iter()
            .map(|p| p.x.min(p.y).min(p.z))
            .fold(f64::INFINITY, f64::min);
        assert!(smallest > 256.0, "{smallest}");
        let protocol = SimulationProtocol {
            solvent: SolventModel::Explicit,
            constraints: ConstraintModel::Settle,
            thermostat: Thermostat::Langevin,
            langevin_discretization: LangevinDiscretization::LfMiddle,
            timestep_fs: 2.0,
            equilibration_steps: 0,
            production_steps: 200,
            minimization_iterations: 50,
            save_every: 50,
            seed: 7,
            cutoff_angstrom: Some(8.0),
            rf_dielectric: Some(78.5),
            ..Default::default()
        };
        let mut session = SimulationSession::new(
            system,
            protocol,
            ExecutionOptions {
                backend: BackendPreference::Gpu,
                max_submission_steps: 50,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(session.diagnostics().actual_backend, "GPU");
        while session.state().step < 200 {
            session
                .advance(AdvanceRequest {
                    steps: 50,
                    ..Default::default()
                })
                .await
                .unwrap_or_else(|error| panic!("step {}: {error:?}", session.state().step));
        }
        assert_eq!(session.state().step, 200);
    });
}
