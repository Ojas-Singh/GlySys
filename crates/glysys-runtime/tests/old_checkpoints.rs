//! Checkpoints written before the box-contact report fields and hydrogen mass
//! repartitioning existed still resume.
//!
//! The dynamics checkpoints hash the `Debug` text of the system they belong
//! to; options and report fields added since leave that text as it was while
//! they hold the value every earlier build had. The fixtures in
//! `tests/fixtures/checkpoints-17913a2` were written by `glysysbuilder` and
//! `glysys-md` built from origin/main 17913a2:
//!
//! ```text
//! glysysbuilder prepare tests/fixtures/dipeptide.pdb -o water-box --padding 4 --salt 0 --offline
//! glysysbuilder prepare tests/fixtures/dipeptide.pdb -o dry --no-water --offline
//! glysys-md run --input water-box --output baoab --backend cpu --threads 2 --protocol baoab.json --steps 20
//! glysys-md run --input water-box --output leapfrog --backend cpu --threads 2 --protocol leapfrog.json
//! glysys-md run --input dry --output implicit --backend cpu --threads 2 --steps 20 \
//!     --minimization-iterations 20 --seed 13
//! ```
//!
//! (`baoab.json`: explicit BAOAB Langevin NVT, reaction field 5 Å, 2 fs;
//! `leapfrog.json`: Nose-Hoover per group with Parrinello-Rahman, 20 steps
//! NVT and 20 NPT, reaction field 5 Å, dispersion correction.) The snapshots
//! are the two `system.snapshot.json` files and the checkpoints the runs'
//! `step-zero-reference-checkpoint.json`.
use glysys::ParameterizedSystem;
use glysys_runtime::{
    AdvanceRequest, BackendPreference, ExecutionOptions, RuntimeCheckpoint, SimulationSession,
};

fn fixture(name: &str) -> String {
    let path = format!(
        "{}/tests/fixtures/checkpoints-17913a2/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

fn resume_to_the_end(snapshot: &str, name: &str) {
    let system = ParameterizedSystem::from_snapshot_json(&fixture(snapshot)).unwrap();
    let checkpoint = RuntimeCheckpoint::decode(&fixture(name)).unwrap();
    let total = checkpoint.state.protocol.total_steps();
    assert_eq!(checkpoint.state.step, 0);
    pollster::block_on(async {
        let mut session = SimulationSession::from_checkpoint(
            system,
            checkpoint,
            ExecutionOptions {
                backend: BackendPreference::Cpu,
                ..Default::default()
            },
        )
        .await
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        while session.current_step() < total {
            session
                .advance(AdvanceRequest {
                    steps: total - session.current_step(),
                    ..Default::default()
                })
                .await
                .unwrap();
        }
        assert_eq!(session.state().step, total);
        let resumed = session.checkpoint().unwrap();
        assert_eq!(resumed.state.step, total);
    });
}

#[test]
fn explicit_baoab_checkpoint_of_an_earlier_build_resumes() {
    resume_to_the_end("water-box.snapshot.json", "baoab.checkpoint.json");
}

#[test]
fn leapfrog_checkpoint_of_an_earlier_build_resumes() {
    resume_to_the_end("water-box.snapshot.json", "leapfrog.checkpoint.json");
}

#[test]
fn implicit_checkpoint_of_an_earlier_build_resumes() {
    resume_to_the_end("dry.snapshot.json", "implicit.checkpoint.json");
}
