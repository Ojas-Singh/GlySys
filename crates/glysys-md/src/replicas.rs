//! `--replicas N` as batches of replicas on one GPU evaluator
//! (docs/batched-replicas.md): every dispatch covers all replicas of a
//! batch. Each replica keeps its own directory, files and checkpoints, as a
//! single run has them, so any replica can be resumed alone; a replica that
//! fails stops alone and the others run on.
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use glysys::ParameterizedSystem;
use glysys_dynamics::SimulationProtocol;
use glysys_gpu::GpuContext;
use glysys_runtime::{AdvanceRequest, ExecutionOptions, ReplicaBatchSession, RuntimeCheckpoint};

use crate::output::RunOutput;
use crate::{
    NATIVE_GPU_EXPLICIT_BATCH_STEPS, RunTimes, TrajectoryArgs, note_light_water, replica_directory,
    scheduled_advance_limit, write_metadata,
};

/// The device the batches share, and the replicas of each batch: as many as
/// the device takes in one evaluator.
fn batches(
    options: &ExecutionOptions,
    system: &ParameterizedSystem,
    protocol: &SimulationProtocol,
    replicas: usize,
) -> Result<(GpuContext, Vec<Range<usize>>)> {
    let context = pollster::block_on(GpuContext::new(
        options.context_options("GlySys replica batch"),
    ))
    .map_err(|e| anyhow::anyhow!("GPU for the replica batch: {e}"))?;
    let most = ReplicaBatchSession::max_replicas(&context, system, protocol, options)
        .map_err(|e| anyhow::anyhow!(e.to_string()))? as usize;
    if most == 0 {
        bail!("the GPU's buffer limits take no replica of this system");
    }
    let count = replicas.div_ceil(most);
    // equal shares, so no batch is a small remainder
    let size = replicas.div_ceil(count);
    let ranges: Vec<Range<usize>> = (0..count)
        .map(|batch| batch * size..((batch + 1) * size).min(replicas))
        .collect();
    eprintln!(
        "replicas: {replicas} batched on one GPU ({} evaluator{} of {}; the device takes {most} per evaluator)",
        ranges.len(),
        if ranges.len() == 1 { "" } else { "s" },
        ranges
            .iter()
            .map(|range| range.len().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok((context, ranges))
}

/// How one replica's run ended.
struct Ended {
    replica: usize,
    simulated_ns: f64,
    stopped: Option<String>,
}

/// Advance a batch to the end of its protocol, writing each replica's files.
#[allow(clippy::too_many_arguments)]
fn drive(
    mut batch: ReplicaBatchSession,
    first_replica: usize,
    output: &Path,
    threads: usize,
    started: Instant,
    observables_every: Option<usize>,
    trajectory: TrajectoryArgs,
    replicas: usize,
    batch_count: usize,
) -> Result<Vec<Ended>> {
    let system = batch.system().clone();
    let protocol = batch.state(0).protocol.clone();
    let count = batch.replica_count();
    let directories: Vec<PathBuf> = (first_replica..first_replica + count)
        .map(|replica| replica_directory(output, replica))
        .collect();
    let mut outputs = (0..count)
        .map(|r| {
            RunOutput::open(
                &directories[r],
                &system,
                &protocol,
                trajectory,
                observables_every,
                batch.checkpoint(r),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let checkpoint_interval = outputs[0].checkpoint_interval;
    let starting_step = batch.current_step();
    let simulation_started = Instant::now();
    let mut last_progress = simulation_started;
    let atoms = system.atom_count();
    let mut reported = vec![false; count];
    while batch.current_step() < protocol.total_steps()
        && (0..count).any(|r| batch.stopped(r).is_none())
    {
        let current_step = batch.current_step();
        let requested = scheduled_advance_limit(
            &protocol,
            current_step,
            NATIVE_GPU_EXPLICIT_BATCH_STEPS,
            checkpoint_interval,
            observables_every,
        );
        let results = pollster::block_on(batch.advance(AdvanceRequest {
            steps: requested,
            include_checkpoint: false,
            max_frames: None,
        }))
        .map_err(|e| {
            anyhow::anyhow!(
                "replicas {}-{}: {e}",
                first_replica + 1,
                first_replica + count
            )
        })?;
        let mut checkpointed = false;
        for (r, result) in results.into_iter().enumerate() {
            let result = match result {
                Ok(result) => result,
                Err(error) => {
                    if !std::mem::replace(&mut reported[r], true) {
                        eprintln!("replica {}: {}", first_replica + r + 1, error.message);
                    }
                    continue;
                }
            };
            let completed_step = result.chunk.last_step;
            let out = &mut outputs[r];
            out.write_frames(&result.chunk.frames)?;
            let diagnostics = batch.diagnostics(r);
            out.observe(
                &protocol,
                current_step,
                completed_step,
                || {
                    let state = batch.state(r);
                    let kinetic = batch.reported_kinetic_energy(r);
                    let dof = if state.degrees_of_freedom == 0 {
                        3 * atoms
                    } else {
                        state.degrees_of_freedom
                    };
                    (
                        state.potential_energy,
                        kinetic,
                        glysys_dynamics::explicit::kinetic_temperature(kinetic, dof),
                    )
                },
                &diagnostics.actual_backend,
                diagnostics.fallback_reason.as_ref(),
            )?;
            checkpointed |=
                out.checkpoint_if_due(&protocol, current_step, completed_step, || {
                    Ok(batch.checkpoint(r))
                })?;
        }
        if checkpointed || last_progress.elapsed() >= std::time::Duration::from_secs(1) {
            let running = (0..count).filter(|&r| batch.stopped(r).is_none()).count();
            eprintln!(
                "step={}/{} replicas={}-{} running={running} backend=GPU (batched) threads={threads}",
                batch.current_step(),
                protocol.total_steps(),
                first_replica + 1,
                first_replica + count,
            );
            last_progress = Instant::now();
        }
    }
    let simulation_seconds = simulation_started.elapsed().as_secs_f64();
    let mut ended = Vec::with_capacity(count);
    for (r, out) in outputs.iter().enumerate() {
        let state = batch.state(r);
        let simulation_ns =
            (state.step - starting_step) as f64 * state.protocol.timestep_fs * 1.0e-6;
        let stopped = batch.stopped(r).map(|error| error.message.clone());
        write_metadata(
            &directories[r],
            threads,
            state,
            batch.diagnostics(r),
            RunTimes {
                started,
                simulation_seconds,
                simulation_ns,
                setup_and_minimization_seconds: (simulation_started
                    .duration_since(started)
                    .as_secs_f64()
                    - out.initial_file_output_seconds)
                    .max(0.0),
                file_output_seconds: out.file_output_seconds,
            },
            observables_every,
            out.checkpoint_write_count,
            Some(serde_json::json!({
                "replica": first_replica + r + 1,
                "replicas": replicas,
                "replicaExecution": "batched",
                "batchReplicas": count,
                "batches": batch_count,
                "stopped": stopped,
            })),
        )?;
        ended.push(Ended {
            replica: first_replica + r + 1,
            simulated_ns: simulation_ns,
            stopped,
        });
    }
    Ok(ended)
}

/// Run every batch on its own host thread (their dispatches go to one
/// device queue), then report the replicas that stopped.
#[allow(clippy::too_many_arguments)]
fn run_batches(
    ranges: &[Range<usize>],
    make: impl Fn(Range<usize>) -> Result<ReplicaBatchSession> + Sync,
    output: &Path,
    threads: usize,
    started: Instant,
    observables_every: Option<usize>,
    trajectory: TrajectoryArgs,
    replicas: usize,
) -> Result<()> {
    let results: Vec<Result<Vec<Ended>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .cloned()
            .map(|range| {
                let make = &make;
                scope.spawn(move || {
                    let first = range.start;
                    let batch = make(range)?;
                    if first == 0 {
                        note_light_water(batch.system(), &batch.state(0).protocol);
                    }
                    drive(
                        batch,
                        first,
                        output,
                        threads,
                        started,
                        observables_every,
                        trajectory,
                        replicas,
                        ranges.len(),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("replica batch thread panicked")))
            })
            .collect()
    });
    let wall = started.elapsed().as_secs_f64();
    let mut ended = Vec::new();
    for result in results {
        ended.extend(result?);
    }
    let simulated: f64 = ended.iter().map(|e| e.simulated_ns).sum();
    eprintln!(
        "replicas: {simulated:.3} ns simulated in {wall:.1} s of wall time ({:.1} ns/day in aggregate, wall clock, setup included)",
        simulated / wall.max(f64::MIN_POSITIVE) * 86400.0
    );
    let stopped: Vec<String> = ended
        .iter()
        .filter_map(|e| {
            e.stopped
                .as_ref()
                .map(|reason| format!("{}: {reason}", e.replica))
        })
        .collect();
    if !stopped.is_empty() {
        bail!(
            "{} of {replicas} replicas stopped (the others ran to the end):\n{}",
            stopped.len(),
            stopped.join("\n")
        );
    }
    Ok(())
}

/// `run --replicas N` on one GPU evaluator per batch.
#[allow(clippy::too_many_arguments)]
pub fn run_batched(
    output: &Path,
    replicas: usize,
    system: ParameterizedSystem,
    protocol: SimulationProtocol,
    options: ExecutionOptions,
    threads: usize,
    observables_every: Option<usize>,
    trajectory: TrajectoryArgs,
) -> Result<()> {
    let started = Instant::now();
    let (context, ranges) = batches(&options, &system, &protocol, replicas)?;
    let make = |range: Range<usize>| {
        let protocols = range
            .map(|replica| SimulationProtocol {
                seed: protocol.seed.wrapping_add(replica as u64),
                ..protocol.clone()
            })
            .collect();
        pollster::block_on(ReplicaBatchSession::new(
            system.clone(),
            protocols,
            options.clone(),
            Some(context.clone()),
        ))
        .map_err(|e| anyhow::anyhow!(e.to_string()))
    };
    run_batches(
        &ranges,
        make,
        output,
        threads,
        started,
        observables_every,
        trajectory,
        replicas,
    )
}

/// The checkpoints of `replicas` replica directories of `output`.
pub fn replica_checkpoints(output: &Path, replicas: usize) -> Result<Vec<RuntimeCheckpoint>> {
    (0..replicas)
        .map(|replica| {
            let path = replica_directory(output, replica).join("checkpoint.json");
            let json = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            RuntimeCheckpoint::decode(&json).map_err(|e| anyhow::anyhow!(e.to_string()))
        })
        .collect()
}

/// `resume --replicas N`: the replicas of `output` from their checkpoints,
/// batched (they must be at one step).
pub fn resume_batched(
    output: &Path,
    checkpoints: Vec<RuntimeCheckpoint>,
    system: ParameterizedSystem,
    options: ExecutionOptions,
    threads: usize,
    observables_every: Option<usize>,
    trajectory: TrajectoryArgs,
) -> Result<()> {
    let started = Instant::now();
    let replicas = checkpoints.len();
    let protocol = checkpoints[0].state.protocol.clone();
    let (context, ranges) = batches(&options, &system, &protocol, replicas)?;
    let make = |range: Range<usize>| {
        pollster::block_on(ReplicaBatchSession::from_checkpoints(
            system.clone(),
            checkpoints[range].to_vec(),
            options.clone(),
            Some(context.clone()),
        ))
        .map_err(|e| anyhow::anyhow!(e.to_string()))
    };
    run_batches(
        &ranges,
        make,
        output,
        threads,
        started,
        observables_every,
        trajectory,
        replicas,
    )
}

/// Copies of one starting state for a benchmark: replica r > 0 has every
/// molecule's velocities scaled by its own factor 1 + 0.01 u (u uniform in
/// [-1, 1), seeded by r), which keeps rigid constraints satisfied, so the
/// replicas' trajectories and pair-list rebuilds decorrelate in the warmup.
pub fn benchmark_copies(
    system: &ParameterizedSystem,
    canonical: &RuntimeCheckpoint,
    replicas: usize,
) -> Vec<RuntimeCheckpoint> {
    let molecules = glysys_energy::pbc::molecules(system);
    (0..replicas)
        .map(|replica| {
            let mut copy = canonical.clone();
            if replica > 0 {
                let mut state = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(replica as u64 + 1);
                for molecule in &molecules {
                    // xorshift64*
                    state ^= state >> 12;
                    state ^= state << 25;
                    state ^= state >> 27;
                    let u = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64
                        / (1u64 << 52) as f64
                        - 1.0;
                    let factor = 1.0 + 0.01 * u;
                    for &atom in molecule {
                        let v = &mut copy.state.velocities[atom];
                        v.x *= factor;
                        v.y *= factor;
                        v.z *= factor;
                    }
                }
            }
            copy
        })
        .collect()
}

/// `benchmark --replicas N` on batched evaluators: the replicas advance
/// together through the warmup, then through the timed window (or step
/// count); the aggregate is the simulated time of all replicas over the
/// wall time of the window.
pub fn benchmark_batched(
    system: &ParameterizedSystem,
    copies: Vec<RuntimeCheckpoint>,
    options: ExecutionOptions,
    warmup_steps: usize,
    window: Option<std::time::Duration>,
    fixed_steps: usize,
) -> Result<serde_json::Value> {
    let replicas = copies.len();
    let protocol = copies[0].state.protocol.clone();
    let (context, ranges) = batches(&options, system, &protocol, replicas)?;
    let restore_started = Instant::now();
    let mut sessions = ranges
        .iter()
        .map(|range| {
            pollster::block_on(ReplicaBatchSession::from_checkpoints(
                system.clone(),
                copies[range.clone()].to_vec(),
                options.clone(),
                Some(context.clone()),
            ))
            .map_err(|e| anyhow::anyhow!(e.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    let restore_seconds = restore_started.elapsed().as_secs_f64();
    let advance = |batch: &mut ReplicaBatchSession, steps: usize| -> Result<usize> {
        let mut done = 0;
        while done < steps {
            let before = batch.current_step();
            let count = (steps - done).min(NATIVE_GPU_EXPLICIT_BATCH_STEPS);
            let results = pollster::block_on(batch.advance(AdvanceRequest {
                steps: count,
                include_checkpoint: false,
                max_frames: Some(0),
            }))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            if let Some(Err(error)) = results.into_iter().find(Result::is_err) {
                bail!("{}", error.message);
            }
            let advanced = batch.current_step() - before;
            if advanced == 0 {
                bail!("benchmark batch made no progress at step {before}");
            }
            done += advanced;
        }
        Ok(done)
    };
    // Batches run one after another within each advance: their dispatches
    // share one queue either way.
    for batch in &mut sessions {
        advance(batch, warmup_steps)?;
    }
    let start = Instant::now();
    let mut steps = 0usize;
    match window {
        Some(window) => {
            while start.elapsed() < window {
                let chunk = NATIVE_GPU_EXPLICIT_BATCH_STEPS.min(500);
                for batch in &mut sessions {
                    advance(batch, chunk)?;
                }
                steps += chunk;
            }
        }
        None => {
            for batch in &mut sessions {
                advance(batch, fixed_steps)?;
            }
            steps = fixed_steps;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let simulated_ps = (steps * replicas) as f64 * protocol.timestep_fs * 0.001;
    let replica_records: Vec<serde_json::Value> = sessions
        .iter()
        .zip(&ranges)
        .flat_map(|(batch, range)| {
            range.clone().enumerate().map(move |(r, replica)| {
                serde_json::json!({
                    "replica": replica + 1,
                    "batchReplicas": range.len(),
                    "backend": batch.diagnostics(r).actual_backend,
                    "steps": steps,
                    "neighborRebuildCount": batch.diagnostics(r).neighbor_rebuild_count,
                    "densityGMl": glysys_dynamics::explicit::density_g_ml(
                        batch.system().atoms().iter().map(|atom| atom.mass()).sum(),
                        batch.state(r).box_angstrom.iter().product(),
                    ),
                })
            })
        })
        .collect();
    Ok(serde_json::json!({
        "replicas": replicas,
        "replicaExecution": "batched: one GPU evaluator per batch, every dispatch covering all replicas of its batch",
        "batches": ranges.iter().map(|range| range.len()).collect::<Vec<_>>(),
        "warmupSteps": warmup_steps,
        "steps": steps,
        "seconds": seconds,
        "restoreSeconds": restore_seconds,
        "replicaRecords": replica_records,
        "aggregateNsPerDay": simulated_ps / 1000.0 / seconds.max(f64::MIN_POSITIVE) * 86400.0,
        "perReplicaNsPerDay": simulated_ps / replicas as f64 / 1000.0 / seconds.max(f64::MIN_POSITIVE) * 86400.0,
        "diagnostics": sessions[0].diagnostics(0),
    }))
}
