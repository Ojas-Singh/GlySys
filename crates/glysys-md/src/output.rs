//! The files of one run directory (trajectory, scalar observables, restart
//! checkpoints), for a single session or for one replica of a batch.
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use glysys::ParameterizedSystem;
use glysys_dynamics::{SimulationProtocol, TrajectoryFrame};
use glysys_runtime::RuntimeCheckpoint;

use crate::TrajectoryArgs;
use crate::trajectory::{TrajectoryAtoms, TrajectoryWriter};

pub struct RunOutput {
    directory: PathBuf,
    trajectory: TrajectoryWriter,
    observables: Option<BufWriter<File>>,
    observables_every: Option<usize>,
    /// Steps between restart checkpoints.
    pub checkpoint_interval: usize,
    pub checkpoint_write_count: u64,
    pub file_output_seconds: f64,
    /// Output time spent before the first step (the starting checkpoints).
    pub initial_file_output_seconds: f64,
}

pub fn write_checkpoint(output: &Path, checkpoint: &RuntimeCheckpoint) -> Result<()> {
    let temporary = output.join("checkpoint.json.tmp");
    fs::write(&temporary, serde_json::to_vec(checkpoint)?)?;
    fs::rename(temporary, output.join("checkpoint.json"))?;
    Ok(())
}

pub fn checkpoint_due_at(
    protocol: &SimulationProtocol,
    completed_step: usize,
    interval: usize,
) -> bool {
    completed_step > 0
        && (completed_step.is_multiple_of(interval.max(1))
            || protocol.is_stage_boundary(completed_step)
            || completed_step == protocol.total_steps())
}

impl RunOutput {
    /// Open (or continue) the run directory and write the starting
    /// checkpoint; at step zero also the step-zero reference checkpoint.
    pub fn open(
        directory: &Path,
        system: &ParameterizedSystem,
        protocol: &SimulationProtocol,
        trajectory: TrajectoryArgs,
        observables_every: Option<usize>,
        mut initial_checkpoint: RuntimeCheckpoint,
    ) -> Result<Self> {
        if observables_every == Some(0) {
            bail!("--observables-every must be positive");
        }
        fs::create_dir_all(directory)?;
        if trajectory.atoms == TrajectoryAtoms::Solute && !directory.join("solute").exists() {
            // The dry solute with its parameters: what a GROMACS workflow gets
            // by stripping the solvent from its topology afterwards.
            system
                .solute()
                .write_bundle(directory.join("solute"))
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        }
        let checkpoint_ps = trajectory.checkpoint_ps;
        let writer = TrajectoryWriter::open(
            directory,
            system,
            trajectory.format,
            trajectory.atoms,
            protocol.save_every,
            protocol.timestep_fs * 0.001,
        )?;
        let observables = observables_every
            .map(|_| {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(directory.join("observables.jsonl"))
                    .map(BufWriter::new)
                    .with_context(|| "opening observables.jsonl")
            })
            .transpose()?;
        let mut checkpoint_write_count = 0u64;
        let initial_file_output = Instant::now();
        if initial_checkpoint.state.step == 0 {
            // The live checkpoint is replaced periodically for restart. Preserve
            // the minimized step-zero state separately for reproducible external
            // references (for example, an independent OpenMM trajectory).
            checkpoint_write_count += 1;
            initial_checkpoint.diagnostics.checkpoint_write_count = checkpoint_write_count;
            fs::write(
                directory.join("step-zero-reference-checkpoint.json"),
                serde_json::to_vec(&initial_checkpoint)?,
            )?;
        }
        checkpoint_write_count += 1;
        initial_checkpoint.diagnostics.checkpoint_write_count = checkpoint_write_count;
        write_checkpoint(directory, &initial_checkpoint)?;
        let initial_file_output_seconds = initial_file_output.elapsed().as_secs_f64();
        // Keep restart I/O off the per-100-step submission cadence. Five
        // simulated picoseconds (the default) bounds recovery loss while avoiding
        // thousands of multi-megabyte checkpoint rewrites in a nanosecond
        // qualification run.
        if !(checkpoint_ps.is_finite() && checkpoint_ps > 0.) {
            bail!("--checkpoint-ps must be positive");
        }
        let checkpoint_interval =
            ((checkpoint_ps / (protocol.timestep_fs * 0.001)).round() as usize).max(1);
        Ok(Self {
            directory: directory.to_path_buf(),
            trajectory: writer,
            observables,
            observables_every,
            checkpoint_interval,
            checkpoint_write_count,
            file_output_seconds: initial_file_output_seconds,
            initial_file_output_seconds,
        })
    }

    pub fn write_frames(&mut self, frames: &[TrajectoryFrame]) -> Result<()> {
        let started = Instant::now();
        for frame in frames {
            self.trajectory.write(frame)?;
        }
        if !frames.is_empty() {
            self.trajectory.flush()?;
        }
        self.file_output_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }

    /// Write an observables line when the advance from `current_step` ended
    /// on an observation step. `observation` gives the potential energy,
    /// kinetic energy and temperature.
    pub fn observe(
        &mut self,
        protocol: &SimulationProtocol,
        current_step: usize,
        completed_step: usize,
        observation: impl FnOnce() -> (f64, f64, f64),
        backend: &str,
        fallback_reason: Option<&String>,
    ) -> Result<()> {
        let due = self.observables_every.is_some_and(|interval| {
            completed_step > current_step
                && (completed_step.is_multiple_of(interval)
                    || completed_step == protocol.total_steps())
        });
        if !due {
            return Ok(());
        }
        let (potential, kinetic, temperature) = observation();
        let sample = serde_json::json!({
            "step": completed_step,
            "timePs": completed_step as f64 * protocol.timestep_fs * 0.001,
            "segment": protocol.stage_info(completed_step).1,
            "potentialEnergyKcalMol": potential,
            "kineticEnergyKcalMol": kinetic,
            "temperatureK": temperature,
            "backend": backend,
            "fallbackReason": fallback_reason,
        });
        if let Some(writer) = self.observables.as_mut() {
            let started = Instant::now();
            serde_json::to_writer(&mut *writer, &sample)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
            self.file_output_seconds += started.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// Write the restart checkpoint when the advance from `current_step`
    /// ended on a checkpoint step; returns whether it did.
    pub fn checkpoint_if_due(
        &mut self,
        protocol: &SimulationProtocol,
        current_step: usize,
        completed_step: usize,
        checkpoint: impl FnOnce() -> Result<RuntimeCheckpoint>,
    ) -> Result<bool> {
        let due = completed_step > current_step
            && checkpoint_due_at(protocol, completed_step, self.checkpoint_interval);
        if due {
            let mut checkpoint = checkpoint()?;
            self.checkpoint_write_count += 1;
            checkpoint.diagnostics.checkpoint_write_count = self.checkpoint_write_count;
            let started = Instant::now();
            write_checkpoint(&self.directory, &checkpoint)?;
            self.file_output_seconds += started.elapsed().as_secs_f64();
        }
        Ok(due)
    }
}
