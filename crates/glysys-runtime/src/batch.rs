//! Batched replicas (docs/batched-replicas.md): R replicas of one prepared
//! explicit-solvent system advanced together by one resident GPU evaluator,
//! every dispatch covering all of them.
//!
//! The replicas share the system, the protocol (apart from the seed) and the
//! step counter; each has its own host state, diagnostics and checkpoints in
//! the format of a single [`crate::SimulationSession`], so any replica can be
//! resumed alone. A replica whose device status word reports a failure stops
//! alone: its host state stays at its last good snapshot, it is reported as
//! stopped from then on, and its slot on the device, which can affect no
//! other replica, is no longer read.

use crate::{
    AdvanceRequest, AdvanceResult, BackendPreference, ExecutionDiagnostics, ExecutionOptions,
    GPU_NPT_DENSITY_HEADROOM, RuntimeCheckpoint, SessionError, SessionErrorKind, add_stage_timing,
    coupling_state, explicit_electrostatics, gpu_total, gpu_unsupported_reason, leapfrog_coupling,
    leapfrog_variables,
};
use crate::{CHECKPOINT_SCHEMA_VERSION, RUNTIME_SCHEMA_VERSION};
use glysys::ParameterizedSystem;
use glysys_dynamics::explicit::ExplicitSimulation;
use glysys_dynamics::{
    Ensemble, LangevinDiscretization, SimulationProtocol, SimulationState, SolventModel,
    TrajectoryChunk,
};
use glysys_gpu::GpuContext;
use glysys_gpu::pbc::{PbcPacking, ResidentPbc};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

/// Why a protocol cannot run as a batch of GPU replicas, or `None` when it
/// can: the explicit-solvent protocols the resident GPU engine runs with its
/// tiled pair kernel.
pub fn batch_unsupported_reason(
    protocol: &SimulationProtocol,
    options: &ExecutionOptions,
) -> Option<String> {
    if options.backend == BackendPreference::Cpu {
        Some("the CPU backend was requested".into())
    } else if protocol.solvent != SolventModel::Explicit {
        Some("only explicit-solvent protocols run as a GPU batch".into())
    } else if let Some(reason) = gpu_unsupported_reason(protocol) {
        Some(format!("this protocol does not run on the GPU: {reason}"))
    } else if options.explicit_gpu_tiled_nonbonded {
        Some("the cooperative fixed-row pair kernel has no batched form".into())
    } else {
        None
    }
}

/// R replicas of one system on one resident evaluator.
pub struct ReplicaBatchSession {
    system: ParameterizedSystem,
    replicas: Vec<ExplicitSimulation<'static>>,
    diagnostics: Vec<ExecutionDiagnostics>,
    /// Why a replica stopped, at which step.
    stopped: Vec<Option<SessionError>>,
    gpu: ResidentPbc,
    /// The step every running replica has reached.
    device_step: usize,
    options: ExecutionOptions,
}

fn invalid(message: impl Into<String>) -> SessionError {
    SessionError::new(SessionErrorKind::InvalidInput, message, false)
}

fn protocol_without_seed(protocol: &SimulationProtocol) -> Option<serde_json::Value> {
    serde_json::to_value(SimulationProtocol {
        seed: 0,
        ..protocol.clone()
    })
    .ok()
}

impl ReplicaBatchSession {
    /// The most replicas of this system and protocol one batch takes on the
    /// context's device (its buffer and binding limits); a larger request is
    /// run as several batches.
    pub fn max_replicas(
        context: &GpuContext,
        system: &ParameterizedSystem,
        protocol: &SimulationProtocol,
        options: &ExecutionOptions,
    ) -> Result<u32, SessionError> {
        let mut system = system.clone();
        glysys_dynamics::apply_mass_repartitioning(&mut system, protocol)?;
        let packing = packing(&system, protocol, options, system.box_angstrom())?;
        let electro = explicit_electrostatics(&system, protocol)?;
        ResidentPbc::max_batch_replicas(context.limits(), &packing, &electro)
            .map_err(SessionError::from_gpu)
    }

    /// Fresh replicas, one per protocol; the protocols differ only in their
    /// seed. The preparation minimisation runs once for all of them.
    pub async fn new(
        mut system: ParameterizedSystem,
        protocols: Vec<SimulationProtocol>,
        options: ExecutionOptions,
        shared_context: Option<GpuContext>,
    ) -> Result<Self, SessionError> {
        let first = protocols
            .first()
            .ok_or_else(|| invalid("a batch needs at least one replica"))?;
        first.validate_for_native()?;
        if let Some(reason) = batch_unsupported_reason(first, &options) {
            return Err(invalid(reason));
        }
        glysys_dynamics::apply_mass_repartitioning(&mut system, first)?;
        let simulations = ExplicitSimulation::new_replicas(&system, protocols)?
            .into_iter()
            .map(ExplicitSimulation::into_owned)
            .collect();
        Self::start(system, simulations, options, shared_context).await
    }

    /// Replicas restored from their checkpoints, which must be at one step
    /// with one protocol apart from the seed.
    pub async fn from_checkpoints(
        mut system: ParameterizedSystem,
        checkpoints: Vec<RuntimeCheckpoint>,
        options: ExecutionOptions,
        shared_context: Option<GpuContext>,
    ) -> Result<Self, SessionError> {
        if let Some(reason) = system.export_only_reason() {
            return Err(invalid(reason));
        }
        let first = checkpoints
            .first()
            .ok_or_else(|| invalid("a batch needs at least one replica"))?
            .state
            .clone();
        for checkpoint in &checkpoints {
            if checkpoint.schema_version != CHECKPOINT_SCHEMA_VERSION
                || checkpoint.runtime_schema_version != RUNTIME_SCHEMA_VERSION
            {
                return Err(invalid("checkpoint schema is not supported by runtime v2"));
            }
            if checkpoint.state.step != first.step
                || protocol_without_seed(&checkpoint.state.protocol)
                    != protocol_without_seed(&first.protocol)
            {
                return Err(invalid(
                    "the replicas of a batch must be at one step with one protocol apart from the seed",
                ));
            }
        }
        if let Some(reason) = batch_unsupported_reason(&first.protocol, &options) {
            return Err(invalid(reason));
        }
        glysys_dynamics::apply_mass_repartitioning(&mut system, &first.protocol)?;
        let simulations = checkpoints
            .into_iter()
            .map(|checkpoint| {
                ExplicitSimulation::restore(&system, checkpoint.state)
                    .map(ExplicitSimulation::into_owned)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::start(system, simulations, options, shared_context).await
    }

    /// Upload every replica's host state, evaluate its forces on the
    /// device, and take them (and the device's energies) into the host
    /// states, as a single GPU session does.
    async fn start(
        system: ParameterizedSystem,
        mut replicas: Vec<ExplicitSimulation<'static>>,
        options: ExecutionOptions,
        shared_context: Option<GpuContext>,
    ) -> Result<Self, SessionError> {
        let count = u32::try_from(replicas.len()).map_err(|_| invalid("too many replicas"))?;
        let protocol = replicas[0].state.protocol.clone();
        let leapfrog = protocol.uses_leapfrog();
        let packing = packing(&system, &protocol, &options, replicas[0].state.box_angstrom)?;
        let electro = explicit_electrostatics(&system, &protocol)?;
        let context = match shared_context {
            Some(context) => context,
            None => GpuContext::new(options.context_options("GlySys replica batch"))
                .await
                .map_err(SessionError::from_gpu)?,
        };
        let mut gpu = ResidentPbc::with_context_replicas(&context, &packing, &electro, count)
            .await
            .map_err(SessionError::from_gpu)?;
        if leapfrog {
            let coupling = leapfrog_coupling(&replicas[0], replicas[0].state.step)?;
            gpu.configure_leapfrog(coupling)
                .await
                .map_err(SessionError::from_gpu)?;
        } else {
            gpu.set_timestep((protocol.timestep_fs * 0.001) as f32)
                .map_err(SessionError::from_gpu)?;
        }
        for (replica, simulation) in (0u32..).zip(&replicas) {
            let state = &simulation.state;
            gpu.upload_replica(
                replica,
                &state.coordinates,
                state.box_angstrom.map(|v| v as f32),
                true,
            )
            .map_err(SessionError::from_gpu)?;
            match &state.resident_rng {
                Some(rng) => {
                    gpu.set_replica_velocities_with_rng(replica, &state.velocities, &rng.words)
                }
                None => gpu.set_replica_velocities(replica, &state.velocities),
            }
            .map_err(SessionError::from_gpu)?;
        }
        let energies = gpu
            .energy_and_forces_replicas(true)
            .await
            .map_err(SessionError::from_gpu)?;
        let statuses = gpu
            .dynamics_statuses()
            .await
            .map_err(SessionError::from_gpu)?;
        for (replica, ((simulation, energy), status)) in
            replicas.iter_mut().zip(&energies).zip(statuses).enumerate()
        {
            if let Some(status) = status {
                return Err(SessionError::new(
                    SessionErrorKind::Output,
                    format!("replica {}: {status}", replica + 1),
                    false,
                ));
            }
            let (energy, gradients, virial) = gpu_total(energy).map_err(|error| {
                SessionError::new(
                    error.kind,
                    format!("replica {}: {}", replica + 1, error.message),
                    false,
                )
            })?;
            let state = &simulation.state;
            let (coordinates, velocities, step) = (
                state.coordinates.clone(),
                state.velocities.clone(),
                state.step,
            );
            if leapfrog {
                let variables = leapfrog_variables(&simulation.state);
                gpu.set_replica_leapfrog_variables(replica as u32, &variables)
                    .map_err(SessionError::from_gpu)?;
                let groups = simulation
                    .coupling_plan()
                    .map_or(0, |plan| plan.groups.len());
                let box_angstrom = simulation.state.box_angstrom;
                let energy = energy + simulation.dispersion_energy();
                simulation.install_leapfrog_state(
                    coordinates,
                    velocities,
                    step,
                    energy,
                    gradients,
                    virial,
                    box_angstrom,
                    coupling_state(&variables, groups, step),
                )?;
            } else {
                simulation.install_evaluated_state(
                    coordinates,
                    velocities,
                    step,
                    energy,
                    gradients,
                    virial,
                )?;
            }
        }
        let mut diagnostics = ExecutionDiagnostics::gpu_dynamics(&options, &context, &protocol);
        diagnostics
            .selected_kernel_variants
            .push(format!("replica-batch:{count}"));
        Ok(Self {
            system,
            device_step: replicas[0].state.step,
            diagnostics: vec![diagnostics; replicas.len()],
            stopped: vec![None; replicas.len()],
            replicas,
            gpu,
            options,
        })
    }

    pub fn replica_count(&self) -> usize {
        self.replicas.len()
    }

    /// The system the replicas integrate, with the masses of the protocol's
    /// hydrogen mass repartitioning.
    pub fn system(&self) -> &ParameterizedSystem {
        &self.system
    }

    /// The step the running replicas have reached.
    pub fn current_step(&self) -> usize {
        self.device_step
    }

    /// A replica's host state: its last good snapshot.
    pub fn state(&self, replica: usize) -> &SimulationState {
        &self.replicas[replica].state
    }

    /// Kinetic energy of a replica's state as its frames report it.
    pub fn reported_kinetic_energy(&self, replica: usize) -> f64 {
        self.replicas[replica].reported_kinetic_energy()
    }

    pub fn diagnostics(&self, replica: usize) -> &ExecutionDiagnostics {
        &self.diagnostics[replica]
    }

    /// A replica's checkpoint, in the format of a single session.
    pub fn checkpoint(&self, replica: usize) -> RuntimeCheckpoint {
        RuntimeCheckpoint::from_state(
            self.replicas[replica].state.clone(),
            self.diagnostics[replica].clone(),
        )
    }

    /// Why a replica stopped, if it did.
    pub fn stopped(&self, replica: usize) -> Option<&SessionError> {
        self.stopped[replica].as_ref()
    }

    /// Steps of the next advance: the request, bounded by the submission
    /// limit and the end of the current protocol stage.
    fn step_count(&self, requested: usize) -> usize {
        let protocol = &self.replicas[0].state.protocol;
        let (stage_index, _, _, _, local_step) = protocol.stage_info(self.device_step);
        let stage = &protocol.execution_stages()[stage_index];
        requested
            .min(self.options.max_submission_steps.max(1))
            .min(stage.steps.saturating_sub(local_step))
    }

    /// Advance every running replica by the same steps. The outer error is
    /// the batch's (the device or the transfer); a replica that fails alone
    /// gets its own error, here and in every later advance.
    pub async fn advance(
        &mut self,
        request: AdvanceRequest,
    ) -> Result<Vec<Result<AdvanceResult, SessionError>>, SessionError> {
        if request.steps == 0 {
            return Err(invalid("advance steps must be positive"));
        }
        let first = self.device_step;
        let protocol = self.replicas[0].state.protocol.clone();
        let count = if first >= protocol.total_steps() {
            0
        } else {
            self.step_count(request.steps)
        };
        if count == 0 || self.stopped.iter().all(Option::is_some) {
            return Ok((0..self.replicas.len())
                .map(|replica| self.idle_result(replica, request.include_checkpoint))
                .collect());
        }
        let (_, _, ensemble, _, _) = protocol.stage_info(first);
        let integration_started = Instant::now();
        let gpu = &mut self.gpu;
        let boxes: Vec<[f32; 3]>;
        let variables = if protocol.uses_leapfrog() {
            gpu.set_leapfrog_ensemble(ensemble != Ensemble::Nve, ensemble == Ensemble::Npt)
                .map_err(SessionError::from_gpu)?;
            gpu.dynamics_steps_leapfrog(first as u64, count)
                .await
                .map_err(SessionError::from_gpu)?;
            let variables = gpu
                .read_leapfrog_variables_replicas()
                .await
                .map_err(SessionError::from_gpu)?;
            boxes = variables
                .iter()
                .map(|v| v.box_angstrom.map(|b| b as f32))
                .collect();
            Some(variables)
        } else {
            match ensemble {
                Ensemble::Nve => gpu.dynamics_steps(count).await,
                Ensemble::Nvt => match protocol.langevin_discretization {
                    LangevinDiscretization::Baoab => {
                        gpu.dynamics_steps_nvt(
                            count,
                            protocol.temperature_k as f32,
                            protocol.friction_per_ps as f32,
                        )
                        .await
                    }
                    LangevinDiscretization::LfMiddle => {
                        gpu.dynamics_steps_lf_middle(
                            count,
                            protocol.temperature_k as f32,
                            protocol.friction_per_ps as f32,
                        )
                        .await
                    }
                },
                Ensemble::Npt => Err(glysys_gpu::device::Error::Input(
                    "GPU NPT runs with the leap-frog integrator only",
                )),
            }
            .map_err(SessionError::from_gpu)?;
            boxes = self
                .replicas
                .iter()
                .map(|r| r.state.box_angstrom.map(|b| b as f32))
                .collect();
            None
        };
        let integration_ms = integration_started.elapsed().as_secs_f64() * 1000.0;
        let readback_started = Instant::now();
        let snapshots = gpu
            .read_dynamics_snapshots(&boxes)
            .await
            .map_err(SessionError::from_gpu)?;
        let readback_ms = readback_started.elapsed().as_secs_f64() * 1000.0;
        let timings = gpu.take_gpu_stage_timings_ms();
        let next_step = first + count;
        let atoms = self.system.atom_count() as u64;
        let mut results = Vec::with_capacity(self.replicas.len());
        for (replica, snapshot) in snapshots.into_iter().enumerate() {
            if self.stopped[replica].is_some() {
                results.push(self.idle_result(replica, false));
                continue;
            }
            let committed =
                snapshot
                    .map_err(SessionError::from_gpu)
                    .and_then(|(resident, energy)| {
                        let simulation = &mut self.replicas[replica];
                        let (potential, gradients, virial) = gpu_total(&energy)?;
                        let neighbor_rebuilds = resident.neighbor_rebuild_count;
                        if let Some(variables) = &variables {
                            let variables = &variables[replica];
                            let groups = simulation
                                .coupling_plan()
                                .map_or(0, |plan| plan.groups.len());
                            simulation.state.box_angstrom = variables.box_angstrom;
                            let potential = potential + simulation.dispersion_energy();
                            simulation.install_leapfrog_state(
                                resident.coordinates,
                                resident.velocities,
                                next_step,
                                potential,
                                gradients,
                                virial,
                                variables.box_angstrom,
                                coupling_state(variables, groups, next_step),
                            )?;
                        } else {
                            simulation.install_evaluated_state(
                                resident.coordinates,
                                resident.velocities,
                                next_step,
                                potential,
                                gradients,
                                virial,
                            )?;
                            if let Some(rng) = &mut simulation.state.resident_rng
                                && resident.rng_words.len() == rng.words.len()
                            {
                                rng.words.clone_from(&resident.rng_words);
                            }
                        }
                        Ok(neighbor_rebuilds)
                    });
            match committed {
                Ok(neighbor_rebuilds) => {
                    let diagnostics = &mut self.diagnostics[replica];
                    diagnostics.neighbor_rebuild_count = Some(neighbor_rebuilds);
                    // The device time and queue wait of the whole batch.
                    for (stage, milliseconds) in &timings {
                        add_stage_timing(diagnostics, &format!("batch.gpu.{stage}"), *milliseconds);
                    }
                    add_stage_timing(diagnostics, "batchIntegrationAndQueueWait", integration_ms);
                    add_stage_timing(diagnostics, "batchReadbackAndDecode", readback_ms);
                    diagnostics.submission_count = diagnostics.submission_count.saturating_add(
                        count.div_ceil(glysys_gpu::pbc::MAX_ENCODED_DYNAMICS_STEPS) as u64 + 1,
                    );
                    diagnostics.full_state_readback_count =
                        diagnostics.full_state_readback_count.saturating_add(1);
                    diagnostics.full_state_readback_bytes = diagnostics
                        .full_state_readback_bytes
                        .saturating_add(atoms * 80 + 44);
                    let simulation = &self.replicas[replica];
                    let protocol = &simulation.state.protocol;
                    let save = next_step.is_multiple_of(protocol.save_every)
                        || protocol.is_stage_boundary(next_step)
                        || next_step == protocol.total_steps();
                    let mut frames: Vec<_> = save.then(|| simulation.frame()).into_iter().collect();
                    if let Some(max_frames) = request.max_frames {
                        frames.truncate(max_frames);
                    }
                    results.push(Ok(AdvanceResult {
                        chunk: TrajectoryChunk {
                            first_step: first,
                            last_step: next_step,
                            frames,
                        },
                        checkpoint: request.include_checkpoint.then(|| self.checkpoint(replica)),
                        diagnostics: self.diagnostics[replica].clone(),
                    }));
                }
                Err(error) => {
                    let error = SessionError::new(
                        error.kind,
                        format!(
                            "stopped between steps {first} and {next_step}: {}",
                            error.message
                        ),
                        false,
                    );
                    self.stopped[replica] = Some(error.clone());
                    results.push(Err(error));
                }
            }
        }
        self.device_step = next_step;
        Ok(results)
    }

    /// The result of a replica that does not advance: stopped, or at the
    /// end of its protocol.
    fn idle_result(
        &self,
        replica: usize,
        include_checkpoint: bool,
    ) -> Result<AdvanceResult, SessionError> {
        if let Some(error) = &self.stopped[replica] {
            return Err(error.clone());
        }
        let step = self.replicas[replica].state.step;
        Ok(AdvanceResult {
            chunk: TrajectoryChunk {
                first_step: step,
                last_step: step,
                frames: Vec::new(),
            },
            checkpoint: include_checkpoint.then(|| self.checkpoint(replica)),
            diagnostics: self.diagnostics[replica].clone(),
        })
    }
}

/// The resident evaluator's packing of a protocol, as a single GPU session
/// makes it.
fn packing(
    system: &ParameterizedSystem,
    protocol: &SimulationProtocol,
    options: &ExecutionOptions,
    box_angstrom: [f64; 3],
) -> Result<PbcPacking, SessionError> {
    let mut packing = PbcPacking::new_with_box(
        system,
        box_angstrom,
        protocol.cutoff_angstrom.unwrap_or(9.0),
        options.explicit_gpu_neighbor_skin_angstrom,
    )
    .map_err(|e| invalid(e.to_string()))?;
    if protocol.has_npt() {
        packing.tile_density_headroom = GPU_NPT_DENSITY_HEADROOM;
    }
    packing.pair_list_splits = options.explicit_gpu_pair_splits;
    Ok(packing)
}
