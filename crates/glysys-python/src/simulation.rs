//! Native dynamics through `glysys-runtime`'s `ExecutionSession`, driven
//! like `glysys-md run`: the same protocol, backend selection, CPU fallback
//! and v3 checkpoints, with frames kept in memory for numpy.

use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use glysys::{ParameterizedSystem, Vec3};
use glysys_dynamics::{SimulationProtocol, SolventModel, TrajectoryFrame};
use glysys_runtime::{
    AdvanceRequest, BackendPreference, ExecutionOptions, ExecutionSession, MemoryPolicy,
    RuntimeCheckpoint, SessionError,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors;
use crate::system::{NativeSystem, positions_array, with_state};

/// Steps per advance, as `glysys-md` submits them.
pub(crate) const GPU_EXPLICIT_BATCH_STEPS: usize = 2500;
const GPU_IMPLICIT_BATCH_STEPS: usize = 2500;
/// CPU advances are also where Ctrl-C is noticed, so they stay short.
const CPU_BATCH_STEPS: usize = 100;

/// Frames recorded so far, column by column.
#[derive(Default)]
pub(crate) struct Frames {
    pub(crate) atoms: usize,
    step: Vec<i64>,
    time_ps: Vec<f64>,
    segment: Vec<String>,
    potential_energy: Vec<f64>,
    kinetic_energy: Vec<f64>,
    temperature: Vec<f64>,
    pressure: Vec<f64>,
    density: Vec<f64>,
    box_angstrom: Vec<f64>,
    coordinates: Vec<f32>,
}

impl Frames {
    /// No frames yet, of `atoms` atoms each.
    pub(crate) fn new(atoms: usize) -> Self {
        Self {
            atoms,
            ..Self::default()
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.step.len()
    }

    pub(crate) fn push(&mut self, frame: &TrajectoryFrame, selection: Option<&[usize]>) {
        self.step.push(frame.step as i64);
        self.time_ps.push(frame.time_ps);
        self.segment.push(frame.segment.clone());
        self.potential_energy.push(frame.potential_energy);
        self.kinetic_energy.push(frame.kinetic_energy);
        self.temperature.push(frame.temperature_k);
        self.pressure.push(frame.pressure_bar);
        self.density.push(frame.density_g_ml);
        self.box_angstrom.extend(frame.box_angstrom);
        let mut push = |p: &Vec3| {
            self.coordinates
                .extend([p.x as f32, p.y as f32, p.z as f32])
        };
        match selection {
            Some(indices) => indices.iter().for_each(|&i| push(&frame.coordinates[i])),
            None => frame.coordinates.iter().for_each(push),
        }
    }

    pub(crate) fn clear(&mut self) {
        *self = Frames {
            atoms: self.atoms,
            ..Frames::default()
        };
    }

    /// Frames `start..stop` as numpy arrays (coordinates in Å, float32).
    pub(crate) fn to_dict<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let frames = self;
        let stop = stop.min(frames.len());
        let start = start.min(stop);
        let count = stop - start;
        let atoms = frames.atoms;
        let dict = PyDict::new(py);
        let scalar = |values: &[f64]| values[start..stop].to_vec().into_pyarray(py);
        dict.set_item("step", frames.step[start..stop].to_vec().into_pyarray(py))?;
        dict.set_item("time_ps", scalar(&frames.time_ps))?;
        dict.set_item("potential_energy", scalar(&frames.potential_energy))?;
        dict.set_item("kinetic_energy", scalar(&frames.kinetic_energy))?;
        dict.set_item("temperature", scalar(&frames.temperature))?;
        dict.set_item("pressure", scalar(&frames.pressure))?;
        dict.set_item("density", scalar(&frames.density))?;
        dict.set_item("segment", frames.segment[start..stop].to_vec())?;
        dict.set_item(
            "box",
            frames.box_angstrom[3 * start..3 * stop]
                .to_vec()
                .into_pyarray(py)
                .reshape([count, 3])?,
        )?;
        dict.set_item(
            "coordinates",
            frames.coordinates[3 * atoms * start..3 * atoms * stop]
                .to_vec()
                .into_pyarray(py)
                .reshape([count, atoms, 3])?,
        )?;
        Ok(dict)
    }
}

struct Inner {
    system: Arc<ParameterizedSystem>,
    /// The protocol as given: its schedule is what `run()` without a step
    /// count completes and what checkpoints record.
    planned: SimulationProtocol,
    options: ExecutionOptions,
    pool: rayon::ThreadPool,
    threads: usize,
    session: Option<ExecutionSession>,
    selection: Option<Vec<usize>>,
    frames: Frames,
}

/// The session runs the planned stages and then continues the last one, so
/// `advance` can be called for any number of steps (as OpenMM's `step`).
pub(crate) fn open_ended(mut protocol: SimulationProtocol) -> Result<SimulationProtocol, String> {
    let max = glysys_dynamics::MAX_NATIVE_STEPS;
    if let Some(stages) = &mut protocol.stages {
        let Some((last, prefix)) = stages.split_last_mut() else {
            return Err("the protocol has an empty stage list".into());
        };
        let prefix_steps: usize = prefix.iter().map(|stage| stage.steps).sum();
        if prefix_steps >= max {
            return Err("the protocol stages are longer than a native run allows".into());
        }
        last.steps = max - prefix_steps;
    } else {
        if protocol.equilibration_steps >= max {
            return Err("the equilibration is longer than a native run allows".into());
        }
        protocol.production_steps = max - protocol.equilibration_steps;
    }
    Ok(protocol)
}

/// Put the planned schedule back into a protocol taken from a session.
pub(crate) fn with_schedule(
    mut protocol: SimulationProtocol,
    planned: &SimulationProtocol,
) -> SimulationProtocol {
    protocol.equilibration_steps = planned.equilibration_steps;
    protocol.production_steps = planned.production_steps;
    protocol.stages = planned.stages.clone();
    protocol
}

fn preferred_batch_steps(session: &ExecutionSession) -> usize {
    if session.diagnostics().actual_backend != "GPU" {
        return CPU_BATCH_STEPS;
    }
    match session.state().protocol.solvent {
        SolventModel::Explicit => GPU_EXPLICIT_BATCH_STEPS,
        SolventModel::Implicit
            if session.state().protocol.langevin_discretization
                == glysys_dynamics::LangevinDiscretization::LfMiddle =>
        {
            GPU_IMPLICIT_BATCH_STEPS
        }
        SolventModel::Implicit => glysys_gpu::dynamics::MAX_STEPS,
    }
}

/// Steps of the next advance: no further than the next frame or stage
/// boundary, so every frame and stage end is committed exactly.
pub(crate) fn next_advance(
    protocol: &SimulationProtocol,
    current: usize,
    preferred: usize,
    remaining: usize,
) -> usize {
    let save_every = protocol.save_every.max(1);
    let until_frame = save_every - current % save_every;
    let mut stage_end = 0usize;
    let until_stage = protocol
        .execution_stages()
        .iter()
        .filter_map(|stage| {
            stage_end = stage_end.saturating_add(stage.steps);
            (stage_end > current).then(|| stage_end - current)
        })
        .min()
        .unwrap_or(remaining);
    preferred
        .max(1)
        .min(remaining)
        .min(until_frame)
        .min(until_stage)
}

/// The execution options `glysys-md` uses natively (its command-line
/// defaults), with the GPU memory policy of `gpu_memory`/`gpu_memory_mib`.
pub(crate) fn execution_options(
    py: Python<'_>,
    backend: BackendPreference,
    threads: usize,
    gpu_memory: &str,
    gpu_memory_mib: Option<u64>,
) -> PyResult<ExecutionOptions> {
    let (memory_policy, memory_budget_bytes) = match (gpu_memory, gpu_memory_mib) {
        (_, Some(0)) => {
            return Err(errors::invalid_option(
                py,
                "gpu_memory_mib must be positive",
            ));
        }
        (_, Some(mib)) => (
            MemoryPolicy::Explicit,
            Some(mib.saturating_mul(1024 * 1024)),
        ),
        ("adaptive", None) => (MemoryPolicy::Adaptive, None),
        ("low-memory" | "low_memory", None) => (MemoryPolicy::LowMemory, None),
        (other, None) => {
            return Err(errors::invalid_option(
                py,
                format!("unknown gpu_memory {other:?}; use 'adaptive' or 'low-memory'"),
            ));
        }
    };
    Ok(ExecutionOptions {
        backend,
        memory_policy,
        memory_budget_bytes,
        cpu_thread_limit: Some(threads),
        max_submission_steps: GPU_EXPLICIT_BATCH_STEPS,
        implicit_gpu_lanes_per_target: 16,
        implicit_gpu_packet_steps: 32,
        explicit_gpu_tiled_nonbonded: false,
        explicit_gpu_neighbor_skin_angstrom: 1.5,
        ..ExecutionOptions::default()
    })
}

/// Give a checkpoint state another schedule (stage lengths, frame interval).
/// The explicit models that hash their stage list (leap-frog, staged NPT)
/// are checked against their own schedule and re-signed for the new one;
/// `system` is the system the state integrates (its masses repartitioned as
/// the protocol says).
pub(crate) fn reschedule_checkpoint(
    system: &ParameterizedSystem,
    checkpoint: &mut RuntimeCheckpoint,
    schedule: SimulationProtocol,
) -> Result<(), String> {
    if schedule.solvent == SolventModel::Explicit {
        glysys_dynamics::explicit::reschedule(system, &mut checkpoint.state, &schedule)
            .map_err(|error| error.to_string())
    } else {
        checkpoint.state.protocol = schedule;
        Ok(())
    }
}

/// The thread count (default: every core) and its Rayon pool.
pub(crate) fn simulation_pool(
    py: Python<'_>,
    threads: Option<usize>,
) -> PyResult<(usize, rayon::ThreadPool)> {
    let threads = match threads {
        Some(0) => return Err(errors::invalid_option(py, "threads must be positive")),
        Some(threads) => threads,
        None => std::thread::available_parallelism().map_or(1, usize::from),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|index| format!("glysys-{index}"))
        .build()
        .map_err(|error| errors::invalid_option(py, format!("thread pool: {error}")))?;
    Ok((threads, pool))
}

pub(crate) fn backend_preference(py: Python<'_>, backend: &str) -> PyResult<BackendPreference> {
    match backend.to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendPreference::Auto),
        "cpu" => Ok(BackendPreference::Cpu),
        "gpu" | "vulkan" => Ok(BackendPreference::Gpu),
        other => Err(errors::invalid_option(
            py,
            format!("unknown backend {other:?}; use 'auto', 'cpu' or 'gpu'"),
        )),
    }
}

impl Inner {
    fn session(&self, py: Python<'_>) -> PyResult<&ExecutionSession> {
        self.session
            .as_ref()
            .ok_or_else(|| errors::simulation_state(py, "the simulation has not started"))
    }

    /// Build the session from the system (minimizing as the protocol says).
    fn start(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.session.is_some() {
            return Ok(());
        }
        let protocol = open_ended(self.planned.clone())
            .map_err(|message| errors::invalid_option(py, message))?;
        let system = (*self.system).clone();
        let options = self.options.clone();
        let pool = &self.pool;
        let session = py
            .detach(|| {
                pool.install(|| {
                    pollster::block_on(ExecutionSession::new_simulation(system, protocol, options))
                })
            })
            .map_err(|error| errors::session_error(py, error))?;
        self.session = Some(session);
        Ok(())
    }

    /// Advance `steps` steps, recording frames; Ctrl-C is honoured between
    /// advances and leaves the committed steps and frames in place.
    fn advance(&mut self, py: Python<'_>, steps: usize) -> PyResult<usize> {
        self.start(py)?;
        let before = self.frames.len();
        let mut remaining = steps;
        while remaining > 0 {
            let Inner {
                session,
                pool,
                options,
                selection,
                frames,
                ..
            } = self;
            let session = session.as_mut().expect("started");
            let current = session.current_step();
            let count = next_advance(
                &session.state().protocol,
                current,
                preferred_batch_steps(session),
                remaining,
            );
            let result = py.detach(|| {
                pool.install(|| {
                    pollster::block_on(session.advance(AdvanceRequest {
                        steps: count,
                        include_checkpoint: false,
                        max_frames: None,
                    }))
                })
            });
            let result = match result {
                Ok(result) => result,
                Err(error)
                    if options.backend == BackendPreference::Auto && error.cpu_fallback_valid =>
                {
                    let reason = error.to_string();
                    session
                        .fallback_to_cpu(reason)
                        .map_err(|error| errors::session_error(py, error))?;
                    continue;
                }
                Err(error) => return Err(errors::session_error(py, error)),
            };
            let advanced = result.chunk.last_step.saturating_sub(current);
            if advanced == 0 {
                return Err(errors::simulation_state(
                    py,
                    format!("the simulation made no progress at step {current}"),
                ));
            }
            for frame in &result.chunk.frames {
                frames.push(frame, selection.as_deref());
            }
            remaining = remaining.saturating_sub(advanced);
            py.check_signals()?;
        }
        Ok(self.frames.len() - before)
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<RuntimeCheckpoint> {
        let session = self.session(py)?;
        let mut checkpoint = session
            .checkpoint()
            .map_err(|error| errors::session_error(py, error))?;
        let schedule = with_schedule(checkpoint.state.protocol.clone(), &self.planned);
        reschedule_checkpoint(session.system(), &mut checkpoint, schedule)
            .map_err(|message| errors::simulation_state(py, message))?;
        Ok(checkpoint)
    }

    /// Kinetic energy and temperature as the frames report them: the
    /// session's masses (after any hydrogen mass repartitioning of the
    /// protocol) and, for BAOAB, the velocities of the middle of the step.
    fn kinetic(&self) -> Option<(f64, f64)> {
        let session = self.session.as_ref()?;
        let state = session.state();
        let kinetic = session.reported_kinetic_energy();
        let dof = if state.degrees_of_freedom == 0 {
            3 * session.system().atom_count()
        } else {
            state.degrees_of_freedom
        };
        Some((
            kinetic,
            glysys_dynamics::explicit::kinetic_temperature(kinetic, dof),
        ))
    }
}

/// One native dynamics run. All methods are safe to call from any Python
/// thread; a second call while one is running raises instead of blocking.
#[pyclass(frozen, module = "glysys._native")]
pub struct NativeSimulation {
    inner: Mutex<Inner>,
}

impl NativeSimulation {
    fn lock(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, Inner>> {
        match self.inner.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::Poisoned(poisoned)) => Ok(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => Err(errors::simulation_state(
                py,
                "the simulation is busy in another thread",
            )),
        }
    }
}

#[pymethods]
impl NativeSimulation {
    #[new]
    #[pyo3(signature = (
        system,
        protocol_json,
        backend="auto",
        threads=None,
        gpu_memory="adaptive",
        gpu_memory_mib=None,
        frame_atoms=None,
        checkpoint_json=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        system: &NativeSystem,
        protocol_json: &str,
        backend: &str,
        threads: Option<usize>,
        gpu_memory: &str,
        gpu_memory_mib: Option<u64>,
        frame_atoms: Option<Vec<usize>>,
        checkpoint_json: Option<String>,
    ) -> PyResult<Self> {
        let system = system.inner.clone();
        let backend = backend_preference(py, backend)?;
        let (threads, pool) = simulation_pool(py, threads)?;
        let options = execution_options(py, backend, threads, gpu_memory, gpu_memory_mib)?;
        let selection = match frame_atoms {
            Some(indices) => {
                if let Some(bad) = indices.iter().find(|&&i| i >= system.atom_count()) {
                    return Err(errors::invalid_option(
                        py,
                        format!(
                            "frame atom {bad} is out of range ({} atoms)",
                            system.atom_count()
                        ),
                    ));
                }
                Some(indices)
            }
            None => None,
        };
        let frames = Frames {
            atoms: selection.as_ref().map_or(system.atom_count(), Vec::len),
            ..Frames::default()
        };
        let (planned, session) = match checkpoint_json {
            Some(json) => {
                let mut checkpoint = RuntimeCheckpoint::decode(&json)
                    .map_err(|error| errors::session_error(py, error))?;
                let planned = checkpoint.state.protocol.clone();
                let open = open_ended(planned.clone())
                    .map_err(|message| errors::invalid_option(py, message))?;
                let mut integrated = (*system).clone();
                glysys_dynamics::apply_mass_repartitioning(&mut integrated, &planned)
                    .map_err(|error| errors::invalid_option(py, error.to_string()))?;
                reschedule_checkpoint(&integrated, &mut checkpoint, open)
                    .map_err(|message| errors::invalid_option(py, message))?;
                let system = (*system).clone();
                let options = options.clone();
                let session = py
                    .detach(|| {
                        pool.install(|| {
                            pollster::block_on(ExecutionSession::from_checkpoint(
                                system, checkpoint, options,
                            ))
                        })
                    })
                    .map_err(|error: SessionError| errors::session_error(py, error))?;
                (planned, Some(session))
            }
            None => {
                let planned: SimulationProtocol =
                    serde_json::from_str(protocol_json).map_err(|error| {
                        errors::invalid_option(py, format!("invalid protocol: {error}"))
                    })?;
                planned
                    .validate_for_native()
                    .map_err(|error| errors::invalid_option(py, error.to_string()))?;
                // backend="gpu" refuses what the GPU engine cannot run now,
                // not at the first run (the session starts lazily).
                glysys_runtime::check_gpu_request(&planned, backend)
                    .map_err(|error| errors::session_error(py, error))?;
                (planned, None)
            }
        };
        Ok(Self {
            inner: Mutex::new(Inner {
                system,
                planned,
                options,
                pool,
                threads,
                session,
                selection,
                frames,
            }),
        })
    }

    /// Minimize (before any dynamics) with at most `max_iterations` L-BFGS
    /// iterations; returns the potential energy afterwards (kcal/mol).
    fn minimize(&self, py: Python<'_>, max_iterations: usize) -> PyResult<f64> {
        let mut inner = self.lock(py)?;
        if inner.session.is_some() {
            return Err(errors::simulation_state(
                py,
                "minimize() must come before the first run(); GlySys minimizes when a run starts",
            ));
        }
        inner.planned.minimization_iterations = max_iterations;
        inner.start(py)?;
        Ok(inner.session(py)?.state().potential_energy)
    }

    /// Start the session without integrating (applies the protocol's
    /// minimization).
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        self.lock(py)?.start(py)
    }

    /// Integrate `steps` steps; returns the number of frames recorded.
    fn advance(&self, py: Python<'_>, steps: usize) -> PyResult<usize> {
        self.lock(py)?.advance(py, steps)
    }

    /// Steps left in the planned schedule.
    fn remaining_steps(&self, py: Python<'_>) -> PyResult<usize> {
        let inner = self.lock(py)?;
        let step = inner.session.as_ref().map_or(0, |s| s.current_step());
        Ok(inner.planned.total_steps().saturating_sub(step))
    }

    #[getter]
    fn started(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self.lock(py)?.session.is_some())
    }

    #[getter]
    fn step(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self
            .lock(py)?
            .session
            .as_ref()
            .map_or(0, |s| s.current_step()))
    }

    #[getter]
    fn timestep_fs(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.lock(py)?.planned.timestep_fs)
    }

    #[getter]
    fn threads(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.threads)
    }

    #[getter]
    fn backend(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self
            .lock(py)?
            .session
            .as_ref()
            .map(|s| s.diagnostics().actual_backend.clone()))
    }

    #[getter]
    fn fallback_reason(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self
            .lock(py)?
            .session
            .as_ref()
            .and_then(|s| s.diagnostics().fallback_reason.clone()))
    }

    #[getter]
    fn n_frames(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.frames.len())
    }

    #[getter]
    fn frame_atom_count(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.frames.atoms)
    }

    fn frame_atoms<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        let inner = self.lock(py)?;
        Ok(inner.selection.as_ref().map(|indices| {
            indices
                .iter()
                .map(|&i| i as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py)
        }))
    }

    fn protocol_json(&self, py: Python<'_>) -> PyResult<String> {
        serde_json::to_string(&self.lock(py)?.planned)
            .map_err(|error| errors::invalid_option(py, error.to_string()))
    }

    fn diagnostics_json(&self, py: Python<'_>) -> PyResult<Option<String>> {
        let inner = self.lock(py)?;
        inner
            .session
            .as_ref()
            .map(|s| serde_json::to_string(s.diagnostics()))
            .transpose()
            .map_err(|error| errors::invalid_option(py, error.to_string()))
    }

    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = self.lock(py)?;
        match &inner.session {
            Some(session) => positions_array(py, &session.state().coordinates),
            None => positions_array(py, &inner.system.coordinates()),
        }
    }

    fn velocities<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let inner = self.lock(py)?;
        inner
            .session
            .as_ref()
            .map(|session| positions_array(py, &session.state().velocities))
            .transpose()
    }

    fn box_angstrom(&self, py: Python<'_>) -> PyResult<[f64; 3]> {
        let inner = self.lock(py)?;
        Ok(match &inner.session {
            Some(session) => session.state().box_angstrom,
            None => inner.system.box_angstrom(),
        })
    }

    fn potential_energy(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        Ok(self
            .lock(py)?
            .session
            .as_ref()
            .map(|s| s.state().potential_energy))
    }

    fn kinetic_energy(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        Ok(self.lock(py)?.kinetic().map(|(kinetic, _)| kinetic))
    }

    fn temperature(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        Ok(self.lock(py)?.kinetic().map(|(_, temperature)| temperature))
    }

    fn pressure(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        Ok(self
            .lock(py)?
            .session
            .as_ref()
            .map(|s| s.state().pressure_bar))
    }

    /// The system with the current coordinates (and box).
    fn current_system(&self, py: Python<'_>) -> PyResult<NativeSystem> {
        let inner = self.lock(py)?;
        let Some(session) = &inner.session else {
            return Ok(NativeSystem {
                inner: inner.system.clone(),
            });
        };
        let state = session.state();
        // the session's system: the masses the run integrates
        let system = session.system();
        let box_angstrom = if state.box_angstrom.iter().all(|edge| *edge > 0.0) {
            state.box_angstrom
        } else {
            system.box_angstrom()
        };
        with_state(system, &state.coordinates, box_angstrom)
            .map(NativeSystem::new)
            .map_err(|error| errors::build_error(py, error, None))
    }

    /// A v3 runtime checkpoint (JSON) with the planned schedule, readable by
    /// `glysys-md resume` and by `Simulation(..., checkpoint=...)`.
    fn checkpoint_json(&self, py: Python<'_>) -> PyResult<String> {
        let inner = self.lock(py)?;
        let checkpoint = inner.checkpoint(py)?;
        py.detach(|| checkpoint.encode())
            .map_err(|error| errors::session_error(py, error))
    }

    fn clear_frames(&self, py: Python<'_>) -> PyResult<()> {
        self.lock(py)?.frames.clear();
        Ok(())
    }

    /// Frames `start..stop` as numpy arrays (coordinates in Å, float32).
    fn frames<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.lock(py)?.frames.to_dict(py, start, stop)
    }

    /// Version string of the integrator model (`run.json` `modelVersion`).
    #[getter]
    fn model_version(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self
            .lock(py)?
            .session
            .as_ref()
            .map(|s| s.state().model_version.clone()))
    }
}
