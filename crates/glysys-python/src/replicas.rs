//! Replicas of one system on one GPU evaluator through `glysys-runtime`'s
//! `ReplicaBatchSession` (`glysys-md run --replicas N --replica-execution
//! batched`): one protocol, one seed per replica, frames kept per replica.

use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use glysys::ParameterizedSystem;
use glysys_dynamics::SimulationProtocol;
use glysys_runtime::{
    AdvanceRequest, BackendPreference, ExecutionOptions, ReplicaBatchSession, SessionError,
    SessionErrorKind, batch_unsupported_reason,
};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors;
use crate::simulation::{
    Frames, GPU_EXPLICIT_BATCH_STEPS, execution_options, next_advance, open_ended,
    reschedule_checkpoint, simulation_pool, with_schedule,
};
use crate::system::{NativeSystem, positions_array};

struct Inner {
    system: Arc<ParameterizedSystem>,
    /// One protocol per replica, as given (they differ only in the seed).
    planned: Vec<SimulationProtocol>,
    options: ExecutionOptions,
    pool: rayon::ThreadPool,
    batch: Option<ReplicaBatchSession>,
    selection: Option<Vec<usize>>,
    frames: Vec<Frames>,
}

impl Inner {
    fn batch(&self, py: Python<'_>) -> PyResult<&ReplicaBatchSession> {
        self.batch
            .as_ref()
            .ok_or_else(|| errors::simulation_state(py, "the replicas have not started"))
    }

    fn replica(&self, py: Python<'_>, replica: usize) -> PyResult<usize> {
        if replica < self.planned.len() {
            Ok(replica)
        } else {
            Err(errors::invalid_option(
                py,
                format!(
                    "replica {replica} is out of range ({} replicas)",
                    self.planned.len()
                ),
            ))
        }
    }

    /// Build the batch (one minimisation for every replica).
    fn start(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.batch.is_some() {
            return Ok(());
        }
        let protocols = self
            .planned
            .iter()
            .cloned()
            .map(open_ended)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|message| errors::invalid_option(py, message))?;
        let system = (*self.system).clone();
        let options = self.options.clone();
        let pool = &self.pool;
        let batch = py
            .detach(|| {
                pool.install(|| {
                    pollster::block_on(ReplicaBatchSession::new(system, protocols, options, None))
                })
            })
            .map_err(|error| errors::session_error(py, error))?;
        self.batch = Some(batch);
        Ok(())
    }

    /// Advance every running replica `steps` steps; a replica that stops
    /// (its own error) keeps its frames and is left behind.
    fn advance(&mut self, py: Python<'_>, steps: usize) -> PyResult<()> {
        self.start(py)?;
        let mut remaining = steps;
        while remaining > 0 {
            let Inner {
                batch,
                pool,
                selection,
                frames,
                ..
            } = self;
            let batch = batch.as_mut().expect("started");
            let current = batch.current_step();
            let count = next_advance(
                &batch.state(0).protocol,
                current,
                GPU_EXPLICIT_BATCH_STEPS,
                remaining,
            );
            let results = py
                .detach(|| {
                    pool.install(|| {
                        pollster::block_on(batch.advance(AdvanceRequest {
                            steps: count,
                            include_checkpoint: false,
                            max_frames: None,
                        }))
                    })
                })
                .map_err(|error| errors::session_error(py, error))?;
            for (replica, result) in results.iter().enumerate() {
                if let Ok(result) = result {
                    for frame in &result.chunk.frames {
                        frames[replica].push(frame, selection.as_deref());
                    }
                }
            }
            let advanced = batch.current_step().saturating_sub(current);
            if advanced == 0 {
                let reasons = (0..batch.replica_count())
                    .filter_map(|replica| {
                        batch
                            .stopped(replica)
                            .map(|error| format!("replica {replica}: {}", error.message))
                    })
                    .collect::<Vec<_>>();
                return Err(errors::simulation_state(
                    py,
                    if reasons.is_empty() {
                        format!("the replicas made no progress at step {current}")
                    } else {
                        format!("every replica has stopped ({})", reasons.join("; "))
                    },
                ));
            }
            remaining = remaining.saturating_sub(advanced);
            py.check_signals()?;
        }
        Ok(())
    }
}

/// Replicas of one system integrated together on the GPU. Methods are safe
/// to call from any Python thread; a second call while one runs raises.
#[pyclass(frozen, module = "glysys._native")]
pub struct NativeReplicaSimulation {
    inner: Mutex<Inner>,
}

impl NativeReplicaSimulation {
    fn lock(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, Inner>> {
        match self.inner.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::Poisoned(poisoned)) => Ok(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => Err(errors::simulation_state(
                py,
                "the replicas are busy in another thread",
            )),
        }
    }
}

#[pymethods]
impl NativeReplicaSimulation {
    #[new]
    #[pyo3(signature = (
        system,
        protocol_json,
        seeds,
        threads=None,
        gpu_memory="adaptive",
        gpu_memory_mib=None,
        frame_atoms=None,
    ))]
    fn new(
        py: Python<'_>,
        system: &NativeSystem,
        protocol_json: &str,
        seeds: Vec<u64>,
        threads: Option<usize>,
        gpu_memory: &str,
        gpu_memory_mib: Option<u64>,
        frame_atoms: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let system = system.inner.clone();
        if seeds.is_empty() {
            return Err(errors::invalid_option(py, "replicas must be positive"));
        }
        let (threads, pool) = simulation_pool(py, threads)?;
        let options = execution_options(
            py,
            BackendPreference::Gpu,
            threads,
            gpu_memory,
            gpu_memory_mib,
        )?;
        let planned: SimulationProtocol = serde_json::from_str(protocol_json)
            .map_err(|error| errors::invalid_option(py, format!("invalid protocol: {error}")))?;
        planned
            .validate_for_native()
            .map_err(|error| errors::invalid_option(py, error.to_string()))?;
        if let Some(reason) = batch_unsupported_reason(&planned, &options) {
            return Err(errors::session_error(
                py,
                SessionError::new(
                    SessionErrorKind::UnsupportedModel,
                    format!("replicas run as one GPU batch, but {reason}"),
                    false,
                ),
            ));
        }
        if let Some(bad) = frame_atoms
            .iter()
            .flatten()
            .find(|&&i| i >= system.atom_count())
        {
            return Err(errors::invalid_option(
                py,
                format!(
                    "frame atom {bad} is out of range ({} atoms)",
                    system.atom_count()
                ),
            ));
        }
        let atoms = frame_atoms.as_ref().map_or(system.atom_count(), Vec::len);
        let frames = seeds.iter().map(|_| Frames::new(atoms)).collect();
        let planned = seeds
            .into_iter()
            .map(|seed| SimulationProtocol {
                seed,
                ..planned.clone()
            })
            .collect();
        Ok(Self {
            inner: Mutex::new(Inner {
                system,
                planned,
                options,
                pool,
                batch: None,
                selection: frame_atoms,
                frames,
            }),
        })
    }

    /// Minimize (one minimisation for every replica, before any dynamics)
    /// with at most `max_iterations` iterations.
    fn minimize(&self, py: Python<'_>, max_iterations: usize) -> PyResult<()> {
        let mut inner = self.lock(py)?;
        if inner.batch.is_some() {
            return Err(errors::simulation_state(
                py,
                "minimize() must come before the first run()",
            ));
        }
        for protocol in &mut inner.planned {
            protocol.minimization_iterations = max_iterations;
        }
        inner.start(py)
    }

    /// Integrate `steps` steps (every running replica).
    fn advance(&self, py: Python<'_>, steps: usize) -> PyResult<()> {
        self.lock(py)?.advance(py, steps)
    }

    #[getter]
    fn n_replicas(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.planned.len())
    }

    #[getter]
    fn seeds(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        Ok(self.lock(py)?.planned.iter().map(|p| p.seed).collect())
    }

    #[getter]
    fn started(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self.lock(py)?.batch.is_some())
    }

    #[getter]
    fn step(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self
            .lock(py)?
            .batch
            .as_ref()
            .map_or(0, ReplicaBatchSession::current_step))
    }

    #[getter]
    fn timestep_fs(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.lock(py)?.planned[0].timestep_fs)
    }

    /// Steps left in the planned schedule.
    fn remaining_steps(&self, py: Python<'_>) -> PyResult<usize> {
        let inner = self.lock(py)?;
        let step = inner
            .batch
            .as_ref()
            .map_or(0, ReplicaBatchSession::current_step);
        Ok(inner.planned[0].total_steps().saturating_sub(step))
    }

    fn protocol_json(&self, py: Python<'_>, replica: usize) -> PyResult<String> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        serde_json::to_string(&inner.planned[replica])
            .map_err(|error| errors::invalid_option(py, error.to_string()))
    }

    /// Why a replica stopped, if it did (the others go on).
    fn stopped(&self, py: Python<'_>, replica: usize) -> PyResult<Option<String>> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        Ok(inner
            .batch
            .as_ref()
            .and_then(|batch| batch.stopped(replica))
            .map(|error| error.message.clone()))
    }

    fn diagnostics_json(&self, py: Python<'_>, replica: usize) -> PyResult<Option<String>> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        inner
            .batch
            .as_ref()
            .map(|batch| serde_json::to_string(batch.diagnostics(replica)))
            .transpose()
            .map_err(|error| errors::invalid_option(py, error.to_string()))
    }

    /// A replica's current coordinates, `(n_atoms, 3)`, Å.
    fn positions<'py>(
        &self,
        py: Python<'py>,
        replica: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        positions_array(py, &inner.batch(py)?.state(replica).coordinates)
    }

    fn box_angstrom(&self, py: Python<'_>, replica: usize) -> PyResult<[f64; 3]> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        Ok(inner.batch(py)?.state(replica).box_angstrom)
    }

    /// A replica's v3 runtime checkpoint (JSON) with the planned schedule,
    /// the format of a single run: `Simulation(..., checkpoint=...)` and
    /// `glysys-md resume` continue it.
    fn checkpoint_json(&self, py: Python<'_>, replica: usize) -> PyResult<String> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        let batch = inner.batch(py)?;
        let mut checkpoint = batch.checkpoint(replica);
        let schedule = with_schedule(checkpoint.state.protocol.clone(), &inner.planned[replica]);
        reschedule_checkpoint(batch.system(), &mut checkpoint, schedule)
            .map_err(|message| errors::simulation_state(py, message))?;
        py.detach(|| checkpoint.encode())
            .map_err(|error| errors::session_error(py, error))
    }

    fn n_frames(&self, py: Python<'_>, replica: usize) -> PyResult<usize> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        Ok(inner.frames[replica].len())
    }

    #[getter]
    fn frame_atom_count(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.frames[0].atoms)
    }

    fn frame_atoms<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        use numpy::IntoPyArray;
        Ok(self.lock(py)?.selection.as_ref().map(|indices| {
            indices
                .iter()
                .map(|&i| i as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py)
        }))
    }

    /// A replica's frames `start..stop` as numpy arrays.
    fn frames<'py>(
        &self,
        py: Python<'py>,
        replica: usize,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = self.lock(py)?;
        let replica = inner.replica(py, replica)?;
        inner.frames[replica].to_dict(py, start, stop)
    }

    fn clear_frames(&self, py: Python<'_>) -> PyResult<()> {
        self.lock(py)?.frames.iter_mut().for_each(Frames::clear);
        Ok(())
    }
}
