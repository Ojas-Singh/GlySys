//! `glysys._native`: the compiled half of the `glysys` Python package.
//!
//! The public, documented API is the pure-Python layer in `python/glysys`;
//! this module holds the Rust entry points it calls. Long calls release the
//! GIL, and errors become the exceptions of `glysys.errors`.

use pyo3::prelude::*;

mod components;
mod energy;
mod errors;
// The GOTW `.mdp` resolver of `glysys-md`, compiled here unchanged so a
// Python run reads a recipe exactly as the command line does.
#[allow(dead_code)]
#[path = "../../glysys-md/src/gromacs.rs"]
mod gromacs;
mod protocol;
mod replicas;
mod simulation;
mod system;

/// A Rayon pool of `threads` workers, or `None` for the global pool.
pub(crate) fn thread_pool(
    py: Python<'_>,
    threads: Option<usize>,
) -> PyResult<Option<rayon::ThreadPool>> {
    match threads {
        None => Ok(None),
        Some(0) => Err(errors::invalid_option(py, "threads must be positive")),
        Some(threads) => rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map(Some)
            .map_err(|error| errors::invalid_option(py, format!("thread pool: {error}"))),
    }
}

/// Native GPU adapters visible to wgpu, as JSON (`glysys-md devices`).
#[pyfunction]
fn devices(py: Python<'_>) -> PyResult<String> {
    let adapters = py.detach(glysys_gpu::adapter_report);
    serde_json::to_string(&adapters)
        .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add(
        "RUNTIME_SCHEMA_VERSION",
        glysys_runtime::RUNTIME_SCHEMA_VERSION,
    )?;
    module.add(
        "CHECKPOINT_SCHEMA_VERSION",
        glysys_runtime::CHECKPOINT_SCHEMA_VERSION,
    )?;
    module.add_function(wrap_pyfunction!(system::fix, module)?)?;
    module.add_function(wrap_pyfunction!(system::inspect, module)?)?;
    module.add_function(wrap_pyfunction!(system::prepare, module)?)?;
    module.add_function(wrap_pyfunction!(system::default_build_options, module)?)?;
    module.add_function(wrap_pyfunction!(system::default_fix_options, module)?)?;
    module.add_function(wrap_pyfunction!(system::fetch_pdb, module)?)?;
    module.add_function(wrap_pyfunction!(protocol::resolve_protocol, module)?)?;
    module.add_function(wrap_pyfunction!(devices, module)?)?;
    module.add_class::<system::NativeSystem>()?;
    module.add_class::<simulation::NativeSimulation>()?;
    module.add_class::<replicas::NativeReplicaSimulation>()?;
    Ok(())
}
