//! Rust errors as the Python exceptions of `glysys.errors`.
//!
//! The exception classes are defined in Python (so they can also derive from
//! `ValueError`, `OSError`, ...) and are looked up when an error is raised.
//! Every exception carries the structured fields of the Rust error as
//! attributes, so a pipeline can react to the residue that failed instead of
//! parsing a message.

use glysys::BuildError;
use glysys_runtime::{SessionError, SessionErrorKind};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// An attribute value attached to a raised exception.
pub(crate) enum Attr {
    Str(String),
    OptStr(Option<String>),
    Float(f64),
    Int(usize),
    Bool(bool),
    List(Vec<String>),
    /// JSON text, parsed with Python's `json` module.
    Json(String),
}

impl Attr {
    fn to_object(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match self {
            Attr::Str(value) => value.into_pyobject(py)?.into_any().unbind(),
            Attr::OptStr(value) => value.into_pyobject(py)?.into_any().unbind(),
            Attr::Float(value) => value.into_pyobject(py)?.into_any().unbind(),
            Attr::Int(value) => value.into_pyobject(py)?.into_any().unbind(),
            Attr::Bool(value) => value.into_pyobject(py)?.to_owned().into_any().unbind(),
            Attr::List(value) => value.into_pyobject(py)?.into_any().unbind(),
            Attr::Json(text) => py
                .import("json")?
                .call_method1("loads", (text.as_str(),))?
                .unbind(),
        })
    }
}

/// Raise `glysys.errors.<class_name>(message, **attrs)`. If the Python
/// package is not importable (the extension used on its own), fall back to
/// `RuntimeError` so the message is never lost.
pub(crate) fn raise(
    py: Python<'_>,
    class_name: &str,
    message: impl Into<String>,
    attrs: Vec<(&str, Attr)>,
) -> PyErr {
    let message = message.into();
    let build = || -> PyResult<PyErr> {
        let class = py.import("glysys.errors")?.getattr(class_name)?;
        let kwargs = PyDict::new(py);
        for (key, value) in &attrs {
            kwargs.set_item(*key, value.to_object(py)?)?;
        }
        let value = class.call((message.as_str(),), Some(&kwargs))?;
        Ok(PyErr::from_value(value))
    };
    build().unwrap_or_else(|_| pyo3::exceptions::PyRuntimeError::new_err(message))
}

/// The machine-readable kind of a preparation error.
fn build_kind(error: &BuildError) -> &'static str {
    match error {
        BuildError::Read { .. } => "read",
        BuildError::Write { .. } => "write",
        BuildError::InvalidPdb(_) => "invalid_pdb",
        BuildError::ModelNotFound(_) => "model_not_found",
        BuildError::UnsupportedResidue { .. } => "unsupported_residue",
        BuildError::MissingHeavyAtoms { .. } => "missing_heavy_atoms",
        BuildError::AmbiguousConnectivity(_) => "ambiguous_connectivity",
        BuildError::ForceField(_) => "force_field",
        BuildError::MissingParameter { .. } => "missing_parameter",
        BuildError::NonIntegralCharge(..) => "non_integral_charge",
        BuildError::InsufficientSolvent { .. } => "insufficient_solvent",
        BuildError::BoxContact(_) => "box_contact",
        BuildError::OutputExists(_) => "output_exists",
        BuildError::InvalidOption(_) => "invalid_option",
        BuildError::Glycan(_) => "glycan",
        BuildError::Serialization(_) => "serialization",
    }
}

/// Convert a preparation or repair error, optionally with residue-level
/// diagnostics (an `inspect` report as JSON) gathered after the failure.
pub(crate) fn build_error(py: Python<'_>, error: BuildError, report: Option<String>) -> PyErr {
    let message = error.to_string();
    let kind = build_kind(&error);
    let mut attrs = vec![("kind", Attr::Str(kind.into()))];
    if let Some(report) = report {
        attrs.push(("report", Attr::Json(report)));
    }
    let class = match error {
        BuildError::Read { path, .. } | BuildError::Write { path, .. } => {
            attrs.push(("path", Attr::Str(path.display().to_string())));
            "GlySysIOError"
        }
        BuildError::OutputExists(path) => {
            attrs.push(("path", Attr::Str(path.display().to_string())));
            "OutputExistsError"
        }
        BuildError::InvalidPdb(_) | BuildError::ModelNotFound(_) => "InvalidStructureError",
        BuildError::InvalidOption(_) => "InvalidOptionError",
        BuildError::UnsupportedResidue { residue, reason } => {
            attrs.push(("residue", Attr::Str(residue)));
            attrs.push(("reason", Attr::Str(reason)));
            "UnsupportedResidueError"
        }
        BuildError::MissingHeavyAtoms { residue, atoms } => {
            attrs.push(("residue", Attr::Str(residue)));
            attrs.push((
                "atoms",
                Attr::List(
                    atoms
                        .split(',')
                        .map(|atom| atom.trim().to_string())
                        .filter(|atom| !atom.is_empty())
                        .collect(),
                ),
            ));
            "MissingAtomsError"
        }
        BuildError::MissingParameter { kind, types, .. } => {
            attrs.push(("term", Attr::Str(kind.into())));
            attrs.push(("atom_types", Attr::Str(types)));
            "PreparationError"
        }
        BuildError::NonIntegralCharge(charge, _) => {
            attrs.push(("charge", Attr::Float(charge)));
            "PreparationError"
        }
        BuildError::InsufficientSolvent {
            requested,
            available,
        } => {
            attrs.push(("requested", Attr::Int(requested)));
            attrs.push(("available", Attr::Int(available)));
            "PreparationError"
        }
        BuildError::AmbiguousConnectivity(_)
        | BuildError::ForceField(_)
        | BuildError::Glycan(_)
        | BuildError::BoxContact(_) => "PreparationError",
        BuildError::Serialization(_) => "GlySysError",
    };
    raise(py, class, message, attrs)
}

fn session_kind(kind: SessionErrorKind) -> &'static str {
    match kind {
        SessionErrorKind::InvalidInput => "invalid-input",
        SessionErrorKind::UnsupportedModel => "unsupported-model",
        SessionErrorKind::UnavailableDevice => "unavailable-device",
        SessionErrorKind::Capacity => "capacity",
        SessionErrorKind::DeviceLoss => "device-loss",
        SessionErrorKind::Nonfinite => "nonfinite",
        SessionErrorKind::Cancellation => "cancellation",
        SessionErrorKind::Storage => "storage",
        SessionErrorKind::Output => "output",
    }
}

pub(crate) fn session_error(py: Python<'_>, error: SessionError) -> PyErr {
    let class = if error.kind == SessionErrorKind::UnavailableDevice {
        "DeviceUnavailableError"
    } else {
        "SimulationError"
    };
    raise(
        py,
        class,
        error.message.clone(),
        vec![
            ("kind", Attr::Str(session_kind(error.kind).into())),
            ("cpu_fallback_valid", Attr::Bool(error.cpu_fallback_valid)),
        ],
    )
}

pub(crate) fn energy_error(py: Python<'_>, error: glysys_energy::EnergyError) -> PyErr {
    let kind = match &error {
        glysys_energy::EnergyError::CoordinateCount { .. } => "coordinate_count",
        glysys_energy::EnergyError::NonFiniteCoordinate => "nonfinite_coordinate",
        glysys_energy::EnergyError::InvalidConfiguration(_) => "invalid_configuration",
    };
    raise(
        py,
        "EnergyError",
        error.to_string(),
        vec![("kind", Attr::Str(kind.into()))],
    )
}

/// `ValueError`-like option problems detected in the bindings themselves.
pub(crate) fn invalid_option(py: Python<'_>, message: impl Into<String>) -> PyErr {
    raise(
        py,
        "InvalidOptionError",
        message,
        vec![("kind", Attr::Str("invalid_option".into()))],
    )
}

pub(crate) fn simulation_state(py: Python<'_>, message: impl Into<String>) -> PyErr {
    raise(
        py,
        "SimulationError",
        message,
        vec![
            ("kind", Attr::Str("invalid-state".into())),
            ("cpu_fallback_valid", Attr::Bool(false)),
        ],
    )
}

pub(crate) fn io_error(py: Python<'_>, message: impl Into<String>, path: Option<String>) -> PyErr {
    raise(
        py,
        "GlySysIOError",
        message,
        vec![
            ("kind", Attr::Str("io".into())),
            ("path", Attr::OptStr(path)),
        ],
    )
}
