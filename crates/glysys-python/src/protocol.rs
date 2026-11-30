//! Simulation protocols: the default `glysys-md` infers for a snapshot, JSON
//! overrides, and GROMACS `.mdp` recipes.

use std::path::PathBuf;

use glysys::ParameterizedSystem;
use glysys_dynamics::{Ensemble, SimulationProtocol, SolventModel};
use pyo3::prelude::*;

use crate::errors;
use crate::gromacs;
use crate::system::NativeSystem;

/// The protocol `glysys-md run` uses without `--protocol`: explicit TIP3P
/// with reaction field, SETTLE and 2 fs Langevin for a solvated box; implicit
/// OBC2 at 1 fs otherwise. Kept identical to `glysys-md`'s
/// `default_protocol`.
pub(crate) fn default_protocol(system: &ParameterizedSystem) -> SimulationProtocol {
    let explicit = system.report().waters > 0 && system.box_angstrom().iter().all(|v| *v > 0.0);
    SimulationProtocol {
        solvent: if explicit {
            SolventModel::Explicit
        } else {
            SolventModel::Implicit
        },
        constraints: if explicit {
            glysys_dynamics::ConstraintModel::Settle
        } else {
            glysys_dynamics::ConstraintModel::None
        },
        timestep_fs: if explicit { 2.0 } else { 1.0 },
        cutoff_angstrom: explicit.then_some(9.0),
        rf_dielectric: explicit.then_some(78.5),
        thermostat: if explicit {
            glysys_dynamics::Thermostat::Langevin
        } else {
            glysys_dynamics::Thermostat::VRescale
        },
        electrostatics: glysys_dynamics::ElectrostaticsModel::ReactionField,
        pressure_coupling: glysys_dynamics::PressureCoupling::MonteCarlo,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Nvt,
        ..SimulationProtocol::default()
    }
}

/// The protocol of GOTW-style `.mdp` files, in the order they run (an
/// optional minimisation first), as `glysys-md run --gromacs-mdp` reads them.
fn recipe(files: &[PathBuf]) -> anyhow::Result<SimulationProtocol> {
    let mut minimization = None;
    let mut stages = Vec::new();
    for (index, path) in files.iter().enumerate() {
        if path.extension().and_then(|s| s.to_str()) != Some("mdp") {
            anyhow::bail!("{}: a recipe file must be a .mdp file", path.display());
        }
        if gromacs::is_minimization(path)? {
            if index != 0 {
                anyhow::bail!("an energy-minimisation .mdp has to come first");
            }
            minimization = Some(gromacs::parse_minimization(path)?);
        } else {
            stages.push(gromacs::parse(path)?);
        }
    }
    gromacs::recipe(&stages, minimization.as_ref())
}

/// Resolve the protocol of a run: the default for the system (or the `.mdp`
/// recipe), with the top-level fields of `overrides_json` (camelCase keys, as
/// in protocol JSON) replacing the defaults, then run-time hydrogen mass
/// repartitioning as `glysys-md run --hmr FACTOR [--hmr-water BOOL]` sets it
/// (`hmr_water=None`: water too for the leap-frog integrator above 2 fs).
/// Returns the validated protocol as JSON.
#[pyfunction]
#[pyo3(signature = (system, overrides_json=None, mdp=Vec::new(), hmr=None, hmr_water=None))]
pub(crate) fn resolve_protocol(
    py: Python<'_>,
    system: &NativeSystem,
    overrides_json: Option<&str>,
    mdp: Vec<PathBuf>,
    hmr: Option<f64>,
    hmr_water: Option<bool>,
) -> PyResult<String> {
    if hmr.is_none() && hmr_water.is_some() {
        return Err(errors::invalid_option(py, "hmr_water needs hmr"));
    }
    let base = if mdp.is_empty() {
        default_protocol(&system.inner)
    } else {
        recipe(&mdp).map_err(|error| errors::invalid_option(py, format!("{error:#}")))?
    };
    let mut value = serde_json::to_value(&base)
        .map_err(|error| errors::invalid_option(py, error.to_string()))?;
    if let Some(overrides) = overrides_json {
        let overrides: serde_json::Value = serde_json::from_str(overrides)
            .map_err(|error| errors::invalid_option(py, format!("invalid protocol: {error}")))?;
        let Some(overrides) = overrides.as_object() else {
            return Err(errors::invalid_option(py, "a protocol must be a mapping"));
        };
        let fields = value
            .as_object_mut()
            .expect("protocol serializes as an object");
        for (key, entry) in overrides {
            fields.insert(key.clone(), entry.clone());
        }
    }
    let mut protocol: SimulationProtocol = serde_json::from_value(value)
        .map_err(|error| errors::invalid_option(py, format!("invalid protocol: {error}")))?;
    if let Some(factor) = hmr {
        protocol.set_mass_repartitioning(factor, hmr_water);
    }
    protocol
        .validate_for_native()
        .map_err(|error| errors::invalid_option(py, error.to_string()))?;
    serde_json::to_string(&protocol).map_err(|error| errors::invalid_option(py, error.to_string()))
}
