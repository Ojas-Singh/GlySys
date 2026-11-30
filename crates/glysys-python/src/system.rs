//! Repair, inspection and preparation, and the prepared system itself.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use glysys::{
    BuildError, BuildOptions, FixOptions, ParameterizedSystem, StructureFixer, SystemBuilder, Vec3,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::json;

use crate::components::{self, ComponentNotes, ComponentSource};
use crate::energy::{self, EnergyModel};
use crate::errors;

/// Why a call failed, carried out of a GIL-free section.
pub(crate) enum Failure {
    Build(BuildError, Option<String>),
    Option(String),
}

impl Failure {
    pub(crate) fn into_pyerr(self, py: Python<'_>) -> PyErr {
        match self {
            Failure::Build(error, report) => errors::build_error(py, error, report),
            Failure::Option(message) => errors::invalid_option(py, message),
        }
    }
}

impl From<BuildError> for Failure {
    fn from(error: BuildError) -> Self {
        Failure::Build(error, None)
    }
}

fn notes_json(notes: &ComponentNotes) -> String {
    json!({
        "downloaded": notes.downloaded,
        "from_cache": notes.from_cache,
        "failed": notes.failed,
    })
    .to_string()
}

fn source(ccd: Vec<String>, offline: bool, ccd_cache: Option<PathBuf>) -> ComponentSource {
    ComponentSource {
        ccd,
        offline,
        cache: ccd_cache,
    }
}

fn parse_build_options(py: Python<'_>, options_json: &str) -> PyResult<BuildOptions> {
    serde_json::from_str(options_json).map_err(|error| {
        errors::invalid_option(py, format!("invalid preparation options: {error}"))
    })
}

fn parse_fix_options(py: Python<'_>, options_json: &str) -> PyResult<FixOptions> {
    serde_json::from_str(options_json)
        .map_err(|error| errors::invalid_option(py, format!("invalid repair options: {error}")))
}

/// The structured fields of a preparation error, for reports that record a
/// failure instead of raising it.
fn build_error_json(error: &BuildError) -> serde_json::Value {
    let mut value = json!({ "message": error.to_string() });
    let fields = value.as_object_mut().expect("object");
    let kind = match error {
        BuildError::UnsupportedResidue { residue, reason } => {
            fields.insert("residue".into(), json!(residue));
            fields.insert("reason".into(), json!(reason));
            "unsupported_residue"
        }
        BuildError::MissingHeavyAtoms { residue, atoms } => {
            fields.insert("residue".into(), json!(residue));
            fields.insert(
                "atoms".into(),
                json!(
                    atoms
                        .split(',')
                        .map(str::trim)
                        .filter(|atom| !atom.is_empty())
                        .collect::<Vec<_>>()
                ),
            );
            "missing_heavy_atoms"
        }
        BuildError::AmbiguousConnectivity(_) => "ambiguous_connectivity",
        BuildError::ForceField(_) => "force_field",
        BuildError::MissingParameter { .. } => "missing_parameter",
        BuildError::NonIntegralCharge(..) => "non_integral_charge",
        BuildError::Glycan(_) => "glycan",
        BuildError::InvalidPdb(_) => "invalid_pdb",
        BuildError::ModelNotFound(_) => "model_not_found",
        BuildError::InsufficientSolvent { .. } => "insufficient_solvent",
        BuildError::BoxContact(_) => "box_contact",
        BuildError::InvalidOption(_) => "invalid_option",
        BuildError::Read { .. } => "read",
        BuildError::Write { .. } => "write",
        BuildError::OutputExists(_) => "output_exists",
        BuildError::Serialization(_) => "serialization",
    };
    fields.insert("kind".into(), json!(kind));
    value
}

/// Errors after which an `inspect` of the same input lists the residues.
fn diagnosable(error: &BuildError) -> bool {
    matches!(
        error,
        BuildError::UnsupportedResidue { .. }
            | BuildError::MissingHeavyAtoms { .. }
            | BuildError::AmbiguousConnectivity(_)
            | BuildError::Glycan(_)
            | BuildError::MissingParameter { .. }
            | BuildError::ForceField(_)
    )
}

/// Repair a structure (`glysysbuilder fix`). Returns the fixed PDB text, the
/// report as JSON and what component loading did as JSON.
#[pyfunction]
#[pyo3(signature = (pdb, options_json, ccd=Vec::new(), offline=false, ccd_cache=None))]
pub(crate) fn fix(
    py: Python<'_>,
    pdb: String,
    options_json: &str,
    ccd: Vec<String>,
    offline: bool,
    ccd_cache: Option<PathBuf>,
) -> PyResult<(String, String, String)> {
    let options = parse_fix_options(py, options_json)?;
    let source = source(ccd, offline, ccd_cache);
    py.detach(move || -> Result<_, Failure> {
        let mut fixer = StructureFixer::new(options)?;
        let requests = fixer.component_requests(&pdb)?;
        let (library, notes) = components::library(requests, &source).map_err(Failure::Option)?;
        *fixer.components_mut() = library;
        let fixed = fixer.fix_pdb_str(&pdb)?;
        let report = serde_json::to_string(&fixed.report)
            .map_err(|error| Failure::Build(BuildError::Serialization(error.to_string()), None))?;
        Ok((fixed.pdb, report, notes_json(&notes)))
    })
    .map_err(|failure| failure.into_pyerr(py))
}

/// Inspect a structure without preparing it. Chemistry problems are
/// returned (as the `error` JSON), not raised.
///
/// Returns `(report_json | None, error_json | None, structure_json | None,
/// notes_json)`.
#[pyfunction]
#[pyo3(signature = (pdb, options_json, ccd=Vec::new(), offline=false, ccd_cache=None))]
pub(crate) fn inspect(
    py: Python<'_>,
    pdb: String,
    options_json: &str,
    ccd: Vec<String>,
    offline: bool,
    ccd_cache: Option<PathBuf>,
) -> PyResult<(Option<String>, Option<String>, Option<String>, String)> {
    let options = parse_build_options(py, options_json)?;
    let source = source(ccd, offline, ccd_cache);
    py.detach(move || -> Result<_, Failure> {
        let mut builder = SystemBuilder::new(options.clone())?;
        let requests = builder.component_requests(&pdb)?;
        let (library, notes) = components::library(requests, &source).map_err(Failure::Option)?;
        *builder.components_mut() = library;
        let structure = glysys::read_pdb_str(&pdb, &options).ok().map(|structure| {
            let residues: Vec<_> = structure
                .residues()
                .into_iter()
                .map(|residue| {
                    json!({
                        "chain": residue.id.chain,
                        "number": residue.id.number,
                        "insertion_code": residue.id.insertion_code.map(String::from),
                        "name": residue.name,
                        "atoms": residue.atoms.len(),
                    })
                })
                .collect();
            json!({
                "residues": residues,
                "metadata": structure.metadata(),
            })
            .to_string()
        });
        let (report, error) = match builder.inspect_pdb_str(&pdb) {
            Ok(report) => (
                Some(serde_json::to_string(&report).map_err(|error| {
                    Failure::Build(BuildError::Serialization(error.to_string()), None)
                })?),
                None,
            ),
            Err(error @ (BuildError::Read { .. } | BuildError::InvalidOption(_))) => {
                return Err(error.into());
            }
            Err(error) => (None, Some(build_error_json(&error).to_string())),
        };
        Ok((report, error, structure, notes_json(&notes)))
    })
    .map_err(|failure| failure.into_pyerr(py))
}

/// Parameterize, solvate and ionize a structure (`glysysbuilder prepare`).
#[pyfunction]
#[pyo3(signature = (pdb, options_json, ccd=Vec::new(), offline=false, ccd_cache=None))]
pub(crate) fn prepare(
    py: Python<'_>,
    pdb: String,
    options_json: &str,
    ccd: Vec<String>,
    offline: bool,
    ccd_cache: Option<PathBuf>,
) -> PyResult<(NativeSystem, String)> {
    let options = parse_build_options(py, options_json)?;
    let source = source(ccd, offline, ccd_cache);
    let (system, notes) = py
        .detach(move || -> Result<_, Failure> {
            let mut builder = SystemBuilder::new(options)?;
            let requests = builder.component_requests(&pdb)?;
            let (library, notes) =
                components::library(requests, &source).map_err(Failure::Option)?;
            *builder.components_mut() = library;
            match builder.prepare_pdb_str(&pdb) {
                Ok(system) => Ok((system, notes)),
                Err(error) => {
                    // The inspect report names every residue at fault, where
                    // the error names the first. After a repair the raw input
                    // is not what failed, so it is not inspected.
                    let report = (!builder.options().repair && diagnosable(&error))
                        .then(|| builder.inspect_pdb_str(&pdb).ok())
                        .flatten()
                        .and_then(|report| serde_json::to_string(&report).ok());
                    Err(Failure::Build(error, report))
                }
            }
        })
        .map_err(|failure| failure.into_pyerr(py))?;
    Ok((NativeSystem::new(system), notes_json(&notes)))
}

/// Default preparation options as JSON (`BuildOptions::default()`).
#[pyfunction]
pub(crate) fn default_build_options() -> String {
    serde_json::to_string(&BuildOptions::default()).expect("options serialize")
}

/// Default repair options as JSON (`FixOptions::default()`).
#[pyfunction]
pub(crate) fn default_fix_options() -> String {
    serde_json::to_string(&FixOptions::default()).expect("options serialize")
}

/// PDB text of an entry from the RCSB (cached). Returns `(text, cached)`.
#[pyfunction]
#[pyo3(signature = (pdb_id, cache=None, offline=false))]
pub(crate) fn fetch_pdb(
    py: Python<'_>,
    pdb_id: String,
    cache: Option<PathBuf>,
    offline: bool,
) -> PyResult<(String, bool)> {
    py.detach(move || components::fetch_pdb(&pdb_id, cache, offline))
        .map_err(|message| errors::io_error(py, message, None))
}

/// A prepared, parameterized system (the in-memory form of a bundle).
/// Immutable: coordinate updates return a new object.
#[pyclass(frozen, module = "glysys._native")]
pub struct NativeSystem {
    pub(crate) inner: Arc<ParameterizedSystem>,
}

impl NativeSystem {
    pub(crate) fn new(system: ParameterizedSystem) -> Self {
        Self {
            inner: Arc::new(system),
        }
    }
}

pub(crate) fn positions_from_array(
    py: Python<'_>,
    array: &PyReadonlyArray2<'_, f64>,
    atoms: usize,
) -> PyResult<Vec<Vec3>> {
    let shape = array.shape();
    if shape != [atoms, 3] {
        return Err(errors::invalid_option(
            py,
            format!("expected positions of shape ({atoms}, 3), received {shape:?}"),
        ));
    }
    let values = array.as_slice().map_err(|_| {
        errors::invalid_option(py, "positions must be a C-contiguous float64 array")
    })?;
    let (rows, _) = values.as_chunks::<3>();
    Ok(rows.iter().map(|&[x, y, z]| Vec3 { x, y, z }).collect())
}

pub(crate) fn positions_array<'py>(
    py: Python<'py>,
    positions: &[Vec3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let flat: Vec<f64> = positions.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    flat.into_pyarray(py).reshape([positions.len(), 3])
}

/// A copy of `system` with new coordinates and, if it changed (a barostat),
/// a new periodic box. The box is not settable through the library API, so a
/// changed box goes through the lossless snapshot.
pub(crate) fn with_state(
    system: &ParameterizedSystem,
    coordinates: &[Vec3],
    box_angstrom: [f64; 3],
) -> Result<ParameterizedSystem, BuildError> {
    let mut updated = if box_angstrom == system.box_angstrom() {
        system.clone()
    } else {
        let mut snapshot: serde_json::Value = serde_json::from_str(&system.snapshot_json()?)
            .map_err(|error| BuildError::Serialization(error.to_string()))?;
        snapshot["system"]["box_angstrom"] = json!(box_angstrom);
        snapshot["report"]["box_angstrom"] = json!(box_angstrom);
        ParameterizedSystem::from_snapshot_json(&snapshot.to_string())?
    };
    updated.set_coordinates(coordinates)?;
    Ok(updated)
}

#[pymethods]
impl NativeSystem {
    /// Load a lossless `system.snapshot.json`.
    #[staticmethod]
    fn from_snapshot(py: Python<'_>, json: String) -> PyResult<Self> {
        py.detach(move || ParameterizedSystem::from_snapshot_json(&json))
            .map(Self::new)
            .map_err(|error| errors::build_error(py, error, None))
    }

    fn snapshot_json(&self, py: Python<'_>) -> PyResult<String> {
        let system = self.inner.clone();
        py.detach(move || system.snapshot_json())
            .map_err(|error| errors::build_error(py, error, None))
    }

    /// Every bundle file as text, keyed by file name (with `manifest.json`).
    fn bundle(&self, py: Python<'_>) -> PyResult<BTreeMap<String, String>> {
        let system = self.inner.clone();
        py.detach(move || system.bundle_strings())
            .map_err(|error| errors::build_error(py, error, None))
    }

    #[pyo3(signature = (directory, overwrite=false))]
    fn write_bundle(&self, py: Python<'_>, directory: PathBuf, overwrite: bool) -> PyResult<()> {
        let system = self.inner.clone();
        py.detach(move || {
            if overwrite && !system.report.options.overwrite {
                let mut copy = (*system).clone();
                copy.report.options.overwrite = true;
                copy.write_bundle(&directory)
            } else {
                system.write_bundle(&directory)
            }
        })
        .map_err(|error| errors::build_error(py, error, None))
    }

    fn prmtop(&self, py: Python<'_>) -> PyResult<String> {
        let system = self.inner.clone();
        py.detach(move || glysys::io::amber::to_prmtop(&system))
            .map_err(|error| errors::build_error(py, error, None))
    }

    fn inpcrd(&self, py: Python<'_>) -> String {
        let system = self.inner.clone();
        py.detach(move || glysys::io::amber::to_inpcrd(&system))
    }

    fn gromacs_top(&self, py: Python<'_>) -> String {
        let system = self.inner.clone();
        py.detach(move || glysys::io::gromacs::to_topology(&system))
    }

    fn gro(&self, py: Python<'_>) -> String {
        let system = self.inner.clone();
        py.detach(move || glysys::io::gromacs::to_gro(&system))
    }

    fn pdb(&self, py: Python<'_>) -> String {
        let system = self.inner.clone();
        py.detach(move || system.pdb_string())
    }

    fn report_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.report())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.metadata())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.atom_count()
    }

    #[getter]
    fn n_solute_atoms(&self) -> usize {
        self.inner.solute_atom_count()
    }

    #[getter]
    fn n_residues(&self) -> usize {
        self.inner.residues().len()
    }

    #[getter]
    fn box_angstrom(&self) -> [f64; 3] {
        self.inner.box_angstrom()
    }

    #[getter]
    fn charge(&self) -> f64 {
        self.inner.atoms().iter().map(|atom| atom.charge()).sum()
    }

    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        positions_array(py, &self.inner.coordinates())
    }

    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self.inner.atoms().iter().map(|a| a.charge()).collect();
        values.into_pyarray(py)
    }

    fn masses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self.inner.atoms().iter().map(|a| a.mass()).collect();
        values.into_pyarray(py)
    }

    fn lj_radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self
            .inner
            .atoms()
            .iter()
            .map(|a| a.lennard_jones_radius())
            .collect();
        values.into_pyarray(py)
    }

    fn lj_epsilons<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self
            .inner
            .atoms()
            .iter()
            .map(|a| a.lennard_jones_epsilon())
            .collect();
        values.into_pyarray(py)
    }

    fn elements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        let values: Vec<i32> = self
            .inner
            .atoms()
            .iter()
            .map(|a| i32::from(a.element()))
            .collect();
        values.into_pyarray(py)
    }

    fn residue_index<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let values: Vec<i64> = self
            .inner
            .atoms()
            .iter()
            .map(|a| a.residue_index() as i64)
            .collect();
        values.into_pyarray(py)
    }

    fn atom_names(&self) -> Vec<String> {
        self.inner
            .atoms()
            .iter()
            .map(|a| a.name().to_string())
            .collect()
    }

    fn atom_types(&self) -> Vec<String> {
        self.inner
            .atoms()
            .iter()
            .map(|a| a.atom_type().to_string())
            .collect()
    }

    fn residue_names(&self) -> Vec<String> {
        self.inner
            .residues()
            .iter()
            .map(|r| r.name().to_string())
            .collect()
    }

    fn residue_numbers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let values: Vec<i64> = self
            .inner
            .residues()
            .iter()
            .map(|r| i64::from(r.number()))
            .collect();
        values.into_pyarray(py)
    }

    fn insertion_codes(&self) -> Vec<String> {
        self.inner
            .residues()
            .iter()
            .map(|r| r.insertion_code().map(String::from).unwrap_or_default())
            .collect()
    }

    fn chain_ids(&self) -> Vec<String> {
        self.inner
            .residues()
            .iter()
            .map(|r| r.chain().to_string())
            .collect()
    }

    fn residue_starts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let values: Vec<i64> = self
            .inner
            .residues()
            .iter()
            .map(|r| r.atom_range().start as i64)
            .collect();
        values.into_pyarray(py)
    }

    fn bonds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let flat: Vec<i64> = self
            .inner
            .bonds()
            .iter()
            .flat_map(|bond| bond.atoms().map(|atom| atom as i64))
            .collect();
        let count = flat.len() / 2;
        flat.into_pyarray(py).reshape([count, 2])
    }

    /// Topology term counts: bonds, angles, proper and improper torsions.
    fn term_counts(&self) -> BTreeMap<&'static str, usize> {
        let dihedrals = self.inner.dihedrals();
        let impropers = dihedrals.iter().filter(|d| d.is_improper()).count();
        BTreeMap::from([
            ("bonds", self.inner.bonds().len()),
            ("angles", self.inner.angles().len()),
            ("proper_torsions", dihedrals.len() - impropers),
            ("improper_torsions", impropers),
        ])
    }

    fn with_positions(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Self> {
        let coordinates = positions_from_array(py, &positions, self.inner.atom_count())?;
        let mut system = (*self.inner).clone();
        system
            .set_coordinates(&coordinates)
            .map_err(|error| errors::build_error(py, error, None))?;
        Ok(Self::new(system))
    }

    /// The solute alone: no water, ions or periodic box.
    fn solute(&self, py: Python<'_>) -> Self {
        let system = self.inner.clone();
        Self::new(py.detach(move || system.solute()))
    }

    /// Potential energy (kcal/mol) by term, and optionally the gradient
    /// (kcal/mol/Å). `model` is `vacuum`, `obc2`, `rf` or `pme`.
    #[pyo3(signature = (
        model,
        cutoff=9.0,
        rf_dielectric=78.5,
        dispersion_correction=false,
        positions=None,
        gradient=false,
        ewald_tolerance=1e-5,
        fourier_spacing=1.2,
        pme_order=4,
        threads=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn energy<'py>(
        &self,
        py: Python<'py>,
        model: &str,
        cutoff: f64,
        rf_dielectric: f64,
        dispersion_correction: bool,
        positions: Option<PyReadonlyArray2<'_, f64>>,
        gradient: bool,
        ewald_tolerance: f64,
        fourier_spacing: f64,
        pme_order: usize,
        threads: Option<usize>,
    ) -> PyResult<(Bound<'py, PyDict>, Option<Bound<'py, PyArray2<f64>>>)> {
        let model = match model {
            "vacuum" => EnergyModel::Vacuum,
            "obc2" => EnergyModel::Obc2,
            "rf" => EnergyModel::ReactionField {
                cutoff,
                dielectric: rf_dielectric,
            },
            "pme" => EnergyModel::Pme {
                cutoff,
                ewald_tolerance,
                fourier_spacing,
                order: pme_order,
            },
            other => {
                return Err(errors::invalid_option(
                    py,
                    format!("unknown energy model {other:?}; use vacuum, obc2, rf or pme"),
                ));
            }
        };
        let coordinates = match positions {
            Some(array) => positions_from_array(py, &array, self.inner.atom_count())?,
            None => self.inner.coordinates(),
        };
        let pool = crate::thread_pool(py, threads)?;
        let system = self.inner.clone();
        let (components, gradients) = py
            .detach(move || {
                let run = || {
                    energy::evaluate(
                        &system,
                        &coordinates,
                        model,
                        dispersion_correction,
                        gradient,
                    )
                };
                match &pool {
                    Some(pool) => pool.install(run),
                    None => run(),
                }
            })
            .map_err(|error| error.into_pyerr(py))?;
        let dict = PyDict::new(py);
        for (name, value) in energy::component_entries(&components) {
            dict.set_item(name, value)?;
        }
        // ff19SB: the CMAP term (absent for systems without CMAP terms)
        if !self.inner.cmaps().is_empty() {
            dict.set_item("cmap", components.cmap)?;
        }
        dict.set_item("total", components.total())?;
        let gradients = match gradients {
            Some(values) if gradient => Some(positions_array(py, &values)?),
            _ => None,
        };
        Ok((dict, gradients))
    }

    /// The mesh Ewald settings `energy(model="pme")` derives for this box.
    #[pyo3(signature = (cutoff=9.0, ewald_tolerance=1e-5, fourier_spacing=1.2, pme_order=4))]
    fn pme_parameters(
        &self,
        py: Python<'_>,
        cutoff: f64,
        ewald_tolerance: f64,
        fourier_spacing: f64,
        pme_order: usize,
    ) -> PyResult<(f64, [usize; 3], usize)> {
        let parameters = energy::pme_parameters(
            &self.inner,
            cutoff,
            ewald_tolerance,
            fourier_spacing,
            pme_order,
        )
        .map_err(|error| error.into_pyerr(py))?;
        Ok((
            parameters.alpha_per_angstrom,
            parameters.grid,
            parameters.interpolation_order,
        ))
    }
}
