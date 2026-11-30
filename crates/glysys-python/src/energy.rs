//! Single-point energies and gradients through `glysys-energy`, with the
//! same Hamiltonians the dynamics engine integrates.

use glysys::{ParameterizedSystem, Vec3};
use glysys_energy::pbc::{BoxVectors, PbcForceField, PbcNeighborList, ReactionField};
use glysys_energy::pme::{PmeEngine, PmeParameters};
use glysys_energy::{EnergyComponents, EnergyError, EnergyEvaluator, EnergyOptions, Obc2Options};
use pyo3::prelude::*;

use crate::errors;

#[derive(Debug, Clone, Copy)]
pub(crate) enum EnergyModel {
    /// No cutoff, no periodicity, dielectric 1.
    Vacuum,
    /// Vacuum plus OBC2 generalized Born and the surface term (the implicit
    /// dynamics model).
    Obc2,
    /// Periodic cutoff with reaction field (the default explicit model).
    ReactionField { cutoff: f64, dielectric: f64 },
    /// Periodic smooth particle-mesh Ewald.
    Pme {
        cutoff: f64,
        ewald_tolerance: f64,
        fourier_spacing: f64,
        order: usize,
    },
}

pub(crate) enum EnergyFailure {
    Energy(EnergyError),
    Option(String),
}

impl From<EnergyError> for EnergyFailure {
    fn from(error: EnergyError) -> Self {
        EnergyFailure::Energy(error)
    }
}

impl EnergyFailure {
    pub(crate) fn into_pyerr(self, py: Python<'_>) -> PyErr {
        match self {
            EnergyFailure::Energy(error) => errors::energy_error(py, error),
            EnergyFailure::Option(message) => errors::invalid_option(py, message),
        }
    }
}

/// Term names in the order they are reported.
pub(crate) fn component_entries(components: &EnergyComponents) -> [(&'static str, f64); 10] {
    [
        ("bonds", components.bonds),
        ("angles", components.angles),
        ("proper_torsions", components.proper_torsions),
        ("improper_torsions", components.improper_torsions),
        ("van_der_waals", components.van_der_waals),
        ("electrostatics", components.electrostatics),
        ("generalized_born", components.generalized_born),
        ("surface_area", components.surface_area),
        ("restraints", components.restraints),
        ("dispersion_correction", components.dispersion_correction),
    ]
}

fn periodic_box(system: &ParameterizedSystem) -> Result<BoxVectors, EnergyFailure> {
    if system.box_angstrom().iter().any(|edge| *edge <= 0.0) {
        return Err(EnergyFailure::Option(
            "this model needs a periodic box; the system has none (prepared with water=False?)"
                .into(),
        ));
    }
    Ok(BoxVectors::from_system(system)?)
}

pub(crate) fn pme_parameters(
    system: &ParameterizedSystem,
    cutoff: f64,
    ewald_tolerance: f64,
    fourier_spacing: f64,
    order: usize,
) -> Result<PmeParameters, EnergyFailure> {
    let box_vectors = periodic_box(system)?;
    Ok(PmeParameters::for_box(
        &box_vectors,
        cutoff,
        ewald_tolerance,
        fourier_spacing,
        order,
    )?)
}

pub(crate) fn evaluate(
    system: &ParameterizedSystem,
    coordinates: &[Vec3],
    model: EnergyModel,
    dispersion_correction: bool,
    gradient: bool,
) -> Result<(EnergyComponents, Option<Vec<Vec3>>), EnergyFailure> {
    // Extra points follow their water: place them before the pair lists.
    let placed = glysys_energy::cmap::place_virtual_sites(system, coordinates);
    let coordinates = placed.as_deref().unwrap_or(coordinates);
    match model {
        EnergyModel::Vacuum | EnergyModel::Obc2 => {
            if dispersion_correction {
                return Err(EnergyFailure::Option(
                    "the dispersion correction applies to periodic models (rf, pme) only".into(),
                ));
            }
            let options = EnergyOptions {
                cutoff: None,
                dielectric: 1.0,
                obc2: matches!(model, EnergyModel::Obc2).then(Obc2Options::default),
                ..EnergyOptions::default()
            };
            let evaluator = EnergyEvaluator::new(system, options)?;
            let result = if gradient {
                evaluator.energy_and_gradient(coordinates)?
            } else {
                evaluator.energy(coordinates)?
            };
            Ok((result.components, result.gradients))
        }
        EnergyModel::ReactionField { cutoff, dielectric } => {
            let box_vectors = periodic_box(system)?;
            let field = PbcForceField::new(system, Vec::new())?;
            let wrapped: Vec<Vec3> = coordinates.iter().map(|p| box_vectors.wrap(*p)).collect();
            let pairs = PbcNeighborList::build(&wrapped, &box_vectors, cutoff, 0.0)?;
            let backend = ReactionField::new(cutoff, dielectric)?;
            let result = field.evaluate_with_dispersion(
                coordinates,
                &box_vectors,
                &pairs.pairs,
                &backend,
                cutoff,
                dispersion_correction,
            )?;
            Ok((result.components, Some(result.gradients)))
        }
        EnergyModel::Pme {
            cutoff,
            ewald_tolerance,
            fourier_spacing,
            order,
        } => {
            let box_vectors = periodic_box(system)?;
            let parameters = PmeParameters::for_box(
                &box_vectors,
                cutoff,
                ewald_tolerance,
                fourier_spacing,
                order,
            )?;
            let mut engine = PmeEngine::new(system, parameters)?;
            let field = PbcForceField::new(system, Vec::new())?;
            let wrapped: Vec<Vec3> = coordinates.iter().map(|p| box_vectors.wrap(*p)).collect();
            let pairs = PbcNeighborList::build(&wrapped, &box_vectors, cutoff, 0.0)?;
            let mut result =
                field.evaluate_pme(&mut engine, coordinates, &box_vectors, &pairs.pairs, cutoff)?;
            if dispersion_correction {
                result.components.dispersion_correction =
                    field.dispersion_coefficient(cutoff)? / box_vectors.volume();
            }
            Ok((result.components, Some(result.gradients)))
        }
    }
}
