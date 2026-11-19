use std::collections::BTreeMap;

use crate::{BuildOptions, BuildWarning};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ResidueRef {
    pub chain: String,
    pub name: String,
    pub number: i32,
    pub insertion_code: Option<char>,
}

impl std::fmt::Display for ResidueRef {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{}/{}/{}{}",
            self.chain,
            self.name,
            self.number,
            self.insertion_code.unwrap_or(' ')
        )
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct GlycanReport {
    pub attachment_site: Option<String>,
    pub wurcs: String,
    pub glycam: Option<String>,
    pub residue_count: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct BuildReport {
    pub input_sha256: String,
    pub force_field_versions: BTreeMap<String, String>,
    pub output_sha256: BTreeMap<String, String>,
    pub options: BuildOptions,
    pub selected_model: u32,
    pub chains: Vec<String>,
    pub glycans: Vec<GlycanReport>,
    pub protonation_decisions: Vec<String>,
    pub unsupported_residues: Vec<ResidueRef>,
    pub missing_heavy_atoms: Vec<String>,
    pub warnings: Vec<BuildWarning>,
    pub solute_atoms: usize,
    pub total_atoms: usize,
    pub residues: usize,
    pub waters: usize,
    pub sodium_ions: usize,
    pub chloride_ions: usize,
    #[serde(default)]
    pub calcium_ions: usize,
    #[serde(default)]
    pub magnesium_ions: usize,
    pub solute_charge: f64,
    pub total_charge: f64,
    pub box_angstrom: [f64; 3],
    /// Closest contact of the solvated box as prepared, by the minimum image:
    /// two atoms of different molecules, or of a molecule and its periodic
    /// image. Pairs of solute atoms in the same image (the input's own
    /// geometry) are not included. Absent for a dry system.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_contact: Option<BoxContact>,
    /// The same for two heavy atoms; preparation refuses a box where it is
    /// under 2.2 Å.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_heavy_atom_contact: Option<BoxContact>,
    /// Mass density of the solvated box as prepared, in g/mL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_g_ml: Option<f64>,
    /// Hydrogen mass repartitioning, when the masses are repartitioned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_repartition: Option<crate::MassRepartitionReport>,
}

/// Two atoms of a prepared box and their minimum-image distance.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct BoxContact {
    pub distance_angstrom: f64,
    /// `chain:number residue atom` of each atom, e.g. `W:812 WAT O`.
    pub atoms: [String; 2],
}

pub(crate) fn force_field_versions() -> BTreeMap<String, String> {
    [
        ("source", "AmberTools 23.6"),
        ("protein", "Amber ff14SB"),
        (
            "carbohydrate",
            "GLYCAM06j-1 + GLYCAM-Web GLYCAM_06k_gmml2 additions",
        ),
        ("water", "Amber TIP3P"),
        ("ions", "Joung-Chetham Na+/Cl- for TIP3P"),
        ("nucleic_acids", "Amber OL15 DNA, OL3 RNA"),
        ("metal_ions", "Li-Merz 12-6 for TIP3P"),
        ("small_molecules", "OpenFF Sage 2.2.1, AM1-BCC"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .collect()
}
