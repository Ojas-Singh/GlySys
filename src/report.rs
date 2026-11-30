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

#[derive(Clone, serde::Serialize, serde::Deserialize, PartialEq)]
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

/// The derived layout, except that the box check and hydrogen mass
/// repartitioning fields (`closest_contact`, `closest_heavy_atom_contact`,
/// `density_g_ml`, `mass_repartition`) are shown only when present: the
/// dynamics checkpoints hash this text (see the `Debug` of
/// [`crate::BuildOptions`]), and a system prepared by an earlier build has
/// none of them.
impl std::fmt::Debug for BuildReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("BuildReport");
        out.field("input_sha256", &self.input_sha256)
            .field("force_field_versions", &self.force_field_versions)
            .field("output_sha256", &self.output_sha256)
            .field("options", &self.options)
            .field("selected_model", &self.selected_model)
            .field("chains", &self.chains)
            .field("glycans", &self.glycans)
            .field("protonation_decisions", &self.protonation_decisions)
            .field("unsupported_residues", &self.unsupported_residues)
            .field("missing_heavy_atoms", &self.missing_heavy_atoms)
            .field("warnings", &self.warnings)
            .field("solute_atoms", &self.solute_atoms)
            .field("total_atoms", &self.total_atoms)
            .field("residues", &self.residues)
            .field("waters", &self.waters)
            .field("sodium_ions", &self.sodium_ions)
            .field("chloride_ions", &self.chloride_ions)
            .field("calcium_ions", &self.calcium_ions)
            .field("magnesium_ions", &self.magnesium_ions)
            .field("solute_charge", &self.solute_charge)
            .field("total_charge", &self.total_charge)
            .field("box_angstrom", &self.box_angstrom);
        if let Some(contact) = &self.closest_contact {
            out.field("closest_contact", contact);
        }
        if let Some(contact) = &self.closest_heavy_atom_contact {
            out.field("closest_heavy_atom_contact", contact);
        }
        if let Some(density) = &self.density_g_ml {
            out.field("density_g_ml", density);
        }
        if let Some(repartition) = &self.mass_repartition {
            out.field("mass_repartition", repartition);
        }
        out.finish()
    }
}

/// Two atoms of a prepared box and their minimum-image distance.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct BoxContact {
    pub distance_angstrom: f64,
    /// `chain:number residue atom` of each atom, e.g. `W:812 WAT O`.
    pub atoms: [String; 2],
}

/// The carbohydrate force field of a system with a C-mannosylated tryptophan also names the
/// library and parameter file of the link (the same text for every such system; a system
/// without one keeps the text of [`force_field_versions`]).
pub(crate) fn name_c_mannosyl_files(versions: &mut BTreeMap<String, String>) {
    if let Some(carbohydrate) = versions.get_mut("carbohydrate") {
        carbohydrate.push_str(
            " + C-mannosyl tryptophan (TRC, ChA: data/amber/lib/cman_trp.lib; the CW-Cg lines of data/amber/parm/frcmod.cman_trp)",
        );
    }
}

pub(crate) fn force_field_versions(options: &crate::BuildOptions) -> BTreeMap<String, String> {
    use crate::{ProteinForceField, WaterModel};
    let water = options.water_model.label();
    let (ions, metal_ions) = match options.water_model {
        WaterModel::Tip3p | WaterModel::Spce | WaterModel::Tip4pew => (
            format!("Joung-Chetham Na+/Cl- for {water}"),
            format!("Li-Merz 12-6 for {water}"),
        ),
        // frcmod.ionslm_126_opc(3): HFE set (Sengupta et al. 2021) for
        // monovalent ions, CM set (Li et al. 2020) for the others
        WaterModel::Opc | WaterModel::Opc3 => (
            format!("Li-Merz 12-6 HFE Na+/Cl- for {water}"),
            format!("Li-Merz 12-6 CM for {water}"),
        ),
    };
    let source = if options.protein_force_field == ProteinForceField::Ff14sb
        && options.water_model == WaterModel::Tip3p
    {
        "AmberTools 23.6".to_string()
    } else {
        "AmberTools 23.6; ff19SB and the OPC, OPC3, SPC/E and TIP4P-Ew files from AmberTools 24.8"
            .to_string()
    };
    [
        ("source", source),
        (
            "protein",
            format!("Amber {}", options.protein_force_field.label()),
        ),
        (
            "carbohydrate",
            "GLYCAM06j-1 + GLYCAM-Web GLYCAM_06k_gmml2 additions".to_string(),
        ),
        ("water", format!("Amber {water}")),
        ("ions", ions),
        ("nucleic_acids", "Amber OL15 DNA, OL3 RNA".to_string()),
        ("metal_ions", metal_ions),
        ("small_molecules", "OpenFF Sage 2.2.1, AM1-BCC".to_string()),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect()
}
