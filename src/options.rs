use std::collections::BTreeMap;
use std::path::Path;

use crate::{BuildError, Result};

/// The cation that neutralizes a negatively charged solute.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Counterion {
    /// Na+, with the NaCl.
    #[default]
    Sodium,
    /// One Ca2+ per two charges (an odd charge leaves one Na+), e.g. a calcium
    /// salt of heparin.
    Calcium,
    /// One Mg2+ per two charges, as `Calcium`.
    Magnesium,
}

/// A versioned, mutually compatible force-field combination.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ForceFieldProfile {
    /// Amber ff14SB + GLYCAM06j-1 + TIP3P + Joung-Chetham monovalent ions.
    #[default]
    Ff14sbGlycam06j1Tip3p,
}

/// Which mmCIF identifiers name chains, residues and atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MmcifIdentifiers {
    /// Author identifiers (`auth_asym_id`, `auth_seq_id`, `pdbx_PDB_ins_code`,
    /// `auth_comp_id`, `auth_atom_id`): what the PDB-format file shows.
    #[default]
    Auth,
    /// Label identifiers (`label_asym_id`, `label_seq_id`, `label_comp_id`,
    /// `label_atom_id`). Residues without a `label_seq_id` (ligands, water)
    /// keep their author number and insertion code.
    Label,
}

/// File format of a structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructureFormat {
    /// PDB (fixed columns).
    Pdb,
    /// PDBx/mmCIF.
    Mmcif,
}

impl StructureFormat {
    /// The format of structure text: mmCIF when its first line that is not
    /// blank or a comment opens a CIF data block (`data_`), PDB otherwise.
    pub fn of_text(text: &str) -> Self {
        if crate::cif::looks_like_cif(text) {
            Self::Mmcif
        } else {
            Self::Pdb
        }
    }

    /// The format a file name asks for: `.cif`/`.mmcif` and `.pdb`/`.ent`,
    /// each also gzipped (`.cif.gz`); `None` for anything else.
    pub fn from_path(path: impl AsRef<Path>) -> Option<Self> {
        let name = path.as_ref().file_name()?.to_str()?.to_ascii_lowercase();
        let name = name.strip_suffix(".gz").unwrap_or(&name);
        let extension = name.rsplit_once('.')?.1;
        match extension {
            "cif" | "mmcif" | "bcif" => Some(Self::Mmcif),
            "pdb" | "ent" => Some(Self::Pdb),
            _ => None,
        }
    }

    /// The usual file extension, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Pdb => "pdb",
            Self::Mmcif => "cif",
        }
    }
}

/// The Amber protein force field (`leaprc.protein.*`).
#[derive(
    Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq, Hash,
)]
#[serde(rename_all = "lowercase")]
pub enum ProteinForceField {
    /// ff14SB (`parm10.dat`, `frcmod.ff14SB`, `amino12.lib`).
    #[default]
    Ff14sb,
    /// ff19SB (`parm19.dat`, `frcmod.ff19SB` with its residue-specific CMAP
    /// terms, `amino19.lib`); its authors recommend OPC water.
    Ff19sb,
}

impl ProteinForceField {
    /// The name the force field is published under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Ff14sb => "ff14SB",
            Self::Ff19sb => "ff19SB",
        }
    }
}

/// The explicit water model (`leaprc.water.*`) and the ion parameters
/// AmberTools loads with it.
#[derive(
    Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq, Hash,
)]
#[serde(rename_all = "lowercase")]
pub enum WaterModel {
    /// TIP3P (Joung-Cheatham Na+/Cl-, Li/Merz 12-6 for multivalent ions).
    #[default]
    Tip3p,
    /// OPC, four sites: the negative charge sits on a massless extra point.
    Opc,
    /// OPC3, three sites.
    Opc3,
    /// TIP4P-Ew, four sites.
    Tip4pew,
    /// SPC/E, three sites.
    Spce,
}

impl WaterModel {
    /// The name the model is published under.
    pub fn label(self) -> &'static str {
        match self {
            Self::Tip3p => "TIP3P",
            Self::Opc => "OPC",
            Self::Opc3 => "OPC3",
            Self::Tip4pew => "TIP4P-Ew",
            Self::Spce => "SPC/E",
        }
    }

    /// Four-site models carry a massless extra point (Amber `EP`).
    pub fn has_extra_point(self) -> bool {
        matches!(self, Self::Opc | Self::Tip4pew)
    }
}

/// Explicit states keyed as `CHAIN:RESID[ICODE]`, for example `A:42=HID`.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ProtonationOverrides {
    #[serde(default)]
    pub residues: BTreeMap<String, String>,
}

/// Reproducible system-building options.
#[derive(Clone, serde::Serialize, serde::Deserialize, PartialEq)]
#[serde(default)]
pub struct BuildOptions {
    pub profile: ForceFieldProfile,
    /// Minimum solute-to-box-face distance in Å.
    pub padding_angstrom: f64,
    /// NaCl concentration in mol/L of the bath the box is in equilibrium with
    /// (ion counts by the SLTCAP rule; for a neutral solute, the concentration
    /// in its water).
    pub salt_molar: f64,
    /// CaCl2 concentration in mol/L, added to the NaCl: each Ca2+ (Li/Merz 12-6)
    /// comes with two Cl-, counted from the water like the NaCl.
    pub cacl2_molar: f64,
    /// MgCl2 concentration in mol/L, as `cacl2_molar`.
    pub mgcl2_molar: f64,
    /// The cation that neutralizes a negatively charged solute. With Ca2+ or
    /// Mg2+ the NaCl and the divalent salts are counted as for the neutralized
    /// solute; a positive solute is neutralized by Cl- whatever this is.
    pub counterion: Counterion,
    /// Electronic continuum correction (prosECCo75 conventions): the bath ions
    /// get the prosECCo75 scaled-charge ions (Na_s, Cl_s, Ca_s, Mg_ss) and every
    /// charged carbohydrate group carries 0.75 of its charge. Proteins are not
    /// scaled.
    pub ecc: bool,
    /// Add a periodic TIP3P water box.
    pub add_water: bool,
    /// Add ions: neutral overall, at the requested salt concentration.
    pub add_ions: bool,
    pub seed: u64,
    pub model: u32,
    pub altloc: Option<char>,
    /// Identifiers read from mmCIF input: author (as the PDB file shows,
    /// the default) or label.
    pub mmcif_identifiers: MmcifIdentifiers,
    pub protonation: ProtonationOverrides,
    pub overwrite: bool,
    /// Repair the structure first with the structure fixer (missing atoms,
    /// internal gaps, modified residues, hydrogens), removing crystal water.
    pub repair: bool,
    /// Hydrogen mass repartitioning: every hydrogen carries this multiple of
    /// 1.008 Da, taken from the heavy atom it is bonded to (3 gives 3.024 Da
    /// and allows a 4 fs time step). 1 leaves the masses alone.
    #[serde(skip_serializing_if = "is_one")]
    pub mass_repartition_factor: f64,
    /// Repartition the water hydrogens too, as GROMACS'
    /// `mass-repartition-factor` does. ParmEd's `HMassRepartition` and the
    /// default leave water alone.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mass_repartition_water: bool,
    /// The protein force field (ff14SB unless asked otherwise).
    #[serde(skip_serializing_if = "is_default")]
    pub protein_force_field: ProteinForceField,
    /// The explicit water model of the box (TIP3P unless asked otherwise).
    #[serde(skip_serializing_if = "is_default")]
    pub water_model: WaterModel,
    /// Accept an amino acid bonded to no other residue, as a piece cut out of
    /// a protein can leave one. No Amber library has a template with both
    /// termini, so it gets the N-terminal one, whose carbonyl carbon then has
    /// no OXT (a `lone_residue` warning names it); without this it is
    /// refused. For energies of a cut-out region, not for simulating one.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub lone_residues: bool,
}

fn is_one(value: &f64) -> bool {
    *value == 1.0
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// The derived layout, except that the hydrogen mass repartitioning options
/// are left out while they hold the value every earlier build had. The
/// dynamics checkpoints hash the `Debug` text of their system
/// (`glysys-dynamics` fingerprints), so this text is part of the checkpoint
/// format: a box prepared, and a checkpoint written, by an earlier build
/// still resumes. An option added later goes last and is shown only when it
/// differs from its default.
impl std::fmt::Debug for BuildOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("BuildOptions");
        out.field("profile", &self.profile)
            .field("padding_angstrom", &self.padding_angstrom)
            .field("salt_molar", &self.salt_molar)
            .field("cacl2_molar", &self.cacl2_molar)
            .field("mgcl2_molar", &self.mgcl2_molar)
            .field("counterion", &self.counterion)
            .field("ecc", &self.ecc)
            .field("add_water", &self.add_water)
            .field("add_ions", &self.add_ions)
            .field("seed", &self.seed)
            .field("model", &self.model)
            .field("altloc", &self.altloc)
            .field("protonation", &self.protonation)
            .field("overwrite", &self.overwrite)
            .field("repair", &self.repair);
        if !is_one(&self.mass_repartition_factor) || self.mass_repartition_water {
            out.field("mass_repartition_factor", &self.mass_repartition_factor)
                .field("mass_repartition_water", &self.mass_repartition_water);
        }
        if self.mmcif_identifiers != MmcifIdentifiers::Auth {
            out.field("mmcif_identifiers", &self.mmcif_identifiers);
        }
        if !is_default(&self.protein_force_field) {
            out.field("protein_force_field", &self.protein_force_field);
        }
        if !is_default(&self.water_model) {
            out.field("water_model", &self.water_model);
        }
        if self.lone_residues {
            out.field("lone_residues", &self.lone_residues);
        }
        out.finish()
    }
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            profile: ForceFieldProfile::default(),
            padding_angstrom: 12.0,
            salt_molar: 0.15,
            cacl2_molar: 0.0,
            mgcl2_molar: 0.0,
            counterion: Counterion::Sodium,
            ecc: false,
            add_water: true,
            add_ions: true,
            seed: 0,
            model: 1,
            altloc: None,
            mmcif_identifiers: MmcifIdentifiers::Auth,
            protonation: ProtonationOverrides::default(),
            overwrite: false,
            repair: false,
            mass_repartition_factor: 1.0,
            mass_repartition_water: false,
            protein_force_field: ProteinForceField::default(),
            water_model: WaterModel::default(),
            lone_residues: false,
        }
    }
}

impl BuildOptions {
    /// Load options from TOML or JSON, selected by the `.toml`/`.json` suffix.
    pub fn from_config_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        match path.extension().and_then(|value| value.to_str()) {
            Some(extension) if extension.eq_ignore_ascii_case("json") => Self::from_json_file(path),
            Some(extension) if extension.eq_ignore_ascii_case("toml") => Self::from_toml_file(path),
            _ => Err(BuildError::InvalidOption(format!(
                "{}: config file must use .toml or .json",
                path.display()
            ))),
        }
    }

    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let contents =
            std::fs::read_to_string(path).map_err(crate::error::read_error(path.to_path_buf()))?;
        toml::from_str(&contents)
            .map_err(|error| BuildError::InvalidOption(format!("{}: {error}", path.display())))
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let contents =
            std::fs::read_to_string(path).map_err(crate::error::read_error(path.to_path_buf()))?;
        serde_json::from_str(&contents)
            .map_err(|error| BuildError::InvalidOption(format!("{}: {error}", path.display())))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if !self.padding_angstrom.is_finite() || self.padding_angstrom <= 0.0 {
            return Err(BuildError::InvalidOption(
                "padding must be a positive finite value".into(),
            ));
        }
        for (name, molar) in [("CaCl2", self.cacl2_molar), ("MgCl2", self.mgcl2_molar)] {
            if !molar.is_finite() || molar < 0.0 {
                return Err(BuildError::InvalidOption(format!(
                    "{name} concentration must be non-negative and finite"
                )));
            }
        }
        if !self.salt_molar.is_finite() || self.salt_molar < 0.0 {
            return Err(BuildError::InvalidOption(
                "salt concentration must be non-negative and finite".into(),
            ));
        }
        if self.add_ions && !self.add_water {
            return Err(BuildError::InvalidOption(
                "ions require water; disable both add_water and add_ions for a dry system".into(),
            ));
        }
        crate::hmr::validate_factor(self.mass_repartition_factor)?;
        if self.ecc && self.water_model != WaterModel::Tip3p {
            return Err(BuildError::InvalidOption(format!(
                "the electronic continuum correction (prosECCo75) is defined with TIP3P water, not {}",
                self.water_model.label()
            )));
        }
        if self.model == 0 {
            return Err(BuildError::InvalidOption(
                "PDB model numbers start at 1".into(),
            ));
        }
        Ok(())
    }
}
