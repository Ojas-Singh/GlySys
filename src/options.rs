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

/// Explicit states keyed as `CHAIN:RESID[ICODE]`, for example `A:42=HID`.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ProtonationOverrides {
    #[serde(default)]
    pub residues: BTreeMap<String, String>,
}

/// Reproducible system-building options.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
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
        if self.model == 0 {
            return Err(BuildError::InvalidOption(
                "PDB model numbers start at 1".into(),
            ));
        }
        Ok(())
    }
}
