use std::path::PathBuf;

/// Errors that prevent construction of a chemically complete system.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error("cannot read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot write {path}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid PDB: {0}")]
    InvalidPdb(String),
    #[error("requested MODEL {0} does not exist")]
    ModelNotFound(u32),
    #[error("unsupported residue {residue}: {reason}")]
    UnsupportedResidue { residue: String, reason: String },
    #[error("residue {residue} is missing heavy atoms: {atoms}")]
    MissingHeavyAtoms { residue: String, atoms: String },
    #[error("ambiguous connectivity: {0}")]
    AmbiguousConnectivity(String),
    #[error("force-field data error: {0}")]
    ForceField(String),
    /// `at`: the atoms of the term, with their residues, when known
    /// (" (A/TRP/45 CD1 - A/0MA/501 C1)"), else empty.
    #[error("no parameter for {kind} atom types {types}{at}")]
    MissingParameter {
        kind: &'static str,
        types: String,
        at: String,
    },
    #[error("solute charge {0:.6} is not within tolerance of an integer{1}")]
    NonIntegralCharge(f64, String),
    #[error("not enough solvent molecules to place {requested} ions (only {available} eligible)")]
    InsufficientSolvent { requested: usize, available: usize },
    #[error("output directory already contains generated files: {0}")]
    OutputExists(PathBuf),
    #[error("invalid option: {0}")]
    InvalidOption(String),
    #[error("glycan analysis failed: {0}")]
    Glycan(String),
    #[error("serialization failed: {0}")]
    Serialization(String),
    /// Two molecules of a prepared box, or a molecule and its periodic image,
    /// in contact (see [`crate::BuildReport::closest_heavy_atom_contact`]).
    #[error("prepared box has a clash: {0}")]
    BoxContact(String),
}

/// Non-fatal decisions recorded in the build manifest.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(tag = "code", content = "message", rename_all = "snake_case")]
pub enum BuildWarning {
    AlternateLocationSelected(String),
    HistidineStateInferred(String),
    ExistingSolventRemoved(String),
    GlycanNameNormalized(String),
    /// A standard protein side-chain or terminal OXT was absent from the
    /// deposited model and was rebuilt from the force-field template frame.
    /// Peptide backbone N/CA/C/O atoms are never synthesized by this fallback.
    ProteinHeavyAtomsReconstructed(String),
    InputHydrogensRebuilt(String),
    InputGlycanHydrogensPreserved(String),
    /// A ligand parameterized with the generic small-molecule force field.
    SmallMoleculeParameterized(String),
    /// A 5'-terminal phosphate was removed (no Amber template has one).
    TerminalPhosphateRemoved(String),
    /// The input was repaired by the structure fixer before preparation.
    StructureRepaired(String),
    /// A carbohydrate's coordinates put a stereocentre in a configuration
    /// other than the one its residue type means (see
    /// `carbohydrate::LIBRARY_STEREO_ERRORS`).
    GlycanStereochemistry(String),
    /// Why `inspect` lists a residue as unsupported.
    UnsupportedResidue(String),
    /// What the electronic continuum correction (`ecc`) did and did not scale.
    ChargeScaling(String),
    /// Two atoms of different residues within bonding distance that are not
    /// bonded: a steric clash in the deposited model (see
    /// `carbohydrate::Contact` for the rule).
    ContactNotBonded(String),
    /// An atom deposited twice (two copies closer than 0.8 A): the copy on
    /// the anomeric side of a glycosidic bond was removed.
    DuplicateAtomRemoved(String),
    /// Carbohydrate chemistry that the deposited coordinates give and GlySys
    /// builds as deposited, although it is unnatural or contradicts the
    /// residue name beyond the anomer: an alpha N-glycosidic bond to Asn, an
    /// alpha GlcNAc in an N-glycan, an O-glycan root of the other anomer than
    /// in nature, an L-sugar where the name means a D-sugar (or the reverse).
    /// Nothing is corrected.
    UnusualGlycanChemistry(String),
    /// A glycosidic bond longer than the bonding window and with no record,
    /// taken as a bond because the anomeric oxygen the residue would
    /// otherwise be given lies on the partner atom (within 0.8 A).
    StretchedGlycosidicBond(String),
    /// An amino acid bonded to no other residue, taken with an open carbonyl
    /// carbon because `BuildOptions::lone_residues` is set.
    LoneResidue(String),
}

pub type Result<T> = std::result::Result<T, BuildError>;

pub(crate) fn read_error(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> BuildError {
    let path = path.into();
    move |source| BuildError::Read { path, source }
}

pub(crate) fn write_error(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> BuildError {
    let path = path.into();
    move |source| BuildError::Write { path, source }
}
