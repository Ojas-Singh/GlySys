//! Native Rust preparation of solvated Amber/GLYCAM molecular systems.
//!
//! The crate never invokes AmberTools, acpype, GROMACS, OpenMM, Python, or any
//! other external program.  Amber and GROMACS files are written directly.

mod amber_data;
mod carbohydrate;
mod cmap;
mod ecc;
mod error;
mod fix;
mod forcefield;
mod hmr;
pub mod io;
mod ligand;
mod model;
mod options;
mod pdb;
mod prepare;
mod report;
mod smirnoff;
mod snapshot;
mod solvate;
mod structure;
mod writers;

pub use error::{BuildError, BuildWarning, Result};
pub use fix::{
    Component, ComponentAtom, ComponentBond, ComponentLibrary, FixOptions, FixReport,
    FixedStructure, HeterogenSummary, MissingResidues, MissingSegment, Naming, ProtonationChoice,
    ReplacedResidue, ResidueAtoms, ResidueCounts, ResidueKind, StructureFixer,
};
pub use hmr::{DEFAULT_MASS_REPARTITION_FACTOR, HYDROGEN_MASS_AMU, MassRepartitionReport};
pub use model::{
    Angle, Atom, Bond, Cmap, CmapGrid, Dihedral, ParameterizedSystem, PreparedSystem, Residue,
    Vec3, VirtualSite,
};
pub use options::{
    BuildOptions, Counterion, ForceFieldProfile, ProteinForceField, ProtonationOverrides,
    WaterModel,
};
pub use prepare::SystemBuilder;
pub use report::{BoxContact, BuildReport, GlycanReport, ResidueRef};
pub use smirnoff::{
    Assignment, AssignmentError, ForceField as SmallMoleculeForceField, MolAtom, MolBond, Molecule,
    am1_mulliken, atomic_number, molecule_from_component,
};
pub use structure::{
    AppendMap, AtomId, GlycanTree, GlycosylationSite, ResidueAnnotation, ResidueId, Structure,
    StructureAtom, StructureAtomRef, StructureResidue, SystemMetadata, read_pdb, read_pdb_str,
    write_pdb, write_pdb_string,
};
