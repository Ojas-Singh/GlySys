use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::{BuildError, BuildReport, Result, SystemMetadata};

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub(crate) fn distance2(self, other: Self) -> f64 {
        (self.x - other.x).powi(2) + (self.y - other.y).powi(2) + (self.z - other.z).powi(2)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Atom {
    pub(crate) name: String,
    pub(crate) atom_type: String,
    pub(crate) element: u8,
    pub(crate) residue: usize,
    pub(crate) charge: f64,
    pub(crate) mass: f64,
    pub(crate) radius: f64,
    pub(crate) epsilon: f64,
    pub(crate) position: Vec3,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Residue {
    pub(crate) name: String,
    pub(crate) number: i32,
    pub(crate) insertion_code: Option<char>,
    pub(crate) chain: String,
    pub(crate) first_atom: usize,
    pub(crate) atom_count: usize,
    pub(crate) component: usize,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Bond {
    pub(crate) atoms: [usize; 2],
    pub(crate) force: f64,
    pub(crate) length: f64,
}

/// The bonds of a system indexed by their first atom, built once per pass.
/// A water loop asks for a few bonds of each of its residues; scanning every
/// bond of the system for each of them made the writers (and the export-only
/// check of the dynamics engine) quadratic in the box size.
pub(crate) struct BondLookup<'a> {
    bonds: &'a [Bond],
    /// `order[start[a]..start[a + 1]]`: the indices of the bonds whose first
    /// atom is `a`, in system order.
    start: Vec<usize>,
    order: Vec<usize>,
}

impl<'a> BondLookup<'a> {
    pub(crate) fn new(bonds: &'a [Bond]) -> Self {
        let atoms = bonds
            .iter()
            .map(|bond| bond.atoms[0] + 1)
            .max()
            .unwrap_or(0);
        let mut start = vec![0usize; atoms + 1];
        for bond in bonds {
            start[bond.atoms[0] + 1] += 1;
        }
        for atom in 0..atoms {
            start[atom + 1] += start[atom];
        }
        let mut next = start.clone();
        let mut order = vec![0usize; bonds.len()];
        for (index, bond) in bonds.iter().enumerate() {
            order[next[bond.atoms[0]]] = index;
            next[bond.atoms[0]] += 1;
        }
        Self {
            bonds,
            start,
            order,
        }
    }

    /// The first bond, in system order, whose atoms are `pair` in that order
    /// (what `bonds.iter().find(|bond| bond.atoms == pair)` returns).
    pub(crate) fn find(&self, pair: [usize; 2]) -> Option<&'a Bond> {
        let range = self.start.get(pair[0]..pair[0] + 2)?;
        self.order[range[0]..range[1]]
            .iter()
            .map(|&index| &self.bonds[index])
            .find(|bond| bond.atoms[1] == pair[1])
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Angle {
    pub(crate) atoms: [usize; 3],
    pub(crate) force: f64,
    pub(crate) radians: f64,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Dihedral {
    pub(crate) atoms: [usize; 4],
    pub(crate) force: f64,
    pub(crate) periodicity: i32,
    pub(crate) phase: f64,
    pub(crate) improper: bool,
    pub(crate) scee: f64,
    pub(crate) scnb: f64,
}

/// A CMAP correction (ff19SB): the energy of the backbone torsions phi
/// (atoms 0-3: C of the previous residue, N, CA, C) and psi (atoms 1-4, with
/// N of the next residue) read from grid `grid` of [`System::cmap_grids`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Cmap {
    pub(crate) atoms: [usize; 5],
    pub(crate) grid: usize,
}

/// A CMAP grid as the Amber parameter files and topology give it: energies in
/// kcal/mol at `resolution` x `resolution` points, phi and psi from -180
/// degrees in steps of 360 / `resolution`, in the files' order (phi is the
/// slower index: `values[resolution * i + j]` is at phi_i, psi_j).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CmapGrid {
    pub(crate) title: String,
    pub(crate) resolution: usize,
    pub(crate) values: Vec<f64>,
}

/// A massless site placed from three atoms, as the extra point of a
/// four-site water (OPC, TIP4P-Ew): `weights[0] x0 + weights[1] x1 +
/// weights[2] x2` (OpenMM's `ThreeParticleAverageSite`, GROMACS'
/// `virtual_sites3` function 1). The site carries charge only; the force on
/// it acts on the three atoms in proportion to the weights.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VirtualSite {
    pub(crate) site: usize,
    pub(crate) atoms: [usize; 3],
    pub(crate) weights: [f64; 3],
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct System {
    pub atoms: Vec<Atom>,
    pub residues: Vec<Residue>,
    pub bonds: Vec<Bond>,
    pub angles: Vec<Angle>,
    pub dihedrals: Vec<Dihedral>,
    pub exclusions: Vec<BTreeSet<usize>>,
    pub box_angstrom: [f64; 3],
    pub component_count: usize,
    pub solute_atom_count: usize,
    pub water_residue_count: usize,
    pub sodium_count: usize,
    pub chloride_count: usize,
    #[serde(default)]
    pub calcium_count: usize,
    #[serde(default)]
    pub magnesium_count: usize,
    /// CMAP corrections (ff19SB) and the grids they read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cmaps: Vec<Cmap>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cmap_grids: Vec<CmapGrid>,
    /// Massless extra points of four-site water.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub virtual_sites: Vec<VirtualSite>,
}

/// The derived layout, with the CMAP and virtual-site fields shown only when
/// they hold something: the dynamics checkpoints hash this text (see
/// `BuildOptions`), so a system without them prints as it always has.
impl std::fmt::Debug for System {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("System");
        out.field("atoms", &self.atoms)
            .field("residues", &self.residues)
            .field("bonds", &self.bonds)
            .field("angles", &self.angles)
            .field("dihedrals", &self.dihedrals)
            .field("exclusions", &self.exclusions)
            .field("box_angstrom", &self.box_angstrom)
            .field("component_count", &self.component_count)
            .field("solute_atom_count", &self.solute_atom_count)
            .field("water_residue_count", &self.water_residue_count)
            .field("sodium_count", &self.sodium_count)
            .field("chloride_count", &self.chloride_count)
            .field("calcium_count", &self.calcium_count)
            .field("magnesium_count", &self.magnesium_count);
        if !self.cmaps.is_empty() || !self.cmap_grids.is_empty() {
            out.field("cmaps", &self.cmaps)
                .field("cmap_grids", &self.cmap_grids);
        }
        if !self.virtual_sites.is_empty() {
            out.field("virtual_sites", &self.virtual_sites);
        }
        out.finish()
    }
}

impl System {
    pub(crate) fn charge(&self) -> f64 {
        self.atoms.iter().map(|atom| atom.charge).sum()
    }

    /// Three-site waters of a model other than TIP3P: built as tleap writes
    /// them, with an H-H bond (OPC3, SPC/E); TIP3P waters have none.
    pub(crate) fn model_water_count(&self) -> usize {
        let bonds = BondLookup::new(&self.bonds);
        self.residues
            .iter()
            .filter(|residue| {
                residue.name == "WAT"
                    && residue.atom_count == 3
                    && bonds
                        .find([residue.first_atom + 1, residue.first_atom + 2])
                        .is_some()
            })
            .count()
    }

    /// Scaled 1-4 pairs as tleap defines them: end atoms of proper torsions,
    /// once per pair, excluding pairs that are also 1-2 or 1-3 neighbours
    /// (atoms across a five-membered ring).  Returns ((i, j), scee, scnb).
    pub(crate) fn one_four_pairs(&self) -> Vec<([usize; 2], f64, f64)> {
        one_four_pairs(self.atoms.len(), &self.bonds, &self.dihedrals)
    }
}

pub(crate) fn one_four_pairs(
    atom_count: usize,
    bonds: &[Bond],
    dihedrals: &[Dihedral],
) -> Vec<([usize; 2], f64, f64)> {
    let mut neighbors = vec![Vec::new(); atom_count];
    for bond in bonds {
        neighbors[bond.atoms[0]].push(bond.atoms[1]);
        neighbors[bond.atoms[1]].push(bond.atoms[0]);
    }
    let close = |a: usize, b: usize| {
        neighbors[a].contains(&b) || neighbors[a].iter().any(|&m| neighbors[m].contains(&b))
    };
    let mut seen = std::collections::HashSet::new();
    let mut pairs = Vec::new();
    for dihedral in dihedrals.iter().filter(|dihedral| !dihedral.improper) {
        let (a, b) = (dihedral.atoms[0], dihedral.atoms[3]);
        let pair = [a.min(b), a.max(b)];
        if a == b || close(a, b) || !seen.insert(pair) {
            continue;
        }
        pairs.push((pair, dihedral.scee, dihedral.scnb));
    }
    pairs
}

/// A fully parameterized and solvated system ready to be written.
#[derive(Debug, Clone)]
pub struct ParameterizedSystem {
    pub(crate) system: System,
    pub report: BuildReport,
    pub(crate) metadata: SystemMetadata,
}

/// Backwards-compatible name for [`ParameterizedSystem`].
pub type PreparedSystem = ParameterizedSystem;

impl ParameterizedSystem {
    pub fn atom_count(&self) -> usize {
        self.system.atoms.len()
    }

    pub fn report(&self) -> &BuildReport {
        &self.report
    }

    /// Serialize the current parameterized system as PDB text.
    ///
    /// This is intentionally separate from [`Self::bundle_strings`] so
    /// browser clients that only need a repaired structure do not have to
    /// generate Amber and GROMACS topology files as well.
    pub fn pdb_string(&self) -> String {
        crate::writers::write_pdb_system(&self.system)
    }

    /// The system as PDBx/mmCIF, with every identifier exact.
    pub fn mmcif_string(&self) -> String {
        crate::writers::write_mmcif_system(&self.system, "glysys")
    }

    /// Why `system.pdb` cannot hold the solute exactly (more than 99,999
    /// atoms, chain identifiers longer than one character, residue numbers
    /// beyond -999..9999, long residue or atom names, coordinates beyond
    /// the PDB columns); empty when it can. The bundle then also holds
    /// `system.cif`.
    pub fn pdb_limits(&self) -> Vec<String> {
        crate::writers::pdb_limits(&self.system)
    }

    pub fn atoms(&self) -> &[Atom] {
        &self.system.atoms
    }

    pub fn residues(&self) -> &[Residue] {
        &self.system.residues
    }

    pub fn bonds(&self) -> &[Bond] {
        &self.system.bonds
    }

    pub fn angles(&self) -> &[Angle] {
        &self.system.angles
    }

    /// Scaled 1-4 pairs ((i, j), scee, scnb), consistent with tleap.
    pub fn one_four_pairs(&self) -> Vec<([usize; 2], f64, f64)> {
        self.system.one_four_pairs()
    }

    pub fn dihedrals(&self) -> &[Dihedral] {
        &self.system.dihedrals
    }

    pub fn exclusions(&self) -> &[BTreeSet<usize>] {
        &self.system.exclusions
    }

    /// CMAP corrections (ff19SB backbone), empty for ff14SB.
    pub fn cmaps(&self) -> &[Cmap] {
        &self.system.cmaps
    }

    /// The grids [`Self::cmaps`] read.
    pub fn cmap_grids(&self) -> &[CmapGrid] {
        &self.system.cmap_grids
    }

    /// Massless extra points (four-site water), empty otherwise.
    pub fn virtual_sites(&self) -> &[VirtualSite] {
        &self.system.virtual_sites
    }

    /// Why GlySys' own dynamics engine cannot run this system, if it cannot:
    /// it holds CMAP terms (ff19SB), virtual sites (four-site water) or water
    /// of another model than TIP3P (built as tleap writes it, with an H-H
    /// bond and no H-O-H angle), which the files for OpenMM, Amber and GROMACS
    /// carry and the native integrators do not.
    pub fn export_only_reason(&self) -> Option<String> {
        let mut terms = Vec::new();
        if !self.system.cmaps.is_empty() {
            terms.push(format!("{} CMAP terms", self.system.cmaps.len()));
        }
        if !self.system.virtual_sites.is_empty() {
            terms.push(format!(
                "{} virtual sites (four-site water)",
                self.system.virtual_sites.len()
            ));
        }
        let model_waters = self.system.model_water_count();
        if model_waters > 0 {
            terms.push(format!("{model_waters} waters of a model other than TIP3P"));
        }
        (!terms.is_empty()).then(|| {
            format!(
                "this system holds {}, which GlySys' dynamics engine does not integrate: it was prepared for export; run it in OpenMM, Amber or GROMACS",
                terms.join(" and ")
            )
        })
    }

    pub fn box_angstrom(&self) -> [f64; 3] {
        self.system.box_angstrom
    }

    /// Atoms of the solute: they come first, before the water and ions that
    /// solvation added.
    pub fn solute_atom_count(&self) -> usize {
        self.system.solute_atom_count
    }

    pub fn metadata(&self) -> &SystemMetadata {
        &self.metadata
    }

    /// The solute alone, without added water, ions or periodic box, as a
    /// preparation with `add_water = false` would produce it.
    pub fn solute(&self) -> Self {
        let n = self.system.solute_atom_count;
        let system = &self.system;
        let within = |atoms: &[usize]| atoms.iter().all(|&atom| atom < n);
        let solute = System {
            atoms: system.atoms[..n].to_vec(),
            residues: system
                .residues
                .iter()
                .filter(|residue| residue.first_atom < n)
                .cloned()
                .collect(),
            bonds: system
                .bonds
                .iter()
                .filter(|bond| within(&bond.atoms))
                .copied()
                .collect(),
            angles: system
                .angles
                .iter()
                .filter(|angle| within(&angle.atoms))
                .copied()
                .collect(),
            dihedrals: system
                .dihedrals
                .iter()
                .filter(|dihedral| within(&dihedral.atoms))
                .cloned()
                .collect(),
            exclusions: system.exclusions[..n].to_vec(),
            box_angstrom: [0.0; 3],
            component_count: system.component_count,
            solute_atom_count: n,
            water_residue_count: 0,
            sodium_count: 0,
            chloride_count: 0,
            calcium_count: 0,
            magnesium_count: 0,
            cmaps: system
                .cmaps
                .iter()
                .filter(|cmap| within(&cmap.atoms))
                .copied()
                .collect(),
            cmap_grids: system.cmap_grids.clone(),
            virtual_sites: system
                .virtual_sites
                .iter()
                .filter(|site| site.site < n && within(&site.atoms))
                .copied()
                .collect(),
        };
        let mut report = self.report.clone();
        report.options.add_water = false;
        report.options.add_ions = false;
        report.output_sha256.clear();
        report.total_atoms = n;
        report.residues = solute.residues.len();
        report.waters = 0;
        report.sodium_ions = 0;
        report.chloride_ions = 0;
        report.total_charge = report.solute_charge;
        report.box_angstrom = [0.0; 3];
        report.closest_contact = None;
        report.closest_heavy_atom_contact = None;
        report.density_g_ml = None;
        if let Some(repartition) = &mut report.mass_repartition {
            // The solute keeps its repartitioned masses; count its hydrogens.
            let water = crate::hmr::water_atoms(&solute);
            repartition.hydrogens = solute
                .atoms
                .iter()
                .zip(&water)
                .filter(|(atom, water)| {
                    atom.element == 1
                        && (!**water || repartition.water)
                        && atom.mass == repartition.hydrogen_mass_amu
                })
                .count();
        }
        Self {
            system: solute,
            report,
            metadata: self.metadata.clone(),
        }
    }

    /// Hydrogen mass repartitioning: every hydrogen gets `factor` x 1.008 Da
    /// and the heavy atom it is bonded to loses the difference, so the total
    /// mass is unchanged (ParmEd's `HMassRepartition`; factor 3 gives
    /// 3.024 Da). Water is left alone unless `water` is set, as GROMACS'
    /// `mass-repartition-factor` does. The masses depend on the factor only:
    /// repeating it changes nothing and factor 1 restores the standard
    /// masses. The options and the report record it.
    pub fn repartition_hydrogen_masses(&mut self, factor: f64, water: bool) -> Result<()> {
        let (masses, report) = crate::hmr::repartitioned_masses(&self.system, factor, water)?;
        for (atom, mass) in self.system.atoms.iter_mut().zip(masses) {
            atom.mass = mass;
        }
        self.report.options.mass_repartition_factor = factor;
        self.report.options.mass_repartition_water = water;
        self.report.mass_repartition = (factor != 1.0).then_some(report);
        Ok(())
    }

    /// The masses [`Self::repartition_hydrogen_masses`] would give, in atom
    /// order, without changing the system.
    pub fn repartitioned_masses(&self, factor: f64, water: bool) -> Result<Vec<f64>> {
        crate::hmr::repartitioned_masses(&self.system, factor, water).map(|(masses, _)| masses)
    }

    /// The same system with every partial charge set to zero: its energy has
    /// no electrostatic term, for callers that add a screened one of their own.
    pub fn without_charges(&self) -> Self {
        let mut neutral = self.clone();
        for atom in &mut neutral.system.atoms {
            atom.charge = 0.0;
        }
        neutral
    }

    /// A system made of only the listed atoms, with every bond, angle,
    /// torsion and exclusion among them, renumbered in the order given
    /// (strictly increasing). The energy of the pieces of one molecule inside
    /// a larger system -- a docked glycan's internal energy, say -- is then
    /// the energy of this much smaller system.
    ///
    /// Residues keep the atoms selected from them; a residue with none is dropped.
    pub fn subsystem(&self, atoms: &[usize]) -> crate::Result<Self> {
        let system = &self.system;
        if atoms.windows(2).any(|pair| pair[0] >= pair[1])
            || atoms.last().is_some_and(|&last| last >= system.atoms.len())
        {
            return Err(crate::BuildError::InvalidPdb(
                "subsystem atoms must be strictly increasing and inside the system".into(),
            ));
        }
        let mut renumbered = vec![usize::MAX; system.atoms.len()];
        for (new, &old) in atoms.iter().enumerate() {
            renumbered[old] = new;
        }
        let within = |members: &[usize]| members.iter().all(|&atom| renumbered[atom] != usize::MAX);
        let mapped = |members: &[usize]| {
            members
                .iter()
                .map(|&atom| renumbered[atom])
                .collect::<Vec<_>>()
        };

        let mut residue_of_old = vec![usize::MAX; system.residues.len()];
        let mut residues: Vec<Residue> = Vec::new();
        let mut new_atoms = Vec::with_capacity(atoms.len());
        for (new, &old) in atoms.iter().enumerate() {
            let mut atom = system.atoms[old].clone();
            let old_residue = atom.residue;
            if residue_of_old[old_residue] == usize::MAX {
                residue_of_old[old_residue] = residues.len();
                let mut residue = system.residues[old_residue].clone();
                residue.first_atom = new;
                residue.atom_count = 0;
                residues.push(residue);
            }
            let index = residue_of_old[old_residue];
            residues[index].atom_count += 1;
            atom.residue = index;
            new_atoms.push(atom);
        }
        let exclusions = atoms
            .iter()
            .map(|&old| {
                system.exclusions[old]
                    .iter()
                    .filter(|&&other| renumbered[other] != usize::MAX)
                    .map(|&other| renumbered[other])
                    .collect::<BTreeSet<_>>()
            })
            .collect();
        let sub = System {
            atoms: new_atoms,
            residues,
            bonds: system
                .bonds
                .iter()
                .filter(|bond| within(&bond.atoms))
                .map(|bond| Bond {
                    atoms: mapped(&bond.atoms).try_into().unwrap(),
                    ..*bond
                })
                .collect(),
            angles: system
                .angles
                .iter()
                .filter(|angle| within(&angle.atoms))
                .map(|angle| Angle {
                    atoms: mapped(&angle.atoms).try_into().unwrap(),
                    ..*angle
                })
                .collect(),
            dihedrals: system
                .dihedrals
                .iter()
                .filter(|dihedral| within(&dihedral.atoms))
                .map(|dihedral| Dihedral {
                    atoms: mapped(&dihedral.atoms).try_into().unwrap(),
                    ..*dihedral
                })
                .collect(),
            exclusions,
            box_angstrom: [0.0; 3],
            component_count: 1,
            solute_atom_count: atoms.len(),
            water_residue_count: 0,
            sodium_count: 0,
            chloride_count: 0,
            calcium_count: 0,
            magnesium_count: 0,
            cmaps: system
                .cmaps
                .iter()
                .filter(|cmap| within(&cmap.atoms))
                .map(|cmap| Cmap {
                    atoms: mapped(&cmap.atoms).try_into().unwrap(),
                    ..*cmap
                })
                .collect(),
            cmap_grids: system.cmap_grids.clone(),
            virtual_sites: system
                .virtual_sites
                .iter()
                .filter(|site| within(&[site.site]) && within(&site.atoms))
                .map(|site| VirtualSite {
                    site: renumbered[site.site],
                    atoms: mapped(&site.atoms).try_into().unwrap(),
                    ..*site
                })
                .collect(),
        };
        let mut report = self.report.clone();
        report.options.add_water = false;
        report.options.add_ions = false;
        report.output_sha256.clear();
        report.total_atoms = atoms.len();
        report.residues = sub.residues.len();
        report.waters = 0;
        report.sodium_ions = 0;
        report.chloride_ions = 0;
        report.solute_charge = sub.atoms.iter().map(|atom| atom.charge).sum();
        report.total_charge = report.solute_charge;
        report.calcium_ions = 0;
        report.magnesium_ions = 0;
        report.box_angstrom = [0.0; 3];
        report.closest_contact = None;
        report.closest_heavy_atom_contact = None;
        report.density_g_ml = None;
        Ok(Self {
            system: sub,
            report,
            metadata: self.metadata.clone(),
        })
    }

    /// Return the current Cartesian coordinates in Å.
    pub fn coordinates(&self) -> Vec<Vec3> {
        self.system.atoms.iter().map(|atom| atom.position).collect()
    }

    /// Replace every Cartesian coordinate while preserving topology.
    pub fn set_coordinates(&mut self, coordinates: &[Vec3]) -> Result<()> {
        if coordinates.len() != self.system.atoms.len() {
            return Err(BuildError::InvalidOption(format!(
                "expected {} coordinates, received {}",
                self.system.atoms.len(),
                coordinates.len()
            )));
        }
        if coordinates
            .iter()
            .any(|point| !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite())
        {
            return Err(BuildError::InvalidOption(
                "coordinates must contain only finite values".into(),
            ));
        }
        for (atom, position) in self.system.atoms.iter_mut().zip(coordinates) {
            atom.position = *position;
        }
        Ok(())
    }

    /// Title line of the Amber coordinate file.
    pub(crate) fn amber_title(&self) -> String {
        let options = &self.report.options;
        format!(
            "GlySysBuilder Amber {} GLYCAM06j-1 {}",
            options.protein_force_field.label(),
            options.water_model.label()
        )
    }

    /// The `[ system ]` name of the GROMACS topology.
    pub(crate) fn gromacs_title(&self) -> String {
        let options = &self.report.options;
        let water = if options.water_model == crate::WaterModel::Tip3p {
            String::new()
        } else {
            format!("/{}", options.water_model.label())
        };
        format!(
            "GlySysBuilder solvated Amber {}/GLYCAM06j-1{water} system",
            options.protein_force_field.label()
        )
    }

    /// Write the Amber, GROMACS, and manifest bundle atomically per file.
    pub fn write_bundle(&self, directory: impl AsRef<Path>) -> Result<()> {
        let directory = directory.as_ref();
        let targets = [
            "system.pdb",
            "system.cif",
            "system.prmtop",
            "system.inpcrd",
            "system.top",
            "system.gro",
            "system.snapshot.json",
            "manifest.json",
        ];
        if directory.exists()
            && !self.report.options.overwrite
            && targets.iter().any(|name| directory.join(name).exists())
        {
            return Err(BuildError::OutputExists(directory.to_path_buf()));
        }
        std::fs::create_dir_all(directory)
            .map_err(crate::error::write_error(directory.to_path_buf()))?;

        let mut outputs = vec![
            ("system.pdb", self.pdb_string()),
            (
                "system.prmtop",
                crate::writers::amber::write_prmtop(&self.system)?,
            ),
            (
                "system.inpcrd",
                crate::writers::amber::write_inpcrd(&self.system, &self.amber_title()),
            ),
            (
                "system.top",
                crate::writers::gromacs::write_topology(&self.system, &self.gromacs_title()),
            ),
            (
                "system.gro",
                crate::writers::gromacs::write_gro(&self.system),
            ),
            ("system.snapshot.json", self.snapshot_json()?),
        ];
        // PDB cannot hold the solute: the exact identifiers go to mmCIF.
        let mmcif = !self.pdb_limits().is_empty();
        if mmcif {
            outputs.insert(1, ("system.cif", self.mmcif_string()));
        } else if directory.join("system.cif").exists() {
            // A replaced bundle must not keep an earlier run's mmCIF.
            std::fs::remove_file(directory.join("system.cif"))
                .map_err(crate::error::write_error(directory.join("system.cif")))?;
        }
        let mut manifest = self.report.clone();
        manifest.output_sha256 = outputs
            .iter()
            .map(|(name, contents)| {
                (
                    (*name).to_string(),
                    format!("{:x}", Sha256::digest(contents.as_bytes())),
                )
            })
            .collect();
        outputs.push((
            "manifest.json",
            serde_json::to_string_pretty(&manifest)
                .map_err(|error| BuildError::Serialization(error.to_string()))?
                + "\n",
        ));
        for (name, contents) in outputs {
            atomic_write(directory.join(name), contents.as_bytes())?;
        }
        Ok(())
    }

    /// Serialize the full output bundle as in-memory strings (for WASM/embedded
    /// consumers) without touching the filesystem.
    pub fn bundle_strings(&self) -> Result<std::collections::BTreeMap<String, String>> {
        let mut outputs = vec![
            ("system.pdb".to_string(), self.pdb_string()),
            (
                "system.prmtop".to_string(),
                crate::writers::amber::write_prmtop(&self.system)?,
            ),
            (
                "system.inpcrd".to_string(),
                crate::writers::amber::write_inpcrd(&self.system, &self.amber_title()),
            ),
            (
                "system.top".to_string(),
                crate::writers::gromacs::write_topology(&self.system, &self.gromacs_title()),
            ),
            (
                "system.gro".to_string(),
                crate::writers::gromacs::write_gro(&self.system),
            ),
            ("system.snapshot.json".to_string(), self.snapshot_json()?),
        ];
        if !self.pdb_limits().is_empty() {
            outputs.insert(1, ("system.cif".to_string(), self.mmcif_string()));
        }
        let mut manifest = self.report.clone();
        manifest.output_sha256 = outputs
            .iter()
            .map(|(name, contents)| {
                (
                    name.clone(),
                    format!("{:x}", Sha256::digest(contents.as_bytes())),
                )
            })
            .collect();
        outputs.push((
            "manifest.json".to_string(),
            serde_json::to_string_pretty(&manifest)
                .map_err(|error| BuildError::Serialization(error.to_string()))?
                + "\n",
        ));
        Ok(outputs.into_iter().collect())
    }
}

impl Atom {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn atom_type(&self) -> &str {
        &self.atom_type
    }

    pub fn element(&self) -> u8 {
        self.element
    }

    pub fn residue_index(&self) -> usize {
        self.residue
    }

    pub fn charge(&self) -> f64 {
        self.charge
    }

    pub fn mass(&self) -> f64 {
        self.mass
    }

    pub fn lennard_jones_radius(&self) -> f64 {
        self.radius
    }

    pub fn lennard_jones_epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn position(&self) -> Vec3 {
        self.position
    }

    pub fn gb_radius(&self) -> f64 {
        match self.element {
            1 if self.atom_type == "H" => 1.3,
            1 => 1.2,
            6 => 1.7,
            7 => 1.55,
            8 => 1.5,
            15 => 1.85,
            16 => 1.8,
            _ => 1.5,
        }
    }

    pub fn gb_screen(&self) -> f64 {
        match self.element {
            1 => 0.85,
            6 => 0.72,
            7 => 0.79,
            8 => 0.85,
            15 => 0.86,
            16 => 0.96,
            _ => 0.8,
        }
    }
}

impl Residue {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn number(&self) -> i32 {
        self.number
    }

    pub fn insertion_code(&self) -> Option<char> {
        self.insertion_code
    }

    pub fn chain(&self) -> &str {
        &self.chain
    }

    pub fn atom_range(&self) -> std::ops::Range<usize> {
        self.first_atom..self.first_atom + self.atom_count
    }

    pub fn component(&self) -> usize {
        self.component
    }
}

impl Bond {
    pub fn atoms(&self) -> [usize; 2] {
        self.atoms
    }

    pub fn force(&self) -> f64 {
        self.force
    }

    pub fn length(&self) -> f64 {
        self.length
    }
}

impl Angle {
    pub fn atoms(&self) -> [usize; 3] {
        self.atoms
    }

    pub fn force(&self) -> f64 {
        self.force
    }

    pub fn radians(&self) -> f64 {
        self.radians
    }
}

impl Cmap {
    pub fn atoms(&self) -> [usize; 5] {
        self.atoms
    }

    /// Index into [`ParameterizedSystem::cmap_grids`].
    pub fn grid(&self) -> usize {
        self.grid
    }
}

impl CmapGrid {
    pub fn title(&self) -> &str {
        &self.title
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    /// Energies in kcal/mol; `values[resolution * i + j]` is at
    /// phi = -180 + i * 360 / resolution, psi = -180 + j * 360 / resolution
    /// degrees.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

impl VirtualSite {
    pub fn site(&self) -> usize {
        self.site
    }

    pub fn atoms(&self) -> [usize; 3] {
        self.atoms
    }

    pub fn weights(&self) -> [f64; 3] {
        self.weights
    }

    /// The site's position from its three atoms.
    pub fn position(&self, coordinates: &[Vec3]) -> Vec3 {
        let [a, b, c] = self.atoms.map(|atom| coordinates[atom]);
        let [wa, wb, wc] = self.weights;
        Vec3 {
            x: wa * a.x + wb * b.x + wc * c.x,
            y: wa * a.y + wb * b.y + wc * c.y,
            z: wa * a.z + wb * b.z + wc * c.z,
        }
    }
}

impl Dihedral {
    pub fn atoms(&self) -> [usize; 4] {
        self.atoms
    }

    pub fn force(&self) -> f64 {
        self.force
    }

    pub fn periodicity(&self) -> i32 {
        self.periodicity
    }

    pub fn phase(&self) -> f64 {
        self.phase
    }

    pub fn is_improper(&self) -> bool {
        self.improper
    }

    pub fn electrostatic_14_scale(&self) -> f64 {
        self.scee
    }

    pub fn lennard_jones_14_scale(&self) -> f64 {
        self.scnb
    }
}

fn atomic_write(path: PathBuf, contents: &[u8]) -> Result<()> {
    let temporary = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|value| value.to_str())
            .unwrap_or("")
    ));
    std::fs::write(&temporary, contents).map_err(crate::error::write_error(temporary.clone()))?;
    std::fs::rename(&temporary, &path).map_err(crate::error::write_error(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bond(a: usize, b: usize) -> Bond {
        Bond {
            atoms: [a, b],
            force: 1.0,
            length: 1.0,
        }
    }

    fn torsion(atoms: [usize; 4]) -> Dihedral {
        Dihedral {
            atoms,
            force: 1.0,
            periodicity: 3,
            phase: 0.0,
            improper: false,
            scee: 1.2,
            scnb: 2.0,
        }
    }

    #[test]
    fn five_ring_torsions_do_not_scale_one_three_pairs() {
        // Cyclopentane ring 0-1-2-3-4 with substituent 5 on atom 0.
        let bonds = [
            bond(0, 1),
            bond(1, 2),
            bond(2, 3),
            bond(3, 4),
            bond(4, 0),
            bond(0, 5),
        ];
        let dihedrals = [
            torsion([0, 1, 2, 3]), // 0 and 3 are 1-3 through 4
            torsion([5, 0, 1, 2]), // a genuine 1-4 pair
            torsion([5, 0, 4, 3]), // 5-3: genuine
            torsion([2, 1, 0, 5]), // duplicate of 5-2
        ];
        let pairs = one_four_pairs(6, &bonds, &dihedrals)
            .into_iter()
            .map(|(pair, _, _)| pair)
            .collect::<Vec<_>>();
        assert_eq!(pairs, vec![[2, 5], [3, 5]]);
    }
}
