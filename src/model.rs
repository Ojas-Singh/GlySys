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

    /// Set the orthorhombic periodic box dimensions (Å).
    pub fn set_box_angstrom(&mut self, box_angstrom: [f64; 3]) -> Result<()> {
        if !box_angstrom.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(BuildError::InvalidOption(
                "box_angstrom must be finite and non-negative".into(),
            ));
        }
        self.system.box_angstrom = box_angstrom;
        self.report.box_angstrom = box_angstrom;
        Ok(())
    }

    /// Graft the unique side-chain atoms of `other` (atoms in `other_sc`) onto
    /// `self` at `wt_ca` (replacing bond/angle/dihedral references to `other_ca`
    /// with `wt_ca`, and optionally mapping `other_n`/`other_c`/`other_ha` to
    /// `wt_n`/`wt_c`/`wt_ha` for proper torsions). Cross-state terms involving
    /// `StateA` side-chain atoms are NOT created. Returns the newly added atom
    /// indices in `self`.
    #[allow(clippy::too_many_arguments)]
    pub fn graft_sidechain(
        &mut self,
        other: &Self,
        other_sc: &[usize],
        backbone_map: &[(usize, usize)],
        wt_res_idx: usize,
        wt_sc: &[usize],
    ) -> Result<Vec<usize>> {
        let mut idx_map = std::collections::HashMap::<usize, usize>::new();
        for &(o_bb, w_bb) in backbone_map {
            idx_map.insert(o_bb, w_bb);
        }
        let b_set: BTreeSet<usize> = other_sc.iter().copied().collect();
        let bb_set: BTreeSet<usize> = backbone_map.iter().map(|&(o, _)| o).collect();
        let new_start = self.system.atoms.len();
        let mut added = Vec::with_capacity(other_sc.len());
        for &oi in other_sc {
            let ni = self.system.atoms.len();
            idx_map.insert(oi, ni);
            added.push(ni);
            let mut atom = other.system.atoms[oi].clone();
            atom.residue = wt_res_idx;
            self.system.atoms.push(atom);
            self.system.exclusions.push(BTreeSet::new());
        }
        // Only copy bonds, angles, dihedrals that touch at least one grafted atom
        // and whose every endpoint is in `b_set U bb_set`.
        let touches_b = |xs: &[usize]| xs.iter().any(|x| b_set.contains(x));
        let all_mapped = |xs: &[usize]| xs.iter().all(|x| b_set.contains(x) || bb_set.contains(x));
        for b in &other.system.bonds {
            if touches_b(&b.atoms) && all_mapped(&b.atoms) {
                self.system.bonds.push(Bond {
                    atoms: [idx_map[&b.atoms[0]], idx_map[&b.atoms[1]]],
                    ..*b
                });
            }
        }
        for a in &other.system.angles {
            if touches_b(&a.atoms) && all_mapped(&a.atoms) {
                self.system.angles.push(Angle {
                    atoms: [
                        idx_map[&a.atoms[0]],
                        idx_map[&a.atoms[1]],
                        idx_map[&a.atoms[2]],
                    ],
                    ..*a
                });
            }
        }
        for d in &other.system.dihedrals {
            if touches_b(&d.atoms) && all_mapped(&d.atoms) {
                self.system.dihedrals.push(Dihedral {
                    atoms: [
                        idx_map[&d.atoms[0]],
                        idx_map[&d.atoms[1]],
                        idx_map[&d.atoms[2]],
                        idx_map[&d.atoms[3]],
                    ],
                    ..*d
                });
            }
        }
        // Copy internal + backbone exclusions touching `b_set`
        for &oi in other_sc {
            let ni = idx_map[&oi];
            for &oj in &other.system.exclusions[oi] {
                if let Some(&nj) = idx_map.get(&oj) {
                    if ni != nj {
                        self.system.exclusions[ni].insert(nj);
                        self.system.exclusions[nj].insert(ni);
                    }
                }
            }
        }
        // Add mutual (StateA, StateB) exclusions
        for &wa in wt_sc {
            for &nb in &added {
                if wa != nb {
                    self.system.exclusions[wa].insert(nb);
                    self.system.exclusions[nb].insert(wa);
                }
            }
        }
        // Keep new grafted atoms inside the solute slice and update report counts
        self.system.solute_atom_count = self.system.atoms.len();
        self.report.total_atoms = self.system.atoms.len();
        let sum_q: f64 = self.system.atoms.iter().map(|a| a.charge).sum();
        self.report.solute_charge = sum_q;
        self.report.total_charge = sum_q;
        let _ = new_start;
        Ok(added)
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

    /// Add symmetric nonbonded exclusions between atom pairs (used by dual-topology
    /// alchemical builders to decouple unique `StateA` and `StateB` atoms).
    pub fn add_exclusions(&mut self, pairs: &[(usize, usize)]) -> Result<()> {
        let n = self.system.atoms.len();
        for &(a, b) in pairs {
            if a >= n || b >= n {
                return Err(BuildError::InvalidOption(format!(
                    "exclusion pair ({a}, {b}) out of range for {n} atoms"
                )));
            }
            if a != b {
                self.system.exclusions[a].insert(b);
                self.system.exclusions[b].insert(a);
            }
        }
        Ok(())
    }

    /// Append a harmonic bond term (force kcal/mol/Å², equilibrium length Å).
    /// Note: does not modify exclusions or angle/dihedral lists; intended for
    /// alchemical dual-topology grafting or overlay restraints.
    pub fn add_bond(&mut self, a: usize, b: usize, force: f64, length: f64) -> Result<()> {
        let n = self.system.atoms.len();
        if a >= n || b >= n || a == b {
            return Err(BuildError::InvalidOption(format!(
                "bond pair ({a}, {b}) invalid for {n} atoms"
            )));
        }
        if !force.is_finite() || force < 0.0 || !length.is_finite() || length < 0.0 {
            return Err(BuildError::InvalidOption(
                "bond force and length must be finite and non-negative".into(),
            ));
        }
        self.system.bonds.push(Bond {
            atoms: [a, b],
            force,
            length,
        });
        Ok(())
    }

    /// Replace every atom's partial charge (in units of e) while preserving
    /// topology, updating the report's solute/total charge summaries.
    pub fn set_charges(&mut self, charges: &[f64]) -> Result<()> {
        if charges.len() != self.system.atoms.len() {
            return Err(BuildError::InvalidOption(format!(
                "expected {} charges, received {}",
                self.system.atoms.len(),
                charges.len()
            )));
        }
        if charges.iter().any(|q| !q.is_finite()) {
            return Err(BuildError::InvalidOption(
                "charges must contain only finite values".into(),
            ));
        }
        let mut sum = 0.0;
        for (atom, &q) in self.system.atoms.iter_mut().zip(charges) {
            atom.charge = q;
            sum += q;
        }
        self.report.solute_charge = sum;
        self.report.total_charge = sum;
        Ok(())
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

    /// Concatenate two non-covalently bound systems in `O(self + other)` by
    /// offsetting `other`'s atom, residue, component, and CMAP-grid indices.
    /// No bonds, exclusions, or 1-4 pairs are added between `self` and `other`.
    pub fn concat_disjoint(&self, other: &Self) -> crate::Result<Self> {
        let a = &self.system;
        let b = &other.system;
        let atom_off = a.atoms.len();
        let res_off = a.residues.len();
        let comp_off = a
            .residues
            .iter()
            .map(|r| r.component + 1)
            .max()
            .unwrap_or(0);
        let grid_off = a.cmap_grids.len();

        let mut atoms = Vec::with_capacity(atom_off + b.atoms.len());
        atoms.extend(a.atoms.iter().cloned());
        atoms.extend(b.atoms.iter().map(|atom| {
            let mut copy = atom.clone();
            copy.residue += res_off;
            copy
        }));

        let mut residues = Vec::with_capacity(res_off + b.residues.len());
        residues.extend(a.residues.iter().cloned());
        residues.extend(b.residues.iter().map(|res| {
            let mut copy = res.clone();
            copy.first_atom += atom_off;
            copy.component += comp_off;
            copy
        }));

        let mut bonds = Vec::with_capacity(a.bonds.len() + b.bonds.len());
        bonds.extend_from_slice(&a.bonds);
        bonds.extend(b.bonds.iter().map(|bond| Bond {
            atoms: [bond.atoms[0] + atom_off, bond.atoms[1] + atom_off],
            ..*bond
        }));

        let mut angles = Vec::with_capacity(a.angles.len() + b.angles.len());
        angles.extend_from_slice(&a.angles);
        angles.extend(b.angles.iter().map(|angle| Angle {
            atoms: [
                angle.atoms[0] + atom_off,
                angle.atoms[1] + atom_off,
                angle.atoms[2] + atom_off,
            ],
            ..*angle
        }));

        let mut dihedrals = Vec::with_capacity(a.dihedrals.len() + b.dihedrals.len());
        dihedrals.extend_from_slice(&a.dihedrals);
        dihedrals.extend(b.dihedrals.iter().map(|d| Dihedral {
            atoms: [
                d.atoms[0] + atom_off,
                d.atoms[1] + atom_off,
                d.atoms[2] + atom_off,
                d.atoms[3] + atom_off,
            ],
            ..*d
        }));

        let mut exclusions = Vec::with_capacity(atom_off + b.exclusions.len());
        exclusions.extend(a.exclusions.iter().cloned());
        exclusions.extend(
            b.exclusions
                .iter()
                .map(|set| set.iter().map(|&idx| idx + atom_off).collect::<BTreeSet<_>>()),
        );

        let mut cmaps = Vec::with_capacity(a.cmaps.len() + b.cmaps.len());
        cmaps.extend_from_slice(&a.cmaps);
        cmaps.extend(b.cmaps.iter().map(|c| Cmap {
            atoms: [
                c.atoms[0] + atom_off,
                c.atoms[1] + atom_off,
                c.atoms[2] + atom_off,
                c.atoms[3] + atom_off,
                c.atoms[4] + atom_off,
            ],
            grid: c.grid + grid_off,
        }));

        let mut cmap_grids = Vec::with_capacity(grid_off + b.cmap_grids.len());
        cmap_grids.extend(a.cmap_grids.iter().cloned());
        cmap_grids.extend(b.cmap_grids.iter().cloned());

        let mut virtual_sites = Vec::with_capacity(a.virtual_sites.len() + b.virtual_sites.len());
        virtual_sites.extend_from_slice(&a.virtual_sites);
        virtual_sites.extend(b.virtual_sites.iter().map(|vs| VirtualSite {
            site: vs.site + atom_off,
            atoms: [
                vs.atoms[0] + atom_off,
                vs.atoms[1] + atom_off,
                vs.atoms[2] + atom_off,
            ],
            ..*vs
        }));

        let component_count = residues
            .iter()
            .map(|r| r.component + 1)
            .max()
            .unwrap_or(0);
        let merged = System {
            atoms,
            residues,
            bonds,
            angles,
            dihedrals,
            exclusions,
            box_angstrom: [0.0; 3],
            component_count,
            solute_atom_count: atom_off + b.atoms.len(),
            water_residue_count: a.water_residue_count + b.water_residue_count,
            sodium_count: a.sodium_count + b.sodium_count,
            chloride_count: a.chloride_count + b.chloride_count,
            calcium_count: a.calcium_count + b.calcium_count,
            magnesium_count: a.magnesium_count + b.magnesium_count,
            cmaps,
            cmap_grids,
            virtual_sites,
        };
        let mut report = self.report.clone();
        report.output_sha256.clear();
        report.total_atoms = merged.atoms.len();
        report.residues = merged.residues.len();
        report.waters = self.report.waters + other.report.waters;
        report.sodium_ions = self.report.sodium_ions + other.report.sodium_ions;
        report.chloride_ions = self.report.chloride_ions + other.report.chloride_ions;
        report.calcium_ions = self.report.calcium_ions + other.report.calcium_ions;
        report.magnesium_ions = self.report.magnesium_ions + other.report.magnesium_ions;
        report.solute_charge = merged.atoms.iter().map(|atom| atom.charge).sum();
        report.total_charge = report.solute_charge;
        report.box_angstrom = [0.0; 3];
        report.closest_contact = None;
        report.closest_heavy_atom_contact = None;
        report.density_g_ml = None;
        Ok(Self {
            system: merged,
            report,
            metadata: self.metadata.clone(),
        })
    }

    /// Return a copy of this system with non-bonded TIP3P `WAT` molecules appended (each `[O, H1, H2]`).
    /// Matches GlySys's shipped `solvate.rs` TIP3P parameters (`OW`/`HW`) without invoking PDB solvent stripping.
    pub fn append_tip3p_waters(&self, waters: &[[Vec3; 3]]) -> crate::Result<Self> {
        let mut system = self.system.clone();
        let hoh_rad = 104.52_f64.to_radians();
        for (wi, pos) in waters.iter().enumerate() {
            let residue_index = system.residues.len();
            let first_atom = system.atoms.len();
            let component = system.component_count;
            for (name, atom_type, element, charge, mass, radius, epsilon, position) in [
                ("O", "OW", 8u8, -0.834, 16.0, 1.7683, 0.1520, pos[0]),
                ("H1", "HW", 1u8, 0.417, 1.008, 0.0, 0.0, pos[1]),
                ("H2", "HW", 1u8, 0.417, 1.008, 0.0, 0.0, pos[2]),
            ] {
                system.atoms.push(Atom {
                    name: name.into(),
                    atom_type: atom_type.into(),
                    element,
                    residue: residue_index,
                    charge,
                    mass,
                    radius,
                    epsilon,
                    position,
                });
            }
            system.bonds.push(Bond {
                atoms: [first_atom, first_atom + 1],
                force: 553.0,
                length: 0.9572,
            });
            system.bonds.push(Bond {
                atoms: [first_atom, first_atom + 2],
                force: 553.0,
                length: 0.9572,
            });
            system.angles.push(Angle {
                atoms: [first_atom + 1, first_atom, first_atom + 2],
                force: 100.0,
                radians: hoh_rad,
            });
            system.exclusions.extend([
                BTreeSet::from([first_atom + 1, first_atom + 2]),
                BTreeSet::from([first_atom, first_atom + 2]),
                BTreeSet::from([first_atom, first_atom + 1]),
            ]);
            system.residues.push(Residue {
                name: "WAT".into(),
                number: wi as i32 + 1,
                insertion_code: None,
                chain: "W".into(),
                first_atom,
                atom_count: 3,
                component,
            });
            system.component_count += 1;
            system.water_residue_count += 1;
        }
        system.solute_atom_count = system.atoms.len();
        let mut report = self.report.clone();
        report.output_sha256.clear();
        report.total_atoms = system.atoms.len();
        report.residues = system.residues.len();
        report.waters += waters.len();
        Ok(Self {
            system,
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
