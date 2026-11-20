//! Hydrogen mass repartitioning (HMR).
//!
//! Every hydrogen gets `factor` times the hydrogen mass of the Amber, GLYCAM
//! and TIP3P parameters (1.008 Da; factor 3 gives 3.024 Da) and the heavy
//! atom it is bonded to gives up the difference, so the mass of every
//! molecule, and the density, are unchanged. This is ParmEd's
//! `HMassRepartition` (Hopkins et al., J. Chem. Theory Comput. 2015, 11,
//! 1864), which leaves water alone; with `water` set the water hydrogens are
//! repartitioned too, as GROMACS' `mass-repartition-factor` does (its factor
//! multiplies the lightest mass of the system, which in these force fields
//! is the 1.008 Da hydrogen).
//!
//! The masses follow from the factor alone: repartitioning a system that is
//! already repartitioned with the same factor leaves it unchanged, another
//! factor gives the masses that factor gives from the standard masses, and
//! factor 1 restores the standard masses.

use crate::model::System;
use crate::{BuildError, Result};

/// Hydrogen mass of the Amber, GLYCAM, TIP3P and OpenFF parameters, Da.
pub const HYDROGEN_MASS_AMU: f64 = 1.008;

/// Factor that allows a 4 fs time step with constrained bonds to hydrogen
/// (3.024 Da hydrogens; GROMACS' recommendation and ParmEd's default).
pub const DEFAULT_MASS_REPARTITION_FACTOR: f64 = 3.0;

/// Residue names of rigid three-site water (as `glysys_energy::pbc` reads
/// them).
const WATER_RESIDUES: [&str; 4] = ["HOH", "WAT", "TIP3", "TIP"];

/// What repartitioning did, as recorded in the manifest.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct MassRepartitionReport {
    /// Multiple of 1.008 Da every repartitioned hydrogen carries.
    pub factor: f64,
    /// Mass of every repartitioned hydrogen, Da.
    pub hydrogen_mass_amu: f64,
    /// Whether water hydrogens were repartitioned too.
    pub water: bool,
    /// Hydrogens that carry `hydrogen_mass_amu`.
    pub hydrogens: usize,
    /// Lightest atom other than a hydrogen afterwards, Da.
    pub lightest_heavy_atom_amu: f64,
}

pub(crate) fn validate_factor(factor: f64) -> Result<()> {
    if !factor.is_finite() || factor < 1.0 {
        return Err(BuildError::InvalidOption(format!(
            "mass repartitioning factor {factor} must be finite and at least 1"
        )));
    }
    Ok(())
}

/// Atoms of rigid three-site water residues.
pub(crate) fn water_atoms(system: &System) -> Vec<bool> {
    let mut water = vec![false; system.atoms.len()];
    for residue in &system.residues {
        // three-site water, or four-site with its massless extra point last
        let sites = residue.atom_count == 3
            || (residue.atom_count == 4 && system.atoms[residue.first_atom + 3].element == 0);
        if sites && WATER_RESIDUES.contains(&residue.name.as_str()) {
            for flag in &mut water[residue.first_atom..residue.first_atom + residue.atom_count] {
                *flag = true;
            }
        }
    }
    water
}

fn describe(system: &System, atom: usize) -> String {
    let a = &system.atoms[atom];
    let r = &system.residues[a.residue];
    format!(
        "{}:{}{} {} {}",
        r.chain,
        r.number,
        r.insertion_code.map(String::from).unwrap_or_default(),
        r.name,
        a.name
    )
}

/// The masses after repartitioning, in atom order, and the report.
pub(crate) fn repartitioned_masses(
    system: &System,
    factor: f64,
    water: bool,
) -> Result<(Vec<f64>, MassRepartitionReport)> {
    validate_factor(factor)?;
    let target = factor * HYDROGEN_MASS_AMU;
    let is_water = water_atoms(system);
    let mut heavy_neighbors = vec![Vec::new(); system.atoms.len()];
    for bond in &system.bonds {
        let [a, b] = bond.atoms;
        if system.atoms[b].element != 1 {
            heavy_neighbors[a].push(b);
        }
        if system.atoms[a].element != 1 {
            heavy_neighbors[b].push(a);
        }
    }
    let mut masses: Vec<f64> = system.atoms.iter().map(|atom| atom.mass).collect();
    let mut partners = Vec::new();
    let mut hydrogens = 0;
    for (atom, properties) in system.atoms.iter().enumerate() {
        if properties.element != 1 || (is_water[atom] && !water) {
            continue;
        }
        let partner = match heavy_neighbors[atom].as_slice() {
            [partner] => *partner,
            [] => {
                return Err(BuildError::InvalidOption(format!(
                    "cannot repartition the mass of hydrogen {}: it is bonded to no heavy atom",
                    describe(system, atom)
                )));
            }
            _ => {
                return Err(BuildError::InvalidOption(format!(
                    "cannot repartition the mass of hydrogen {}: it is bonded to more than one heavy atom",
                    describe(system, atom)
                )));
            }
        };
        // The heavy atom takes back what this hydrogen carries above the
        // standard mass now and gives what it carries above it afterwards,
        // so the result does not depend on earlier repartitioning.
        masses[partner] -= target - masses[atom];
        masses[atom] = target;
        partners.push(partner);
        hydrogens += 1;
    }
    // GROMACS' rule: no atom a hydrogen hangs on may end up lighter than the
    // hydrogen (a methyl carbon keeps 5.96 Da at factor 3).
    partners.sort_unstable();
    partners.dedup();
    for &partner in &partners {
        if masses[partner] < target || masses[partner].is_nan() {
            return Err(BuildError::InvalidOption(format!(
                "mass repartitioning factor {factor} leaves {} with {:.3} Da, less than its hydrogens' {target:.3} Da; use a smaller factor",
                describe(system, partner),
                masses[partner]
            )));
        }
    }
    let lightest_heavy_atom_amu = system
        .atoms
        .iter()
        .zip(&masses)
        // extra points (element 0) carry no mass
        .filter(|(atom, _)| atom.element != 1 && atom.element != 0)
        .map(|(_, mass)| *mass)
        .fold(f64::INFINITY, f64::min);
    Ok((
        masses,
        MassRepartitionReport {
            factor,
            hydrogen_mass_amu: target,
            water,
            hydrogens,
            lightest_heavy_atom_amu: if lightest_heavy_atom_amu.is_finite() {
                lightest_heavy_atom_amu
            } else {
                0.0
            },
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Atom, Bond, Residue, Vec3};
    use std::collections::BTreeSet;

    fn atom(name: &str, element: u8, mass: f64, residue: usize) -> Atom {
        Atom {
            name: name.into(),
            atom_type: name.into(),
            element,
            residue,
            charge: 0.0,
            mass,
            radius: 1.0,
            epsilon: 0.1,
            position: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        }
    }

    /// Methanol (C with three H, O with one H) and one TIP3P water.
    fn methanol_and_water() -> System {
        let atoms = vec![
            atom("C", 6, 12.01, 0),
            atom("H1", 1, 1.008, 0),
            atom("H2", 1, 1.008, 0),
            atom("H3", 1, 1.008, 0),
            atom("O", 8, 16.0, 0),
            atom("HO", 1, 1.008, 0),
            atom("OW", 8, 16.0, 1),
            atom("HW1", 1, 1.008, 1),
            atom("HW2", 1, 1.008, 1),
        ];
        let bond = |a, b| Bond {
            atoms: [a, b],
            force: 300.0,
            length: 1.0,
        };
        let residue = |name: &str, first_atom, atom_count| Residue {
            name: name.into(),
            number: first_atom as i32,
            insertion_code: None,
            chain: "A".into(),
            first_atom,
            atom_count,
            component: 0,
        };
        System {
            exclusions: vec![BTreeSet::new(); atoms.len()],
            atoms,
            residues: vec![residue("MOH", 0, 6), residue("WAT", 6, 3)],
            bonds: vec![
                bond(0, 1),
                bond(0, 2),
                bond(3, 0),
                bond(0, 4),
                bond(4, 5),
                bond(6, 7),
                bond(6, 8),
            ],
            angles: Vec::new(),
            dihedrals: Vec::new(),
            box_angstrom: [0.0; 3],
            component_count: 1,
            solute_atom_count: 6,
            water_residue_count: 1,
            sodium_count: 0,
            chloride_count: 0,
            calcium_count: 0,
            magnesium_count: 0,
            cmaps: Vec::new(),
            cmap_grids: Vec::new(),
            virtual_sites: Vec::new(),
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn hydrogens_take_mass_from_their_heavy_atom_and_water_is_left_alone() {
        let system = methanol_and_water();
        let total: f64 = system.atoms.iter().map(|a| a.mass).sum();
        let (masses, report) = repartitioned_masses(&system, 3.0, false).unwrap();
        assert!(close(masses[0], 12.01 - 3.0 * 2.016));
        assert!(close(masses[4], 16.0 - 2.016));
        for hydrogen in [1, 2, 3, 5] {
            assert!(close(masses[hydrogen], 3.024));
        }
        assert_eq!(&masses[6..], &[16.0, 1.008, 1.008]);
        assert!(close(masses.iter().sum::<f64>(), total));
        assert_eq!(report.hydrogens, 4);
        assert!(close(report.lightest_heavy_atom_amu, 12.01 - 6.048));

        let (with_water, report) = repartitioned_masses(&system, 3.0, true).unwrap();
        assert_eq!(report.hydrogens, 6);
        assert!(close(with_water[6], 16.0 - 2.0 * 2.016));
        assert!(close(with_water[7], 3.024) && close(with_water[8], 3.024));
        assert!(close(with_water.iter().sum::<f64>(), total));
    }

    #[test]
    fn masses_depend_on_the_factor_alone() {
        let mut system = methanol_and_water();
        let (three, _) = repartitioned_masses(&system, 3.0, false).unwrap();
        for (atom, mass) in system.atoms.iter_mut().zip(&three) {
            atom.mass = *mass;
        }
        let (again, _) = repartitioned_masses(&system, 3.0, false).unwrap();
        assert_eq!(again, three);
        let (back, _) = repartitioned_masses(&system, 1.0, false).unwrap();
        let standard: Vec<f64> = methanol_and_water().atoms.iter().map(|a| a.mass).collect();
        for (a, b) in back.iter().zip(&standard) {
            assert!(close(*a, *b));
        }
    }

    #[test]
    fn a_heavy_atom_lighter_than_its_hydrogens_is_refused() {
        let system = methanol_and_water();
        // factor 4: the methyl carbon would keep 12.01 - 9.072 = 2.94 Da
        let error = repartitioned_masses(&system, 4.0, false).unwrap_err();
        assert!(error.to_string().contains("MOH C"), "{error}");
        assert!(repartitioned_masses(&system, 0.5, false).is_err());
        assert!(repartitioned_masses(&system, f64::NAN, false).is_err());
        let mut lone = methanol_and_water();
        lone.bonds.retain(|bond| bond.atoms != [4, 5]);
        assert!(repartitioned_masses(&lone, 3.0, false).is_err());
    }
}
