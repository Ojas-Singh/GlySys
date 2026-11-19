pub(crate) mod amber;
pub(crate) mod gromacs;
pub(crate) mod mmcif;

use crate::glycan_view::fixed;
use crate::model::System;

const PDB_MAX_RESIDUE_NUMBER: usize = 9_999;
const PDB_CHAIN_IDS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

pub(crate) fn element_symbol(atomic_number: u8) -> &'static str {
    match atomic_number {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        11 => "Na",
        12 => "Mg",
        15 => "P",
        16 => "S",
        17 => "Cl",
        19 => "K",
        20 => "Ca",
        26 => "Fe",
        29 => "Cu",
        30 => "Zn",
        53 => "I",
        _ => "X",
    }
}

/// Serialize a fully parameterized (possibly solvated) system as PDB text.
pub(crate) fn write_pdb_system(system: &System) -> String {
    let mut output = String::new();
    if system.box_angstrom.iter().all(|length| *length > 0.0) {
        // Orthorhombic periodic box for solvated systems; zeros mean
        // nonperiodic, in which case no record is written.
        output.push_str(&format!(
            "CRYST1{:>9.3}{:>9.3}{:>9.3}  90.00  90.00  90.00 P 1           1\n",
            system.box_angstrom[0], system.box_angstrom[1], system.box_angstrom[2],
        ));
    }
    let mut serial = 0;
    let addresses = pdb_residue_addresses(system);
    for (index, residue) in system.residues.iter().enumerate() {
        let is_protein = crate::pdb::PROTEIN_RESIDUES.contains(&residue.name.as_str());
        let record = if is_protein { "ATOM  " } else { "HETATM" };
        let address = &addresses[index];
        let chain_ends = system.residues.get(index + 1).is_none_or(|_| {
            addresses
                .get(index + 1)
                .is_none_or(|next| next.chain != address.chain)
        });
        for atom in system
            .atoms
            .iter()
            .skip(residue.first_atom)
            .take(residue.atom_count)
        {
            serial += 1;
            // PDB atom serials are fixed to five columns. Repeating serials
            // after the format limit is preferable to shifting x/y/z columns;
            // the complete unique atom identity remains in the topology files.
            let pdb_serial = (serial - 1) % 99_999 + 1;
            let insertion = residue.insertion_code.unwrap_or(' ');
            let element = format!("{:>2}", element_symbol(atom.element));
            output.push_str(&format!(
                "{record}{pdb_serial:>5} {:<4} {} {:1}{:>4}{insertion}   {}{}{}{:>6.2}{:>6.2}          {element}\n",
                atom.name.get(..4).unwrap_or(&atom.name),
                pdb_residue_name(&residue.name),
                address.chain,
                address.number,
                fixed(atom.position.x, 8, 3),
                fixed(atom.position.y, 8, 3),
                fixed(atom.position.z, 8, 3),
                1.00f64,
                0.00f64,
            ));
        }
        if chain_ends {
            output.push_str("TER\n");
        }
    }
    output.push_str("END\n");
    output
}

/// A residue name in the PDB residue-name columns 18-20; a four-character
/// name takes column 21 as well (the CHARMM and GROMACS convention), longer
/// names are cut to four (`system.cif` keeps them).
fn pdb_residue_name(name: &str) -> String {
    match name.len() {
        0..=3 => format!("{name:>3}"),
        _ => name.get(..4).unwrap_or(name).to_string(),
    }
}

/// Why `system.pdb` cannot hold the solute exactly (empty when it can).
///
/// The solvent never counts: water and ions are written in synthetic chains
/// of 9,999 residues, and serials repeat after 99,999, by design. The solute
/// needs at most 99,999 atoms, one-character chains, residue numbers -999 to
/// 9999, residue names of three and atom names of four characters, and
/// coordinates within -999.999 and 9999.999 Å.
pub(crate) fn pdb_limits(system: &System) -> Vec<String> {
    let mut reasons = Vec::new();
    let solute = system
        .residues
        .iter()
        .filter(|residue| residue.first_atom < system.solute_atom_count)
        .collect::<Vec<_>>();
    if system.solute_atom_count > 99_999 {
        reasons.push(format!(
            "{} solute atoms (PDB serials stop at 99,999)",
            system.solute_atom_count
        ));
    }
    if let Some(residue) = solute
        .iter()
        .find(|residue| residue.chain.chars().count() > 1)
    {
        reasons.push(format!(
            "chain identifier {} is longer than one character",
            residue.chain
        ));
    }
    if let Some(residue) = solute
        .iter()
        .find(|residue| !(-999..=PDB_MAX_RESIDUE_NUMBER as i32).contains(&residue.number))
    {
        reasons.push(format!(
            "residue number {} is outside -999 to 9999",
            residue.number
        ));
    }
    if let Some(residue) = solute.iter().find(|residue| residue.name.len() > 3) {
        reasons.push(format!(
            "residue name {} is longer than three characters",
            residue.name
        ));
    }
    let solute_atoms = &system.atoms[..system.solute_atom_count.min(system.atoms.len())];
    if let Some(atom) = solute_atoms.iter().find(|atom| atom.name.len() > 4) {
        reasons.push(format!(
            "atom name {} is longer than four characters",
            atom.name
        ));
    }
    if solute_atoms.iter().any(|atom| {
        [atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .any(|value| !(-999.999..=9999.999).contains(value))
    }) {
        reasons.push("coordinates outside -999.999 to 9999.999 Å".into());
    }
    reasons
}

/// Whether the PDB columns hold every solute residue's identity.
pub(crate) fn pdb_holds_solute(system: &System) -> bool {
    system
        .residues
        .iter()
        .filter(|residue| residue.first_atom < system.solute_atom_count)
        .all(|residue| {
            residue.chain.chars().count() <= 1
                && (-999..=PDB_MAX_RESIDUE_NUMBER as i32).contains(&residue.number)
                && residue.name.len() <= 3
        })
}

/// The system as mmCIF, with every identifier exact (see [`mmcif`]).
pub(crate) fn write_mmcif_system(system: &System, name: &str) -> String {
    let mut polymer_index = vec![None; system.residues.len()];
    let mut next_in_chain = std::collections::HashMap::<&str, usize>::new();
    for (index, residue) in system.residues.iter().enumerate() {
        let polymer = crate::pdb::PROTEIN_RESIDUES.contains(&residue.name.as_str())
            || crate::pdb::NUCLEIC_RESIDUES.contains(&residue.name.trim_end_matches(['5', '3']));
        if polymer && residue.first_atom < system.solute_atom_count {
            let next = next_in_chain.entry(residue.chain.as_str()).or_default();
            polymer_index[index] = Some(*next);
            *next += 1;
        }
    }
    let addresses = pdb_residue_addresses(system);
    let chains = system
        .residues
        .iter()
        .zip(&addresses)
        .map(|(residue, address)| {
            if residue.first_atom < system.solute_atom_count {
                residue.chain.clone()
            } else {
                address.chain.to_string()
            }
        })
        .collect::<Vec<_>>();
    let mut atoms = Vec::with_capacity(system.atoms.len());
    for (index, residue) in system.residues.iter().enumerate() {
        let protein = crate::pdb::PROTEIN_RESIDUES.contains(&residue.name.as_str());
        let solute = residue.first_atom < system.solute_atom_count;
        for atom in &system.atoms[residue.atom_range()] {
            atoms.push(mmcif::CifAtom {
                hetero: !protein,
                name: &atom.name,
                altloc: None,
                residue_name: &residue.name,
                chain: &chains[index],
                number: if solute {
                    residue.number
                } else {
                    addresses[index].number
                },
                insertion_code: residue.insertion_code,
                polymer_index: polymer_index[index],
                position: [atom.position.x, atom.position.y, atom.position.z],
                occupancy: 1.0,
                b_factor: 0.0,
                element: element_symbol(atom.element),
                charge: 0,
            });
        }
    }
    // Bonds between residues other than the polymer backbone: glycosidic,
    // glycan-protein and disulfide bonds.
    let mut connections = Vec::new();
    for bond in &system.bonds {
        let [first, second] = bond.atoms;
        let (a, b) = (&system.atoms[first], &system.atoms[second]);
        if a.residue == b.residue {
            continue;
        }
        let backbone = matches!(
            (a.name.as_str(), b.name.as_str()),
            ("C", "N") | ("N", "C") | ("O3'", "P") | ("P", "O3'")
        ) && polymer_index[a.residue].is_some()
            && polymer_index[b.residue].is_some();
        if backbone {
            continue;
        }
        connections.push(mmcif::CifConnection {
            kind: if a.element == 16 && b.element == 16 {
                "disulf"
            } else {
                "covale"
            },
            first,
            second,
            distance: a.position.distance2(b.position).sqrt(),
        });
    }
    let cell = system
        .box_angstrom
        .iter()
        .all(|length| *length > 0.0)
        .then(|| mmcif::CifCell {
            lengths: system.box_angstrom,
            angles: [90.0; 3],
            space_group: "P 1".into(),
            z: Some(1),
        });
    mmcif::write(
        name,
        &[format!(
            "GlySys {} prepared system",
            env!("CARGO_PKG_VERSION")
        )],
        cell.as_ref(),
        &atoms,
        &connections,
        &[],
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PdbResidueAddress {
    chain: char,
    number: i32,
}

/// PDB can only hold a four-character residue number.  A solvated protein can
/// easily exceed that limit, so solvent and ions are split into consecutive
/// synthetic chains before serializing.  This keeps every coordinate column
/// fixed-width for PDB readers such as Mol* while topology writers retain the
/// original full system identity.
///
/// Solute chains longer than one character get unused one-character
/// identifiers (in order of appearance, before the solvent's), and solute
/// residue numbers beyond 9999 are written modulo 10,000 (below -999, as
/// -999), the convention of GROMACS, OpenMM and cpptraj; `system.cif` holds
/// the exact identifiers whenever this happens (see [`pdb_limits`]).
fn pdb_residue_addresses(system: &System) -> Vec<PdbResidueAddress> {
    let solute = system
        .residues
        .iter()
        .filter(|residue| residue.first_atom < system.solute_atom_count);
    let used_solute_chains = solute
        .clone()
        .filter(|residue| residue.chain.chars().count() <= 1)
        .filter_map(|residue| residue.chain.chars().next())
        .collect::<std::collections::BTreeSet<_>>();
    let mut available_chains = PDB_CHAIN_IDS
        .iter()
        .map(|id| *id as char)
        .filter(|id| !used_solute_chains.contains(id));
    let mut long_chains = std::collections::HashMap::<&str, char>::new();
    for residue in solute {
        if residue.chain.chars().count() > 1 && !long_chains.contains_key(residue.chain.as_str()) {
            let chain = available_chains
                .next()
                .unwrap_or_else(|| residue.chain.chars().next().unwrap_or('A'));
            long_chains.insert(residue.chain.as_str(), chain);
        }
    }

    let mut solvent_chains = Vec::new();
    let mut ion_chains = Vec::new();
    let mut water_index = 0usize;
    let mut ion_index = 0usize;

    system
        .residues
        .iter()
        .map(|residue| match residue.name.as_str() {
            "WAT" => {
                let segment = water_index / PDB_MAX_RESIDUE_NUMBER;
                while solvent_chains.len() <= segment {
                    solvent_chains.push(available_chains.next().unwrap_or('W'));
                }
                let address = PdbResidueAddress {
                    chain: solvent_chains[segment],
                    number: (water_index % PDB_MAX_RESIDUE_NUMBER + 1) as i32,
                };
                water_index += 1;
                address
            }
            "NA" | "CL" => {
                let segment = ion_index / PDB_MAX_RESIDUE_NUMBER;
                while ion_chains.len() <= segment {
                    ion_chains.push(available_chains.next().unwrap_or('I'));
                }
                let address = PdbResidueAddress {
                    chain: ion_chains[segment],
                    number: (ion_index % PDB_MAX_RESIDUE_NUMBER + 1) as i32,
                };
                ion_index += 1;
                address
            }
            _ => PdbResidueAddress {
                chain: long_chains
                    .get(residue.chain.as_str())
                    .copied()
                    .unwrap_or_else(|| residue.chain.chars().next().unwrap_or('A')),
                number: if residue.number > PDB_MAX_RESIDUE_NUMBER as i32 {
                    residue.number % 10_000
                } else {
                    residue.number.max(-999)
                },
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::model::{Atom, Residue, System, Vec3};

    use super::write_pdb_system;

    #[test]
    fn large_solvent_pdb_keeps_fixed_coordinate_columns() {
        let residue_count = 10_001;
        let mut atoms = Vec::with_capacity(residue_count);
        let mut residues = Vec::with_capacity(residue_count);
        for index in 0..residue_count {
            atoms.push(Atom {
                name: "O".into(),
                atom_type: "OW".into(),
                element: 8,
                residue: index,
                charge: -0.834,
                mass: 16.0,
                radius: 1.0,
                epsilon: 0.0,
                position: Vec3 {
                    x: 12.345,
                    y: 67.89,
                    z: -1.234,
                },
            });
            residues.push(Residue {
                name: "WAT".into(),
                number: index as i32 + 1,
                insertion_code: None,
                chain: "W".into(),
                first_atom: index,
                atom_count: 1,
                component: index,
            });
        }
        let system = System {
            atoms,
            residues,
            bonds: Vec::new(),
            angles: Vec::new(),
            dihedrals: Vec::new(),
            exclusions: vec![BTreeSet::new(); residue_count],
            box_angstrom: [80.0; 3],
            component_count: residue_count,
            solute_atom_count: 0,
            water_residue_count: residue_count,
            sodium_count: 0,
            chloride_count: 0,
            calcium_count: 0,
            magnesium_count: 0,
        };

        let pdb = write_pdb_system(&system);
        let atoms = pdb
            .lines()
            .filter(|line| line.starts_with("HETATM"))
            .collect::<Vec<_>>();
        assert_eq!(atoms.len(), residue_count);
        for line in [atoms[0], atoms[9_998], atoms[9_999], atoms[10_000]] {
            assert_eq!(line.len(), 78);
            assert_eq!(line[30..38].trim(), "12.345");
            assert_eq!(line[38..46].trim(), "67.890");
            assert_eq!(line[46..54].trim(), "-1.234");
        }
        assert_eq!(atoms[9_998][22..26].trim(), "9999");
        assert_eq!(atoms[9_999][22..26].trim(), "1");
        assert_ne!(&atoms[9_998][21..22], &atoms[9_999][21..22]);
    }
}
