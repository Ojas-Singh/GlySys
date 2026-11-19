//! PDB output of a repaired structure.

use std::collections::HashMap;

use super::chemistry::standard_atom_name;
use super::geometry::distance;
use super::work::{ResidueKind, Work};
use crate::pdb::{UnitCell, encode_hybrid36};
use crate::writers::mmcif::{CifAtom, CifCell, CifConnection};

/// Residue and atom naming convention of the written PDB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Naming {
    /// wwPDB names (HIS, CYS, ASN, NAG); protonation is carried by hydrogens.
    #[default]
    Pdb,
    /// Amber/GLYCAM names (HID/HIE/HIP, CYX, ASH, NLN, GLYCAM sugar codes).
    Amber,
}

pub(crate) fn residue_name(
    work: &Work,
    index: usize,
    naming: Naming,
    glycam: &HashMap<usize, String>,
) -> String {
    let residue = &work.residues[index];
    match (naming, residue.kind) {
        (Naming::Pdb, ResidueKind::Protein) => residue.name.clone(),
        (Naming::Amber, ResidueKind::Protein) => match residue.name.as_str() {
            "NH2" => "NHE".into(),
            "HIS" => residue.variant.clone().unwrap_or_else(|| "HIE".into()),
            _ => residue
                .variant
                .clone()
                .unwrap_or_else(|| residue.name.clone()),
        },
        (Naming::Amber, ResidueKind::Glycan) => glycam
            .get(&index)
            .cloned()
            .unwrap_or_else(|| residue.input_name.clone()),
        (_, ResidueKind::Nucleic) | (_, ResidueKind::Water) => residue.name.clone(),
        _ => residue.input_name.clone(),
    }
}

fn format_atom_name(name: &str, element: &str) -> String {
    if name.len() >= 4 || element.len() == 2 {
        format!("{name:<4}")
    } else {
        format!(" {name:<3}")
    }
}

/// Serialize the working structure as a PDB file. Check [`pdb_limits`]
/// first: this writer assumes the structure fits the PDB columns.
pub(crate) fn write(
    work: &Work,
    naming: Naming,
    glycam: &HashMap<usize, String>,
    remarks: &[String],
    cell: Option<&UnitCell>,
) -> String {
    let mut out = String::new();
    for remark in remarks {
        out.push_str(&format!("REMARK 250 {remark}\n"));
    }
    if let Some(cell) = cell {
        out.push_str(&format!(
            "CRYST1{:>9.3}{:>9.3}{:>9.3}{:>7.2}{:>7.2}{:>7.2} {:<11}{:>4}\n",
            cell.lengths[0],
            cell.lengths[1],
            cell.lengths[2],
            cell.angles[0],
            cell.angles[1],
            cell.angles[2],
            cell.space_group.get(..11).unwrap_or(&cell.space_group),
            cell.z.map(|z| z.to_string()).unwrap_or_default(),
        ));
    }
    let index_of = work.index_of();
    let names = (0..work.residues.len())
        .map(|index| residue_name(work, index, naming, glycam))
        .collect::<Vec<_>>();
    // SSBOND and LINK records from explicit inter-residue bonds.
    let mut ssbond = 0;
    for ((uid_a, atom_a), (uid_b, atom_b)) in &work.bonds {
        let (Some(&a), Some(&b)) = (index_of.get(uid_a), index_of.get(uid_b)) else {
            continue;
        };
        let (ra, rb) = (&work.residues[a], &work.residues[b]);
        let (Some(pa), Some(pb)) = (ra.position(atom_a), rb.position(atom_b)) else {
            continue;
        };
        if atom_a == "SG" && atom_b == "SG" && ra.name == "CYS" && rb.name == "CYS" {
            ssbond += 1;
            out.push_str(&format!(
                "SSBOND {:>3} CYS {:1} {:>4}{:1}   CYS {:1} {:>4}{:1}{:23}{:>6} {:>6} {:>5.2}\n",
                ssbond,
                ra.chain,
                ra.number,
                ra.icode.unwrap_or(' '),
                rb.chain,
                rb.number,
                rb.icode.unwrap_or(' '),
                "",
                "1555",
                "1555",
                distance(pa, pb)
            ));
        } else {
            out.push_str(&format!(
                "LINK        {:<4} {:>3} {:1}{:>4}{:1}               {:<4} {:>3} {:1}{:>4}{:1}  {:>6} {:>6} {:>5.2}\n",
                format_atom_name(atom_a, &ra.atom(atom_a).map(|x| x.element.clone()).unwrap_or_default()),
                names[a],
                ra.chain,
                ra.number,
                ra.icode.unwrap_or(' '),
                format_atom_name(atom_b, &rb.atom(atom_b).map(|x| x.element.clone()).unwrap_or_default()),
                names[b],
                rb.chain,
                rb.number,
                rb.icode.unwrap_or(' '),
                "1555",
                "1555",
                distance(pa, pb)
            ));
        }
    }

    let mut serial = 0u32;
    let mut serials = HashMap::<(usize, usize), u32>::new();
    for (index, residue) in work.residues.iter().enumerate() {
        let record = if residue.is_polymer() && !residue.is_cap() {
            "ATOM  "
        } else {
            "HETATM"
        };
        let amber_name = residue
            .template
            .clone()
            .unwrap_or_else(|| residue.name.clone());
        for (atom_index, atom) in residue.atoms.iter().enumerate() {
            serial += 1;
            serials.insert((index, atom_index), serial);
            let name = if naming == Naming::Pdb {
                standard_atom_name(&amber_name, &atom.name)
            } else {
                atom.name.clone()
            };
            let element = if atom.element.len() == 2 {
                format!(
                    "{}{}",
                    &atom.element[..1],
                    atom.element[1..].to_ascii_lowercase()
                )
            } else {
                atom.element.clone()
            };
            let number = if (-999..=9999).contains(&residue.number) {
                format!("{:>4}", residue.number)
            } else {
                encode_hybrid36(residue.number.max(0) as u32, 4)
            };
            out.push_str(&format!(
                "{record}{:>5} {} {:>3} {:1}{}{:1}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}\n",
                encode_hybrid36(serial, 5),
                format_atom_name(&name, &atom.element),
                names[index],
                residue.chain.chars().next().unwrap_or(' '),
                number,
                residue.icode.unwrap_or(' '),
                atom.position[0],
                atom.position[1],
                atom.position[2],
                atom.occupancy,
                atom.b_factor,
                element.to_ascii_uppercase(),
            ));
        }
        // TER closes every polymer segment: chain ends and unbridged breaks.
        let in_polymer = residue.is_polymer() || residue.prev.is_some() || residue.next.is_some();
        if in_polymer && residue.next != Some(index + 1) {
            serial += 1;
            out.push_str(&format!(
                "TER   {:>5}      {:>3} {:1}{:>4}{:1}\n",
                encode_hybrid36(serial, 5),
                names[index],
                residue.chain.chars().next().unwrap_or(' '),
                residue.number,
                residue.icode.unwrap_or(' ')
            ));
        }
    }

    // CONECT: heterogen covalent bonds and explicit inter-residue bonds.
    let conect = conect_pairs(work)
        .into_iter()
        .map(|(first, second)| (serials[&first], serials[&second]))
        .collect::<Vec<_>>();
    let mut partners = std::collections::BTreeMap::<u32, Vec<u32>>::new();
    for (a, b) in conect {
        partners.entry(a).or_default().push(b);
        partners.entry(b).or_default().push(a);
    }
    for (atom, mut bonded) in partners {
        bonded.sort_unstable();
        bonded.dedup();
        for chunk in bonded.chunks(4) {
            out.push_str(&format!("CONECT{}", encode_hybrid36(atom, 5)));
            for other in chunk {
                out.push_str(&encode_hybrid36(*other, 5));
            }
            out.push('\n');
        }
    }
    out.push_str("END\n");
    out
}

/// The bonds the PDB output lists as CONECT records, as (residue index,
/// atom index) pairs: covalent bonds inside heterogen residues (by
/// distance) and the explicit inter-residue bonds.
fn conect_pairs(work: &Work) -> Vec<((usize, usize), (usize, usize))> {
    let index_of = work.index_of();
    let mut conect = Vec::new();
    for (index, residue) in work.residues.iter().enumerate() {
        if residue.is_polymer() || matches!(residue.kind, ResidueKind::Water | ResidueKind::Ion) {
            continue;
        }
        if residue.atoms.len() > 400 {
            continue;
        }
        for (i, first) in residue.atoms.iter().enumerate() {
            for (j, second) in residue.atoms.iter().enumerate().skip(i + 1) {
                let limit = if first.is_hydrogen() || second.is_hydrogen() {
                    if first.is_hydrogen() && second.is_hydrogen() {
                        continue;
                    }
                    1.35
                } else {
                    1.95
                };
                if distance(first.position, second.position) < limit {
                    conect.push(((index, i), (index, j)));
                }
            }
        }
    }
    for ((uid_a, atom_a), (uid_b, atom_b)) in &work.bonds {
        let (Some(&a), Some(&b)) = (index_of.get(uid_a), index_of.get(uid_b)) else {
            continue;
        };
        let find = |residue: usize, name: &str| {
            work.residues[residue]
                .atoms
                .iter()
                .position(|atom| atom.name == name)
                .map(|atom| (residue, atom))
        };
        if let (Some(first), Some(second)) = (find(a, atom_a), find(b, atom_b)) {
            conect.push((first, second));
        }
    }
    conect
}

/// Why the repaired structure cannot be written as PDB (empty when it can):
/// more than 99,999 atoms, chain identifiers longer than one character,
/// residue numbers outside -999 to 9999, residue names longer than three or
/// atom names longer than four characters, coordinates outside the eight
/// coordinate columns, or B-factors/occupancies outside their six.
pub(crate) fn pdb_limits(
    work: &Work,
    naming: Naming,
    glycam: &HashMap<usize, String>,
) -> Vec<String> {
    let mut reasons = Vec::new();
    let atoms = work.residues.iter().map(|r| r.atoms.len()).sum::<usize>();
    // TER records take serials too.
    let ter = work.residues.iter().filter(|r| r.is_polymer()).count();
    if atoms + ter > 99_999 {
        reasons.push(format!("{atoms} atoms (PDB serials stop at 99,999)"));
    }
    let mut first = |condition: &dyn Fn(usize) -> Option<String>| {
        if let Some(reason) = (0..work.residues.len()).find_map(condition) {
            reasons.push(reason);
        }
    };
    first(&|index| {
        let chain = &work.residues[index].chain;
        (chain.chars().count() > 1 || !chain.is_ascii())
            .then(|| format!("chain identifier {chain} is longer than one character"))
    });
    first(&|index| {
        let number = work.residues[index].number;
        (!(-999..=9999).contains(&number))
            .then(|| format!("residue number {number} is outside -999 to 9999"))
    });
    first(&|index| {
        let name = residue_name(work, index, naming, glycam);
        (name.len() > 3).then(|| format!("residue name {name} is longer than three characters"))
    });
    first(&|index| {
        work.residues[index]
            .atoms
            .iter()
            .find(|atom| atom.name.len() > 4)
            .map(|atom| format!("atom name {} is longer than four characters", atom.name))
    });
    first(&|index| {
        let residue = &work.residues[index];
        residue
            .atoms
            .iter()
            .find(|atom| atom.position.iter().any(|value| !(-999.999..=9999.999).contains(value)))
            .map(|atom| {
                format!(
                    "{} {} at ({:.1}, {:.1}, {:.1}) lies outside the PDB coordinate columns (-999.999 to 9999.999 Å)",
                    residue.label(),
                    atom.name,
                    atom.position[0],
                    atom.position[1],
                    atom.position[2]
                )
            })
    });
    first(&|index| {
        let residue = &work.residues[index];
        residue
            .atoms
            .iter()
            .find(|atom| {
                !(-99.99..=999.99).contains(&atom.b_factor)
                    || !(-99.99..=999.99).contains(&atom.occupancy)
            })
            .map(|atom| {
                format!(
                    "{} {} has a B-factor or occupancy wider than six columns",
                    residue.label(),
                    atom.name
                )
            })
    });
    reasons
}

/// Serialize the working structure as mmCIF: the same atoms, names and bonds
/// as [`write`], with inter-residue bonds as typed `_struct_conn` rows
/// (`disulf`, `metalc`, `covale`) and the other CONECT bonds as
/// `_glysys_conect`.
pub(crate) fn write_mmcif(
    work: &Work,
    naming: Naming,
    glycam: &HashMap<usize, String>,
    remarks: &[String],
    cell: Option<&UnitCell>,
) -> String {
    let index_of = work.index_of();
    let names = (0..work.residues.len())
        .map(|index| residue_name(work, index, naming, glycam))
        .collect::<Vec<_>>();
    let mut first_atom = Vec::with_capacity(work.residues.len());
    let mut atom_names = Vec::new();
    let mut elements = Vec::new();
    for residue in &work.residues {
        first_atom.push(atom_names.len());
        let amber_name = residue
            .template
            .clone()
            .unwrap_or_else(|| residue.name.clone());
        for atom in &residue.atoms {
            atom_names.push(if naming == Naming::Pdb {
                standard_atom_name(&amber_name, &atom.name)
            } else {
                atom.name.clone()
            });
            elements.push(atom.element.to_ascii_uppercase());
        }
    }
    // Polymer residues are numbered along each chain for `label_seq_id`.
    let mut polymer_index = vec![None; work.residues.len()];
    let mut next_in_chain = HashMap::<&str, usize>::new();
    for (index, residue) in work.residues.iter().enumerate() {
        if residue.is_polymer() {
            let next = next_in_chain.entry(residue.chain.as_str()).or_default();
            polymer_index[index] = Some(*next);
            *next += 1;
        }
    }
    let mut atoms = Vec::with_capacity(atom_names.len());
    for (index, residue) in work.residues.iter().enumerate() {
        for (offset, atom) in residue.atoms.iter().enumerate() {
            let global = first_atom[index] + offset;
            atoms.push(CifAtom {
                hetero: !(residue.is_polymer() && !residue.is_cap()),
                name: &atom_names[global],
                altloc: None,
                residue_name: &names[index],
                chain: &residue.chain,
                number: residue.number,
                insertion_code: residue.icode,
                polymer_index: polymer_index[index],
                position: atom.position,
                occupancy: atom.occupancy,
                b_factor: atom.b_factor,
                element: &elements[global],
                charge: 0,
            });
        }
    }
    let atom_index = |(residue, atom): (usize, usize)| first_atom[residue] + atom;
    // Explicit inter-residue bonds, typed as their LINK/SSBOND records are.
    let mut connections = Vec::new();
    let mut declared = std::collections::HashSet::new();
    for ((uid_a, atom_a), (uid_b, atom_b)) in &work.bonds {
        let (Some(&a), Some(&b)) = (index_of.get(uid_a), index_of.get(uid_b)) else {
            continue;
        };
        let (ra, rb) = (&work.residues[a], &work.residues[b]);
        let find = |residue: usize, name: &str| {
            work.residues[residue]
                .atoms
                .iter()
                .position(|atom| atom.name == name)
                .map(|atom| (residue, atom))
        };
        let (Some(first), Some(second)) = (find(a, atom_a), find(b, atom_b)) else {
            continue;
        };
        let (first_atom, second_atom) = (&ra.atoms[first.1], &rb.atoms[second.1]);
        let kind = if atom_a == "SG" && atom_b == "SG" && ra.name == "CYS" && rb.name == "CYS" {
            "disulf"
        } else if is_metal(&first_atom.element) || is_metal(&second_atom.element) {
            "metalc"
        } else {
            "covale"
        };
        declared.insert((first.min(second), first.max(second)));
        connections.push(CifConnection {
            kind,
            first: atom_index(first),
            second: atom_index(second),
            distance: distance(first_atom.position, second_atom.position),
        });
    }
    let bonds = conect_pairs(work)
        .into_iter()
        .filter(|(first, second)| !declared.contains(&(*first.min(second), *first.max(second))))
        .map(|(first, second)| (atom_index(first), atom_index(second)))
        .collect::<Vec<_>>();
    let cell = cell.map(|cell| CifCell {
        lengths: cell.lengths,
        angles: cell.angles,
        space_group: cell.space_group.clone(),
        z: cell.z,
    });
    crate::writers::mmcif::write(
        "glysys_fixed",
        remarks,
        cell.as_ref(),
        &atoms,
        &connections,
        &bonds,
    )
}

/// Metal elements: a bond to one is coordination (`metalc`), not covalent.
fn is_metal(element: &str) -> bool {
    matches!(
        element.to_ascii_uppercase().as_str(),
        "LI" | "NA"
            | "K"
            | "RB"
            | "CS"
            | "BE"
            | "MG"
            | "CA"
            | "SR"
            | "BA"
            | "AL"
            | "GA"
            | "IN"
            | "TL"
            | "SN"
            | "PB"
            | "BI"
            | "SC"
            | "TI"
            | "V"
            | "CR"
            | "MN"
            | "FE"
            | "CO"
            | "NI"
            | "CU"
            | "ZN"
            | "Y"
            | "ZR"
            | "NB"
            | "MO"
            | "TC"
            | "RU"
            | "RH"
            | "PD"
            | "AG"
            | "CD"
            | "HF"
            | "TA"
            | "W"
            | "RE"
            | "OS"
            | "IR"
            | "PT"
            | "AU"
            | "HG"
            | "LA"
            | "CE"
            | "PR"
            | "ND"
            | "SM"
            | "EU"
            | "GD"
            | "TB"
            | "DY"
            | "HO"
            | "ER"
            | "TM"
            | "YB"
            | "LU"
            | "U"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atom_names_follow_pdb_column_alignment() {
        assert_eq!(format_atom_name("CA", "C"), " CA ");
        assert_eq!(format_atom_name("ZN", "ZN"), "ZN  ");
        assert_eq!(format_atom_name("HD21", "H"), "HD21");
    }
}
