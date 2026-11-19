//! The coordinate view crabWURCS reads glycans from, for inputs that are not
//! a PDB file within the PDB format's limits.
//!
//! crabWURCS (through pdbtbx) reads PDB text: decimal atom serials in five
//! columns, decimal residue numbers in four, one-character chains and
//! three-character residue names, and it resolves CONECT records by serial.
//! Structures beyond those limits (mmCIF input with long chain IDs or large
//! residue numbers, more than 99,999 atoms) are written for it here:
//!
//! - Residues keep their identifiers when every residue fits; otherwise every
//!   residue gets a private one (chains `A`..`9`, numbers 1-9999 in order of
//!   appearance, residue names longer than three characters as `UNL`), and the
//!   attachment sites crabWURCS reports are translated back.
//! - Atoms are numbered 1, 2, ... up to 99,999. Beyond that, the atoms named
//!   by CONECT records get unique serials and every other atom shares one
//!   serial no CONECT record uses: crabWURCS looks serials up only to resolve
//!   CONECT, and pdbtbx accepts repeated serials.
//!
//! Glycan readings depend only on coordinates, names, elements and the
//! declared bonds, which the view keeps exactly.

use std::collections::{HashMap, HashSet};

use crate::model::Vec3;
use crate::pdb::{PROTEIN_RESIDUES, ResidueKey, guess_element};
use crate::report::GlycanReport;
use crate::{BuildError, Result};

/// One atom record of the view.
#[derive(Debug, Clone)]
pub(crate) struct ViewAtom {
    pub hetero: bool,
    /// Unique identifier the CONECT pairs refer to.
    pub id: u64,
    pub name: String,
    pub altloc: Option<char>,
    pub residue_name: String,
    pub chain: String,
    pub number: i32,
    pub insertion_code: Option<char>,
    pub position: Vec3,
    pub occupancy: f64,
    pub b_factor: f64,
    /// Element symbol; guessed from the name when empty.
    pub element: String,
    pub charge: i32,
}

/// PDB text for crabWURCS and how to name its residues in the input's terms.
#[derive(Debug, Clone)]
pub(crate) struct CrabView {
    pub text: String,
    /// View residue (chain, number) -> input (chain, name, number), when the
    /// view renames residues.
    renamed: Option<HashMap<(String, i32), (String, String, i32)>>,
}

impl CrabView {
    /// A view whose residues are named as in the input.
    pub fn verbatim(text: String) -> Self {
        Self {
            text,
            renamed: None,
        }
    }

    /// Glycan reports with attachment sites named as in the input.
    pub fn glycan_reports(&self) -> Result<Vec<GlycanReport>> {
        let mut reports = crate::pdb::glycan_reports(&self.text)?;
        if let Some(renamed) = &self.renamed {
            for report in &mut reports {
                if let Some(site) = &report.attachment_site {
                    report.attachment_site = Some(translate_site(site, renamed));
                }
            }
        }
        Ok(reports)
    }
}

/// `chain/name/number` of the view -> the input's.
fn translate_site(site: &str, renamed: &HashMap<(String, i32), (String, String, i32)>) -> String {
    let mut fields = site.split('/');
    let (Some(chain), Some(_), Some(number)) = (fields.next(), fields.next(), fields.next()) else {
        return site.to_string();
    };
    let Ok(number) = number.trim().parse::<i32>() else {
        return site.to_string();
    };
    match renamed.get(&(chain.to_string(), number)) {
        Some((chain, name, number)) => format!("{chain}/{name}/{number}"),
        None => site.to_string(),
    }
}

/// Chain identifiers of a renamed view, in order.
const VIEW_CHAINS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const RESIDUES_PER_CHAIN: usize = 9_999;
const MAX_SERIAL: usize = 99_999;

/// Whether the residue identifiers fit PDB columns as they are.
fn identifiers_fit(atom: &ViewAtom) -> bool {
    atom.chain.chars().count() <= 1
        && (-999..=9999).contains(&atom.number)
        && atom.residue_name.len() <= 3
        && atom.residue_name.is_ascii()
        && atom.chain.is_ascii()
}

/// Write the view of `atoms` with the bonds `conect` (pairs of atom ids) and
/// the disulfides `ssbonds`.
pub(crate) fn build(
    atoms: &[ViewAtom],
    conect: &[(u64, u64)],
    ssbonds: &[(ResidueKey, ResidueKey)],
) -> Result<CrabView> {
    // Residues in order of appearance.
    type Key = (String, i32, Option<char>);
    let mut order: Vec<(Key, String)> = Vec::new();
    let mut index_of: HashMap<Key, usize> = HashMap::new();
    for atom in atoms {
        let key = (atom.chain.clone(), atom.number, atom.insertion_code);
        if !index_of.contains_key(&key) {
            index_of.insert(key.clone(), order.len());
            order.push((key, atom.residue_name.clone()));
        }
    }
    let rename = !atoms.iter().all(identifiers_fit);
    if rename && order.len() > VIEW_CHAINS.len() * RESIDUES_PER_CHAIN {
        return Err(BuildError::Glycan(format!(
            "{} residues exceed what the glycan reader can address ({})",
            order.len(),
            VIEW_CHAINS.len() * RESIDUES_PER_CHAIN
        )));
    }
    // The view address (chain, number, insertion code, name) of each residue.
    let address = |index: usize, key: &Key, name: &str| -> (String, i32, Option<char>, String) {
        if rename {
            (
                (VIEW_CHAINS[index / RESIDUES_PER_CHAIN] as char).to_string(),
                (index % RESIDUES_PER_CHAIN + 1) as i32,
                None,
                if name.len() <= 3 && name.is_ascii() {
                    name.to_string()
                } else {
                    "UNL".to_string()
                },
            )
        } else {
            (key.0.clone(), key.1, key.2, name.to_string())
        }
    };
    let addresses = order
        .iter()
        .enumerate()
        .map(|(index, (key, name))| address(index, key, name))
        .collect::<Vec<_>>();
    let renamed = rename.then(|| {
        order
            .iter()
            .zip(&addresses)
            .map(|((key, name), view)| {
                (
                    (view.0.clone(), view.1),
                    (key.0.clone(), name.clone(), key.1),
                )
            })
            .collect::<HashMap<_, _>>()
    });

    // Serials.
    let ids = atoms.iter().map(|atom| atom.id).collect::<HashSet<_>>();
    let mut conect = conect
        .iter()
        .filter(|(first, second)| first != second && ids.contains(first) && ids.contains(second))
        .copied()
        .collect::<Vec<_>>();
    let bonded_atoms = |conect: &[(u64, u64)]| {
        conect
            .iter()
            .flat_map(|(first, second)| [*first, *second])
            .collect::<HashSet<_>>()
    };
    if atoms.len() > MAX_SERIAL && bonded_atoms(&conect).len() >= MAX_SERIAL {
        // Too many atoms named by CONECT records to number them all: keep
        // the bonds between residues (they name attachment sites); the
        // reader perceives bonds inside residues from distances.
        let residue_of = atoms
            .iter()
            .map(|atom| (atom.id, (&atom.chain, atom.number, atom.insertion_code)))
            .collect::<HashMap<_, _>>();
        conect.retain(|(first, second)| residue_of[first] != residue_of[second]);
    }
    let mut serial_of: HashMap<u64, usize> = HashMap::new();
    let spare = if atoms.len() <= MAX_SERIAL {
        for (index, atom) in atoms.iter().enumerate() {
            serial_of.insert(atom.id, index + 1);
        }
        0
    } else {
        let mut bonded = bonded_atoms(&conect);
        for atom in atoms {
            if bonded.remove(&atom.id) {
                serial_of.insert(atom.id, serial_of.len() + 1);
            }
        }
        if serial_of.len() >= MAX_SERIAL {
            return Err(BuildError::Glycan(format!(
                "{} atoms in CONECT records exceed what the glycan reader can address",
                serial_of.len()
            )));
        }
        serial_of.len() + 1
    };

    let branch_residues = glycam_branch_residues(atoms);
    let mut text = String::with_capacity(atoms.len() * 81 + conect.len() * 81);
    for atom in atoms {
        let key = (atom.chain.clone(), atom.number, atom.insertion_code);
        let residue = index_of[&key];
        let (chain, number, insertion, residue_name) = &addresses[residue];
        let serial = serial_of.get(&atom.id).copied().unwrap_or(spare);
        let name = pdb_atom_name(&atom.name, &atom.element);
        let element = if atom.element.is_empty() {
            guess_element(&name, &atom.residue_name)
        } else {
            atom.element.clone()
        };
        // The record-name rules of `pdb::crab_pdb_view`: GLYCAM codes that
        // cannot be amino acids are read as HETATM.
        let bytes = atom.residue_name.as_bytes();
        let numeric_glycam = bytes.first().is_some_and(u8::is_ascii_digit);
        let sulfated_glucosamine = bytes.len() == 3
            && matches!(bytes[1], b'Y' | b'y')
            && matches!(bytes[2], b'N' | b'n' | b'S' | b's');
        let hetero = atom.hetero
            || numeric_glycam
            || sulfated_glucosamine
            || branch_residues.contains(&residue);
        let charge = match atom.charge {
            0 => "  ".to_string(),
            charge if charge.abs() <= 9 => {
                format!("{}{}", charge.abs(), if charge > 0 { '+' } else { '-' })
            }
            _ => "  ".to_string(),
        };
        text.push_str(&format!(
            "{}{serial:>5} {name:<4}{}{residue_name:>3} {chain:1}{number:>4}{}   {}{}{}{}{}          {element:>2}{charge}\n",
            if hetero { "HETATM" } else { "ATOM  " },
            atom.altloc.unwrap_or(' '),
            insertion.unwrap_or(' '),
            fixed(atom.position.x, 8, 3),
            fixed(atom.position.y, 8, 3),
            fixed(atom.position.z, 8, 3),
            fixed(atom.occupancy, 6, 2),
            fixed(atom.b_factor, 6, 2),
        ));
    }
    for (first, second) in &conect {
        let line = format!("CONECT{:>5}{:>5}", serial_of[first], serial_of[second]);
        text.push_str(&format!("{line:<80}\n"));
    }
    for (number, (first, second)) in ssbonds.iter().enumerate() {
        let view = |key: &ResidueKey| {
            index_of
                .get(&(key.chain.clone(), key.number, key.insertion_code))
                .map(|&index| &addresses[index])
        };
        let (Some(first), Some(second)) = (view(first), view(second)) else {
            continue;
        };
        let line = format!(
            "SSBOND {:>3} CYS {:1} {:>4}{:1}   CYS {:1} {:>4}{:1}{:23}{:>6} {:>6}",
            (number + 1) % 1000,
            first.0,
            first.1,
            first.2.unwrap_or(' '),
            second.0,
            second.1,
            second.2.unwrap_or(' '),
            "",
            "1555",
            "1555",
        );
        text.push_str(&format!("{line:<80}\n"));
    }
    text.push_str(&format!("{:<80}\n", "END"));
    Ok(CrabView { text, renamed })
}

/// Residues (by index of appearance) with a GLYCAM code for a sugar linked
/// at several positions (see `pdb::glycam_branch_residues`).
fn glycam_branch_residues(atoms: &[ViewAtom]) -> HashSet<usize> {
    let mut names: HashMap<(String, i32, Option<char>, String), HashSet<&str>> = HashMap::new();
    for atom in atoms.iter().filter(|atom| !atom.hetero) {
        let bytes = atom.residue_name.as_bytes();
        if bytes.len() == 3
            && b"ZYXWVUTSRQP".contains(&bytes[0])
            && !PROTEIN_RESIDUES.contains(&atom.residue_name.as_str())
        {
            names
                .entry((
                    atom.chain.clone(),
                    atom.number,
                    atom.insertion_code,
                    atom.residue_name.clone(),
                ))
                .or_default()
                .insert(atom.name.as_str());
        }
    }
    let ring = names
        .into_iter()
        .filter(|(_, names)| {
            ["C1", "C2", "C3", "C4"]
                .iter()
                .all(|atom| names.contains(atom))
                && (names.contains("O5") || names.contains("O4"))
        })
        .map(|(key, _)| (key.0, key.1, key.2))
        .collect::<HashSet<_>>();
    let mut order = HashMap::new();
    for atom in atoms {
        let key = (atom.chain.clone(), atom.number, atom.insertion_code);
        let next = order.len();
        order.entry(key).or_insert(next);
    }
    order
        .into_iter()
        .filter(|(key, _)| ring.contains(key))
        .map(|(_, index)| index)
        .collect()
}

/// An atom name in the four PDB columns: one-letter elements start in the
/// second column unless the name has four characters.
pub(crate) fn pdb_atom_name(name: &str, element: &str) -> String {
    let name = name.get(..4).unwrap_or(name);
    if name.len() >= 4 || element.len() == 2 {
        format!("{name:<4}")
    } else {
        format!(" {name:<3}")
    }
}

/// `value` right-aligned in `width` columns with `decimals` decimals, or with
/// as many fewer decimals as it takes to fit (0 at least). Values that do not
/// fit even then are clamped to the widest representable number, which only
/// a broken structure reaches.
pub(crate) fn fixed(value: f64, width: usize, decimals: usize) -> String {
    for places in (0..=decimals).rev() {
        let text = format!("{value:>width$.places$}");
        if text.len() <= width {
            return text;
        }
    }
    let limit = 10f64.powi(width as i32 - 1) - 1.0;
    let clamped = value.clamp(-limit / 10.0, limit);
    format!("{clamped:>width$.0}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(
        id: u64,
        chain: &str,
        number: i32,
        residue: &str,
        name: &str,
        element: &str,
    ) -> ViewAtom {
        ViewAtom {
            hetero: true,
            id,
            name: name.into(),
            altloc: None,
            residue_name: residue.into(),
            chain: chain.into(),
            number,
            insertion_code: None,
            position: Vec3 {
                x: id as f64,
                y: 0.0,
                z: 0.0,
            },
            occupancy: 1.0,
            b_factor: 10.0,
            element: element.into(),
            charge: 0,
        }
    }

    #[test]
    fn fixed_width_numbers_keep_their_columns() {
        assert_eq!(fixed(12.3456, 8, 3), "  12.346");
        assert_eq!(fixed(-1234.5678, 8, 3), "-1234.57");
        assert_eq!(fixed(123456.0, 8, 3), "123456.0");
        assert_eq!(fixed(1234.5, 6, 2), "1234.5");
        assert_eq!(fixed(-1.0e12, 8, 3).len(), 8);
    }

    #[test]
    fn residues_beyond_pdb_columns_are_renamed_and_translated_back() {
        let atoms = vec![
            atom(10, "AAA", 12345, "NAG", "C1", "C"),
            atom(11, "B", 1, "LONGNAME", "C1", "C"),
        ];
        let view = build(&atoms, &[(10, 11)], &[]).unwrap();
        let lines = view.text.lines().collect::<Vec<_>>();
        assert_eq!(&lines[0][17..26], "NAG A   1");
        assert_eq!(&lines[1][17..26], "UNL A   2");
        assert!(lines[2].starts_with("CONECT    1    2"));
        let renamed = view.renamed.as_ref().unwrap();
        assert_eq!(translate_site("A/UNL/2", renamed), "B/LONGNAME/1");
        assert_eq!(translate_site("A/NAG/1", renamed), "AAA/NAG/12345");
    }

    #[test]
    fn more_than_99999_atoms_keep_conect_serials_unique() {
        let mut atoms = (0..100_050u64)
            .map(|id| atom(id, "A", (id / 10) as i32 % 9000 + 1, "HOH", "O", "O"))
            .collect::<Vec<_>>();
        atoms[100_040].residue_name = "NAG".into();
        let view = build(&atoms, &[(100_040, 100_041)], &[]).unwrap();
        let serials = view
            .text
            .lines()
            .filter(|line| line.starts_with("HETATM"))
            .map(|line| line[6..11].trim().parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(serials.len(), 100_050);
        assert_eq!(serials[100_040], 1);
        assert_eq!(serials[100_041], 2);
        assert!(serials.iter().all(|&serial| (1..=3).contains(&serial)));
        assert!(view.text.contains("CONECT    1    2"));

        // More bonded atoms than serials: the bonds inside residues go,
        // the bond between residues stays.
        let mut atoms = (0..100_050u64)
            .map(|id| atom(id, "A", (id / 2) as i32 % 9000 + 1, "LIG", "C", "C"))
            .collect::<Vec<_>>();
        atoms[100_049].number = 9999;
        let mut conect = (0..50_020u64)
            .map(|pair| (2 * pair, 2 * pair + 1))
            .collect::<Vec<_>>();
        conect.push((100_048, 100_049));
        let view = build(&atoms, &conect, &[]).unwrap();
        let records = view
            .text
            .lines()
            .filter(|line| line.starts_with("CONECT"))
            .collect::<Vec<_>>();
        assert_eq!(records, ["CONECT    1    2".to_string() + &" ".repeat(64)]);
    }
}
