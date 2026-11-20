//! PDBx/mmCIF output: `_atom_site`, `_struct_conn`, `_cell` and `_symmetry`.
//!
//! Written for structures the PDB format cannot hold (more than 99,999
//! atoms, chain identifiers longer than one character, residue numbers
//! beyond 9999, residue names longer than three characters, coordinates
//! beyond the eight PDB columns) and whenever mmCIF is asked for. Author
//! and label identifiers are both written; the label chain is the author
//! chain and polymer residues are numbered 1, 2, ... in each chain.

use std::fmt::Write;

use crate::cif::quote;

/// One atom record.
#[derive(Debug, Clone)]
pub(crate) struct CifAtom<'a> {
    pub hetero: bool,
    pub name: &'a str,
    pub altloc: Option<char>,
    pub residue_name: &'a str,
    pub chain: &'a str,
    pub number: i32,
    pub insertion_code: Option<char>,
    /// Position in its chain's polymer, for `label_seq_id` (`.` otherwise).
    pub polymer_index: Option<usize>,
    pub position: [f64; 3],
    pub occupancy: f64,
    pub b_factor: f64,
    pub element: &'a str,
    pub charge: i32,
}

/// One `_struct_conn` row; the partners are indices into the atom list.
#[derive(Debug, Clone)]
pub(crate) struct CifConnection {
    /// `covale`, `disulf` or `metalc`.
    pub kind: &'static str,
    pub first: usize,
    pub second: usize,
    pub distance: f64,
}

/// Unit cell for `_cell`/`_symmetry`.
#[derive(Debug, Clone)]
pub(crate) struct CifCell {
    pub lengths: [f64; 3],
    pub angles: [f64; 3],
    pub space_group: String,
    pub z: Option<u32>,
}

/// Write one data block. `bonds` are further atom pairs (indices) GlySys
/// reads back as it reads PDB CONECT records (`_glysys_conect`); other
/// programs ignore that category.
pub(crate) fn write(
    name: &str,
    remarks: &[String],
    cell: Option<&CifCell>,
    atoms: &[CifAtom],
    connections: &[CifConnection],
    bonds: &[(usize, usize)],
) -> String {
    let mut out = String::with_capacity(atoms.len() * 120 + 1024);
    let block = name
        .chars()
        .map(|c| if c.is_ascii_graphic() { c } else { '_' })
        .collect::<String>();
    writeln!(
        out,
        "data_{}",
        if block.is_empty() { "glysys" } else { &block }
    )
    .unwrap();
    out.push_str("#\n");
    writeln!(
        out,
        "_entry.id {}",
        quote(if block.is_empty() { "glysys" } else { &block })
    )
    .unwrap();
    if !remarks.is_empty() {
        out.push_str("#\n_struct.title\n;");
        out.push_str(&remarks.join("\n"));
        out.push_str("\n;\n");
    }
    if let Some(cell) = cell {
        out.push_str("#\n");
        let labels = ["length_a", "length_b", "length_c"];
        for (label, value) in labels.iter().zip(cell.lengths) {
            writeln!(out, "_cell.{label} {value:.3}").unwrap();
        }
        let labels = ["angle_alpha", "angle_beta", "angle_gamma"];
        for (label, value) in labels.iter().zip(cell.angles) {
            writeln!(out, "_cell.{label} {value:.2}").unwrap();
        }
        if let Some(z) = cell.z {
            writeln!(out, "_cell.Z_PDB {z}").unwrap();
        }
        writeln!(
            out,
            "#\n_symmetry.space_group_name_H-M {}",
            quote(if cell.space_group.is_empty() {
                "P 1"
            } else {
                &cell.space_group
            })
        )
        .unwrap();
    }
    out.push_str("#\nloop_\n");
    for item in [
        "group_PDB",
        "id",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "pdbx_formal_charge",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "pdbx_PDB_model_num",
    ] {
        writeln!(out, "_atom_site.{item}").unwrap();
    }
    for (index, atom) in atoms.iter().enumerate() {
        let name = quote(atom.name);
        let residue = quote(atom.residue_name);
        let chain = quote(atom.chain);
        let element = if atom.element.is_empty() {
            "X".to_string()
        } else {
            capitalize(atom.element)
        };
        writeln!(
            out,
            "{} {} {} {name} {} {residue} {chain} {} {} {:.3} {:.3} {:.3} {:.2} {:.2} {} {} {residue} {chain} {name} 1",
            if atom.hetero { "HETATM" } else { "ATOM" },
            index + 1,
            element,
            atom.altloc.map_or_else(|| ".".to_string(), |c| quote(&c.to_string())),
            atom.polymer_index
                .map_or_else(|| ".".to_string(), |index| (index + 1).to_string()),
            atom.insertion_code
                .map_or_else(|| "?".to_string(), |c| quote(&c.to_string())),
            atom.position[0],
            atom.position[1],
            atom.position[2],
            atom.occupancy,
            atom.b_factor,
            if atom.charge == 0 { "?".to_string() } else { atom.charge.to_string() },
            atom.number,
        )
        .unwrap();
    }
    if !connections.is_empty() {
        out.push_str("#\nloop_\n");
        for item in [
            "id",
            "conn_type_id",
            "ptnr1_label_asym_id",
            "ptnr1_label_comp_id",
            "ptnr1_label_seq_id",
            "ptnr1_label_atom_id",
            "pdbx_ptnr1_label_alt_id",
            "pdbx_ptnr1_PDB_ins_code",
            "ptnr1_auth_asym_id",
            "ptnr1_auth_seq_id",
            "ptnr1_symmetry",
            "ptnr2_label_asym_id",
            "ptnr2_label_comp_id",
            "ptnr2_label_seq_id",
            "ptnr2_label_atom_id",
            "pdbx_ptnr2_label_alt_id",
            "pdbx_ptnr2_PDB_ins_code",
            "ptnr2_auth_asym_id",
            "ptnr2_auth_seq_id",
            "ptnr2_symmetry",
            "pdbx_dist_value",
        ] {
            writeln!(out, "_struct_conn.{item}").unwrap();
        }
        let mut counts = std::collections::HashMap::<&str, usize>::new();
        for connection in connections {
            let count = counts.entry(connection.kind).or_default();
            *count += 1;
            let partner = |atom: &CifAtom| {
                format!(
                    "{chain} {residue} {seq} {name} {alt} {icode} {chain} {number} 1_555",
                    chain = quote(atom.chain),
                    residue = quote(atom.residue_name),
                    seq = atom
                        .polymer_index
                        .map_or_else(|| ".".to_string(), |index| (index + 1).to_string()),
                    name = quote(atom.name),
                    alt = atom
                        .altloc
                        .map_or_else(|| "?".to_string(), |c| quote(&c.to_string())),
                    icode = atom
                        .insertion_code
                        .map_or_else(|| "?".to_string(), |c| quote(&c.to_string())),
                    number = atom.number,
                )
            };
            writeln!(
                out,
                "{}{} {} {} {} {:.3}",
                connection.kind,
                count,
                connection.kind,
                partner(&atoms[connection.first]),
                partner(&atoms[connection.second]),
                connection.distance
            )
            .unwrap();
        }
    }
    if !bonds.is_empty() {
        out.push_str("#\nloop_\n_glysys_conect.atom_site_id_1\n_glysys_conect.atom_site_id_2\n");
        for (first, second) in bonds {
            writeln!(out, "{} {}", first + 1, second + 1).unwrap();
        }
    }
    out.push_str("#\n");
    out
}

/// `CL` -> `Cl`, as mmCIF writes element symbols.
fn capitalize(element: &str) -> String {
    let mut characters = element.chars();
    match characters.next() {
        Some(first) => {
            first.to_ascii_uppercase().to_string() + &characters.as_str().to_ascii_lowercase()
        }
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_mmcif_reads_back() {
        let atoms = [
            CifAtom {
                hetero: false,
                name: "SG",
                altloc: None,
                residue_name: "CYS",
                chain: "AAA",
                number: 10_001,
                insertion_code: Some('B'),
                polymer_index: Some(0),
                position: [1.0, 2.0, 3.0],
                occupancy: 1.0,
                b_factor: 12.5,
                element: "S",
                charge: 0,
            },
            CifAtom {
                hetero: true,
                name: "O5'",
                altloc: Some('A'),
                residue_name: "LONGNM",
                chain: "B",
                number: -5,
                insertion_code: None,
                polymer_index: None,
                position: [-12345.678, 0.0, 99999.5],
                occupancy: 0.5,
                b_factor: 1234.56,
                element: "CL",
                charge: -1,
            },
        ];
        let text = write(
            "test",
            &["line one".into()],
            Some(&CifCell {
                lengths: [10.0, 20.0, 30.0],
                angles: [90.0, 90.0, 120.0],
                space_group: "P 61 2 2".into(),
                z: Some(12),
            }),
            &atoms,
            &[CifConnection {
                kind: "covale",
                first: 0,
                second: 1,
                distance: 1.5,
            }],
            &[(0, 1)],
        );
        let blocks = crate::cif::parse(&text).unwrap();
        let sites = blocks[0].category("_atom_site").unwrap();
        assert_eq!(sites.rows(), 2);
        assert_eq!(
            sites.get(1, sites.column("auth_atom_id")).as_str(),
            Some("O5'")
        );
        assert_eq!(
            sites.get(1, sites.column("Cartn_x")).as_f64(),
            Some(-12345.678)
        );
        assert_eq!(
            sites.get(1, sites.column("type_symbol")).as_str(),
            Some("Cl")
        );
        assert_eq!(
            sites.get(0, sites.column("auth_asym_id")).as_str(),
            Some("AAA")
        );
        assert_eq!(
            sites.get(0, sites.column("pdbx_PDB_ins_code")).as_str(),
            Some("B")
        );
        let symmetry = blocks[0].category("_symmetry").unwrap();
        assert_eq!(
            symmetry
                .get(0, symmetry.column("space_group_name_H-M"))
                .as_str(),
            Some("P 61 2 2")
        );
        let connections = blocks[0].category("_struct_conn").unwrap();
        assert_eq!(connections.rows(), 1);
        assert_eq!(
            connections
                .get(0, connections.column("ptnr2_auth_seq_id"))
                .as_i64(),
            Some(-5)
        );
    }
}
