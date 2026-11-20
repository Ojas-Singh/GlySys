//! PDBx/mmCIF input and output, gzip input, and structures beyond the PDB
//! format's columns (more than 99,999 atoms, long chain identifiers,
//! coordinates beyond the eight PDB columns).

use std::io::Write;

use glysys::{
    BuildOptions, FixOptions, MissingResidues, StructureFixer, StructureFormat, SystemBuilder,
    read_pdb_str,
};

/// 4QKG cut to chain A 72-100 (a disulfide, alternate locations), NAG A 302
/// on Asn 95 and five waters: the wwPDB PDB-format file and mmCIF file.
const PDB: &str = include_str!("fixtures/mmcif/4qkg_cut.pdb");
const CIF: &str = include_str!("fixtures/mmcif/4qkg_cut.cif");

fn fix_options() -> FixOptions {
    FixOptions {
        missing_residues: MissingResidues::Internal,
        ..FixOptions::default()
    }
}

fn dry() -> BuildOptions {
    BuildOptions {
        add_water: false,
        add_ions: false,
        repair: true,
        ..BuildOptions::default()
    }
}

fn without_input_digest(mut report: glysys::FixReport) -> glysys::FixReport {
    report.input_sha256.clear();
    report
}

#[test]
fn fix_and_prepare_agree_on_the_pdb_and_mmcif_files_of_an_entry() {
    let fixer = StructureFixer::new(fix_options()).unwrap();
    let from_pdb = fixer.fix_pdb_str(PDB).unwrap();
    let from_cif = fixer.fix_pdb_str(CIF).unwrap();
    assert_eq!(from_pdb.format, StructureFormat::Pdb);
    assert_eq!(from_cif.format, StructureFormat::Pdb);
    assert_eq!(from_pdb.pdb, from_cif.pdb);
    assert_eq!(
        without_input_digest(from_pdb.report),
        without_input_digest(from_cif.report)
    );
    // CRYST1 is kept.
    assert!(from_pdb.pdb.contains("CRYST1   47.298   47.298  106.137"));

    let builder = SystemBuilder::new(dry()).unwrap();
    let prepared_pdb = builder.prepare_pdb_str(PDB).unwrap();
    let prepared_cif = builder.prepare_pdb_str(CIF).unwrap();
    assert_eq!(
        glysys::io::amber::to_prmtop(&prepared_pdb).unwrap(),
        glysys::io::amber::to_prmtop(&prepared_cif).unwrap()
    );
    assert_eq!(
        glysys::io::amber::to_inpcrd(&prepared_pdb),
        glysys::io::amber::to_inpcrd(&prepared_cif)
    );
    assert_eq!(prepared_pdb.report().glycans, prepared_cif.report().glycans);
    assert_eq!(
        prepared_cif.report().glycans[0].attachment_site.as_deref(),
        Some("A/ASN/95")
    );
    assert!(prepared_cif.pdb_limits().is_empty());

    let inspected_pdb = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .inspect_pdb_str(PDB)
        .unwrap();
    let inspected_cif = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .inspect_pdb_str(CIF)
        .unwrap();
    assert_eq!(inspected_pdb.glycans, inspected_cif.glycans);
    assert_eq!(inspected_pdb.solute_atoms, inspected_cif.solute_atoms);
    assert_eq!(inspected_pdb.warnings, inspected_cif.warnings);
}

#[test]
fn gzipped_files_are_read() {
    let directory = tempfile::tempdir().unwrap();
    for (name, text) in [("entry.cif.gz", CIF), ("entry.pdb.gz", PDB)] {
        let path = directory.path().join(name);
        let mut encoder = flate2::write::GzEncoder::new(
            std::fs::File::create(&path).unwrap(),
            flate2::Compression::default(),
        );
        encoder.write_all(text.as_bytes()).unwrap();
        encoder.finish().unwrap();
        assert_eq!(glysys::io::read_structure_text(&path).unwrap(), text);
        let structure = glysys::read_pdb(&path, &BuildOptions::default()).unwrap();
        assert_eq!(structure.residues().len(), 35, "{name}");
    }
    assert_eq!(
        StructureFormat::from_path("x/4QKG.cif.gz"),
        Some(StructureFormat::Mmcif)
    );
    assert_eq!(
        StructureFormat::from_path("pdb4qkg.ent.gz"),
        Some(StructureFormat::Pdb)
    );
    assert_eq!(StructureFormat::of_text(CIF), StructureFormat::Mmcif);
    assert_eq!(StructureFormat::of_text(PDB), StructureFormat::Pdb);
}

/// The mmCIF fixture with the waters in a chain called `WAT1`.
fn long_chain_cif() -> String {
    CIF.replace(" HOH A O 1", " HOH WAT1 O 1")
}

#[test]
fn fix_writes_mmcif_when_pdb_cannot_hold_the_structure() {
    let fixer = StructureFixer::new(fix_options()).unwrap();
    let fixed = fixer.fix_pdb_str(&long_chain_cif()).unwrap();
    assert_eq!(fixed.format, StructureFormat::Mmcif);
    assert!(
        fixed
            .report
            .warnings
            .iter()
            .any(|warning| warning.contains("chain identifier WAT1"))
    );
    // The mmCIF reads back with every identifier, bond and the cell.
    let structure = read_pdb_str(&fixed.pdb, &BuildOptions::default()).unwrap();
    let waters = structure
        .residues()
        .into_iter()
        .filter(|residue| residue.name == "HOH")
        .collect::<Vec<_>>();
    assert_eq!(waters.len(), 5);
    assert!(waters.iter().all(|residue| residue.id.chain == "WAT1"));
    assert_eq!(structure.metadata().glycosylation_sites.len(), 1);
    assert!(fixed.pdb.contains("_struct_conn.conn_type_id"));
    assert!(fixed.pdb.contains("_cell.length_a 47.298"));

    // Asking for PDB fails instead of writing a broken file.
    let strict = StructureFixer::new(FixOptions {
        output_format: Some(StructureFormat::Pdb),
        ..fix_options()
    })
    .unwrap();
    let error = strict.fix_pdb_str(&long_chain_cif()).unwrap_err();
    assert!(error.to_string().contains("cannot be written as PDB"));

    // mmCIF can always be asked for, and is read back by prepare --fix.
    let mmcif = StructureFixer::new(FixOptions {
        output_format: Some(StructureFormat::Mmcif),
        ..fix_options()
    })
    .unwrap()
    .fix_pdb_str(PDB)
    .unwrap();
    assert_eq!(mmcif.format, StructureFormat::Mmcif);
    let pdb = StructureFixer::new(fix_options())
        .unwrap()
        .fix_pdb_str(PDB)
        .unwrap();
    let options = BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let builder = SystemBuilder::new(options).unwrap();
    assert_eq!(
        glysys::io::amber::to_prmtop(&builder.prepare_pdb_str(&mmcif.pdb).unwrap()).unwrap(),
        glysys::io::amber::to_prmtop(&builder.prepare_pdb_str(&pdb.pdb).unwrap()).unwrap()
    );
}

#[test]
fn coordinates_beyond_the_pdb_columns_switch_fix_output_to_mmcif() {
    // D28: an atom at x = -1500 A cannot be written in eight PDB columns.
    let far = CIF.replace(
        "HETATM 918 O O . HOH D 4 . ? -30.214 24.747",
        "HETATM 918 O O . HOH D 4 . ? -1500.214 24.747",
    );
    assert_ne!(far, CIF);
    let fixed = StructureFixer::new(fix_options())
        .unwrap()
        .fix_pdb_str(&far)
        .unwrap();
    assert_eq!(fixed.format, StructureFormat::Mmcif);
    assert!(fixed.pdb.contains("-1500.214"));
    assert!(
        fixed
            .report
            .warnings
            .iter()
            .any(|warning| warning.contains("outside the PDB coordinate columns"))
    );
}

#[test]
fn prepared_bundle_has_mmcif_when_pdb_cannot_hold_the_solute() {
    let options = BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    // The protein chain called `PROT` (auth_asym_id of every ATOM row).
    let long = CIF
        .lines()
        .map(|line| {
            if line.starts_with("ATOM ") {
                let mut fields = line.split_whitespace().collect::<Vec<_>>();
                let chain = fields.len() - 3;
                fields[chain] = "PROT";
                fields.join(" ")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let prepared = SystemBuilder::new(options.clone())
        .unwrap()
        .prepare_pdb_str(&long)
        .unwrap();
    let limits = prepared.pdb_limits();
    assert!(
        limits.iter().any(|limit| limit.contains("PROT")),
        "{limits:?}"
    );
    let bundle = prepared.bundle_strings().unwrap();
    let mmcif = &bundle["system.cif"];
    let structure = read_pdb_str(mmcif, &BuildOptions::default()).unwrap();
    assert!(
        structure
            .residues()
            .iter()
            .any(|residue| residue.id.chain == "PROT")
    );
    // system.pdb maps the chain onto one unused character, columns intact.
    let pdb = &bundle["system.pdb"];
    let first = pdb.lines().find(|line| line.starts_with("ATOM")).unwrap();
    assert_eq!(first.len(), 78);
    assert_ne!(&first[21..22], "P");
    // The same entry within the limits has no mmCIF in its bundle.
    let plain = SystemBuilder::new(options)
        .unwrap()
        .prepare_pdb_str(PDB)
        .unwrap();
    assert!(!plain.bundle_strings().unwrap().contains_key("system.cif"));
}

/// D6: the fixer writes hybrid-36 serials beyond 99,999 atoms; glycans are
/// still read (crabWURCS reads decimal serials only).
#[test]
fn glycans_are_read_beyond_99999_atoms() {
    let base = read_pdb_str(PDB, &BuildOptions::default()).unwrap();
    let mut text = PDB
        .lines()
        .filter(|line| !line.starts_with("END"))
        .collect::<Vec<_>>()
        .join("\n");
    text.push('\n');
    // 100,000 water oxygens far from the protein, serials in hybrid-36 past
    // 99,999 as the fixer writes them, residue numbers within one chain each.
    for index in 0..100_000u32 {
        let serial = 1_000 + index;
        let serial = if serial < 100_000 {
            format!("{serial:>5}")
        } else {
            hybrid36(serial)
        };
        let chain = (b'a' + (index / 9_999) as u8) as char;
        let number = index % 9_999 + 1;
        let (x, y, z) = (
            200.0 + (index % 100) as f64 * 3.1,
            200.0 + (index / 100 % 100) as f64 * 3.1,
            200.0 + (index / 10_000) as f64 * 3.1,
        );
        text.push_str(&format!(
            "HETATM{serial} O    HOH {chain}{number:>4}    {x:>8.3}{y:>8.3}{z:>8.3}  1.00  0.00           O\n"
        ));
    }
    text.push_str("END\n");
    let large = read_pdb_str(&text, &BuildOptions::default()).unwrap();
    assert_eq!(large.atoms().len(), base.atoms().len() + 100_000);
    assert_eq!(large.metadata().glycosylation_sites.len(), 1);
    let builder = SystemBuilder::new(BuildOptions::default()).unwrap();
    let report = builder.inspect_pdb_str(&text);
    let glycans = report.map(|report| report.glycans).unwrap_or_default();
    let expected = builder.inspect_pdb_str(PDB).unwrap().glycans;
    assert_eq!(glycans, expected);
}

/// Hybrid-36 for five columns (values from 100,000).
fn hybrid36(value: u32) -> String {
    let alphabet = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut offset = value - 100_000 + 10 * 36u32.pow(4);
    let mut digits = [b'0'; 5];
    for slot in digits.iter_mut().rev() {
        *slot = alphabet[(offset % 36) as usize];
        offset /= 36;
    }
    String::from_utf8(digits.to_vec()).unwrap()
}
