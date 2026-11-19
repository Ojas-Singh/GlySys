//! Defects found by preparing raw PDB entries (`prepare --fix` on a random
//! sample of carbohydrate-containing entries).  Each test uses a fragment cut
//! from the entry that showed the defect; the fixture's REMARK says what was
//! kept.

use std::collections::BTreeMap;

use glysys::{BuildOptions, BuildWarning, ComponentLibrary, ParameterizedSystem, SystemBuilder};

const ACETATE_CIF: &str = "data_ACT
_chem_comp.id ACT
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C C 0 -0.042 0.000 0.001
O O 0 -1.279 0.000 -0.001
OXT O -1 0.656 1.198 0.001
CH3 C 0 0.705 -1.296 0.000
H1 H 0 1.781 -1.113 0.000
H2 H 0 0.425 -1.866 0.887
H3 H 0 0.425 -1.865 -0.887
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C O DOUB
C OXT SING
C CH3 SING
CH3 H1 SING
CH3 H2 SING
CH3 H3 SING
";

fn builder(components: ComponentLibrary, repair: bool) -> SystemBuilder {
    SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        repair,
        ..BuildOptions::default()
    })
    .unwrap()
    .with_components(components)
}

fn acetate() -> ComponentLibrary {
    let mut library = ComponentLibrary::new();
    library.add_cif(ACETATE_CIF).unwrap();
    library
}

/// wwPDB chemical component definitions kept with the fixtures.
fn ccd(names: &[&str]) -> ComponentLibrary {
    let mut library = ComponentLibrary::new();
    for name in names {
        let path = format!(
            "{}/tests/fixtures/prepare/ccd/{name}.cif",
            env!("CARGO_MANIFEST_DIR")
        );
        library
            .add_cif(&std::fs::read_to_string(&path).unwrap())
            .unwrap();
    }
    library
}

fn label(system: &ParameterizedSystem, atom: usize) -> String {
    let atom = &system.atoms()[atom];
    let residue = &system.residues()[atom.residue_index()];
    format!(
        "{}/{}{}/{}",
        residue.chain(),
        residue.name(),
        residue.number(),
        atom.name()
    )
}

/// Every bonded term by atom labels and parameters, independent of the
/// order of the atoms in the system.
fn term_signatures(system: &ParameterizedSystem) -> BTreeMap<String, usize> {
    let mut terms = BTreeMap::new();
    let mut add = |labels: Vec<String>, values: String| {
        let forward = labels.join(" ");
        let reverse = labels.iter().rev().cloned().collect::<Vec<_>>().join(" ");
        *terms
            .entry(format!("{} {values}", forward.min(reverse)))
            .or_insert(0) += 1;
    };
    for bond in system.bonds() {
        let labels = bond.atoms().iter().map(|&a| label(system, a)).collect();
        add(labels, format!("{:.6} {:.6}", bond.force(), bond.length()));
    }
    for angle in system.angles() {
        let labels = angle.atoms().iter().map(|&a| label(system, a)).collect();
        add(
            labels,
            format!("{:.6} {:.6}", angle.force(), angle.radians()),
        );
    }
    for dihedral in system.dihedrals() {
        let labels = dihedral.atoms().iter().map(|&a| label(system, a)).collect();
        add(
            labels,
            format!(
                "{:.6} {} {:.6}",
                dihedral.force(),
                dihedral.periodicity(),
                dihedral.phase()
            ),
        );
    }
    terms
}

/// D16: a ligand listed before a glycan that belongs to an earlier chain.
/// Grouping the covalent molecules moves the glycan in front of the ligand;
/// the ligand's OpenFF terms must follow its atoms (they used to keep the old
/// indices: "atoms ND2-C1: covalently bound small molecules are not
/// supported").
#[test]
fn ligand_terms_follow_their_atoms_when_molecules_are_regrouped() {
    let pdb = include_str!("fixtures/prepare/1ax0_glycosite_then_ligand.pdb");
    let regrouped = builder(acetate(), true).prepare_pdb_str(pdb).unwrap();
    // The same entry with the acetate last needs no regrouping.
    let (ligand, rest): (Vec<&str>, Vec<&str>) =
        pdb.lines().partition(|line| line.contains(" ACT "));
    let mut last = rest
        .into_iter()
        .filter(|line| *line != "END")
        .collect::<Vec<_>>();
    last.extend(ligand);
    last.push("END");
    let in_order = builder(acetate(), true)
        .prepare_pdb_str(&(last.join("\n") + "\n"))
        .unwrap();
    assert_eq!(regrouped.atom_count(), in_order.atom_count());
    // ASP16 (N-terminal) - LEU18 (C-terminal): -1; acetate: -1.
    assert!((regrouped.report().solute_charge + 2.0).abs() < 1.0e-6);
    let ligand_terms = |system: &ParameterizedSystem| {
        term_signatures(system)
            .into_iter()
            .filter(|(key, _)| key.contains("ACT"))
            .collect::<BTreeMap<_, _>>()
    };
    let expected = ligand_terms(&in_order);
    // 3 C-H, C-C, 2 C-O bonds; 3 H-C-H, 3 H-C-C, C-C-O x2, O-C-O angles ...
    assert!(expected.len() >= 6 + 9, "{expected:?}");
    assert_eq!(ligand_terms(&regrouped), expected);
    assert_eq!(term_signatures(&regrouped), term_signatures(&in_order));
    // The ligand is one contiguous residue after the glycan.
    let residues = regrouped.residues();
    assert_eq!(residues.last().unwrap().name(), "ACT");
    assert!(regrouped.report().warnings.iter().any(
        |w| matches!(w, BuildWarning::SmallMoleculeParameterized(m) if m.contains("A/ACT/901"))
    ));
}

fn glycam_readings(system: &ParameterizedSystem) -> Vec<String> {
    system
        .report()
        .warnings
        .iter()
        .filter_map(|warning| match warning {
            BuildWarning::GlycanNameNormalized(message) => message
                .split(" as GLYCAM ")
                .nth(1)
                .map(|tail| tail.split(';').next().unwrap().to_string()),
            _ => None,
        })
        .collect()
}

fn residue_names(system: &ParameterizedSystem) -> Vec<String> {
    system
        .residues()
        .iter()
        .map(|residue| residue.name().to_string())
        .collect()
}

/// D1: deposited LINK records for metal coordination are not covalent
/// bonds.  A C-type lectin's GalNAc whose O3 and O4 coordinate Ca2+ (1BCJ)
/// used to get the 3,4-linked form (WVB, charge -0.194).
#[test]
fn a_sugar_coordinating_calcium_keeps_its_hydroxyls() {
    let pdb = include_str!("fixtures/prepare/1bcj_galnac_calcium.pdb");
    for repair in [false, true] {
        let prepared = builder(ComponentLibrary::new(), repair)
            .prepare_pdb_str(pdb)
            .unwrap();
        assert_eq!(glycam_readings(&prepared), ["0VB + ROH"], "repair {repair}");
        assert!((prepared.report().solute_charge - 2.0).abs() < 1.0e-6);
        // The calcium stays, with no bond to the sugar.
        let calcium = prepared
            .atoms()
            .iter()
            .position(|atom| atom.element() == 20)
            .unwrap();
        assert!(
            prepared
                .bonds()
                .iter()
                .all(|bond| !bond.atoms().contains(&calcium))
        );
    }
}

/// D1: a Thr whose OG1 coordinates Na+ (2I2S) is not an O-glycosylated
/// threonine (OLT).
#[test]
fn a_threonine_coordinating_sodium_is_not_glycosylated() {
    let pdb = include_str!("fixtures/prepare/2i2s_thr_sodium.pdb");
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(pdb)
        .unwrap();
    assert_eq!(residue_names(&prepared), ["TYR", "THR", "TYR"]);
    assert!(prepared.report().solute_charge.abs() < 1.0e-6);
}

/// D1: `fix` keeps the deposited coordination records (they document the
/// site), and its own `prepare` reads the repaired file as above.
#[test]
fn repaired_coordination_records_are_not_read_as_bonds() {
    let fixer = glysys::StructureFixer::new(glysys::FixOptions::default())
        .unwrap()
        .with_components(ccd(&["NGA"]));
    let fixed = fixer
        .fix_pdb_str(include_str!("fixtures/prepare/1bcj_galnac_calcium.pdb"))
        .unwrap();
    assert!(
        fixed
            .pdb
            .lines()
            .any(|line| line.starts_with("LINK") && line.contains("NGA") && line.contains("CA")),
        "{}",
        fixed.pdb
    );
    // The fixer gave the coordinating O3 and O4 their hydroxyl hydrogens.
    let names = fixed
        .pdb
        .lines()
        .filter(|line| line.starts_with("HETATM") && line.contains("NGA"))
        .map(|line| line[12..16].trim().to_string())
        .collect::<Vec<_>>();
    assert!(names.contains(&"HO3".to_string()), "{names:?}");
    assert!(names.contains(&"HO4".to_string()), "{names:?}");
    let prepared = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(&fixed.pdb)
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["0VB + ROH"]);
}

fn has_bond_between(system: &ParameterizedSystem, first: &str, second: &str) -> bool {
    system.bonds().iter().any(|bond| {
        let [a, b] = bond.atoms().map(|atom| label(system, atom));
        (a == first && b == second) || (a == second && b == first)
    })
}

/// D14: a steric clash is not a bond.  6MMT's GlcNAc on Asn C440 has its
/// acetyl methyl 1.37 A from Asp C441 OD2; `fix` wrote that contact as a
/// LINK and the reader took it for a bond, so the sugar was not read as
/// GLYCAM and failed in AM1.
#[test]
fn a_clash_at_an_acetyl_methyl_is_not_a_bond() {
    let pdb = include_str!("fixtures/prepare/6mmt_acetyl_clash.pdb");
    for repair in [false, true] {
        let prepared = builder(ComponentLibrary::new(), repair)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
        assert_eq!(glycam_readings(&prepared), ["0YB"], "repair {repair}");
        assert!(residue_names(&prepared).contains(&"NLN".to_string()));
        assert!((prepared.report().solute_charge + 1.0).abs() < 1.0e-6);
        assert!(has_bond_between(&prepared, "C/NLN440/ND2", "C/0YB909/C1"));
        assert!(!has_bond_between(&prepared, "C/0YB909/CME", "C/ASP441/OD2"));
        assert!(prepared.report().warnings.iter().any(|w| matches!(w,
            BuildWarning::ContactNotBonded(m) if m.contains("C8") && m.contains("OD2"))));
    }
    // fix no longer writes the clash as a LINK record.
    let fixed = glysys::StructureFixer::new(glysys::FixOptions::default())
        .unwrap()
        .fix_pdb_str(pdb)
        .unwrap();
    assert!(
        !fixed
            .pdb
            .lines()
            .any(|line| line.starts_with("LINK") && line.contains(" C8 ")),
        "{}",
        fixed.pdb
    );
}

/// D14: a sugar deposited with its leaving O1 although it is linked (6ZP5:
/// every GlcNAc).  Where the O1 lies on the atom it is linked through (0.06-
/// 0.61 A from the parent's O4 or the Asn ND2) it is one atom deposited twice;
/// where a LINK names the glycosidic bond and O1 lies elsewhere (W2), O1 is
/// the leaving atom.  Either way the anomeric-side copy goes and the glycan
/// is read as GLYCAM.
#[test]
fn leaving_anomeric_oxygens_of_linked_sugars_are_removed() {
    let pdb = include_str!("fixtures/prepare/6zp5_leaving_o1.pdb");
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(pdb)
        .unwrap();
    assert_eq!(
        glycam_readings(&prepared),
        ["4YB", "0YB", "4YB", "4YB", "0MB"]
    );
    let names = residue_names(&prepared);
    assert_eq!(names.iter().filter(|name| *name == "NLN").count(), 2);
    let charge = prepared.report().solute_charge;
    assert!((charge - charge.round()).abs() < 1.0e-6, "{charge}");
    let removed = prepared
        .report()
        .warnings
        .iter()
        .filter_map(|w| match w {
            BuildWarning::DuplicateAtomRemoved(m) => Some(m.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(removed.len(), 5, "{removed:?}");
    assert!(
        removed.iter().any(|m| m.starts_with("W/NAG/2 O1")),
        "{removed:?}"
    );
    // Without the repair, prepare removes the copies that coincide; the
    // chitobiose on Asn A630 alone then prepares as well.
    let chitobiose = pdb
        .lines()
        .filter(|line| {
            !(line.starts_with("ATOM") || line.starts_with("HETATM") || line.starts_with("LINK"))
                || line.contains(" A 6")
                || line.contains(" D ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let prepared = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(&chitobiose)
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["4YB", "0YB"]);
    assert_eq!(
        prepared
            .report()
            .warnings
            .iter()
            .filter(|w| matches!(w, BuildWarning::DuplicateAtomRemoved(_)))
            .count(),
        2
    );
}
