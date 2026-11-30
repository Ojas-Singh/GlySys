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

/// D4: protein caps and monatomic ions are not carbohydrates.  ACE and NH2
/// take the ff14SB ACE and NHE templates, bonded to their chains; iodide,
/// bromide, caesium, strontium and iron(III) take their Amber ion templates
/// (Joung-Cheatham, Li/Merz 12-6).  All failed with "too few heavy atoms for
/// a carbohydrate residue".
#[test]
fn caps_and_monatomic_ions_take_their_amber_templates() {
    let pdb = include_str!("fixtures/prepare/caps_and_ions.pdb");
    for repair in [false, true] {
        let prepared = builder(ComponentLibrary::new(), repair)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
        let names = residue_names(&prepared);
        for expected in ["ACE", "NHE", "IOD", "BR", "CS", "SR", "FE"] {
            assert!(
                names.contains(&expected.to_string()),
                "{expected} {names:?}"
            );
        }
        // ACE-SER-LEU (-1), PRO-LEU-NHE (+1), I- Br- Cs+ Sr2+ Fe3+ (+4).
        assert!((prepared.report().solute_charge - 4.0).abs() < 1.0e-6);
        assert!(has_bond_between(&prepared, "A/ACE0/C", "A/SER1/N"));
        assert!(has_bond_between(&prepared, "I/LEU303/C", "I/NHE304/N"));
        // Capped termini are not charged termini.
        let atoms = prepared.atoms();
        let serine_n = (0..atoms.len())
            .find(|&a| label(&prepared, a) == "A/SER1/N")
            .unwrap();
        assert_eq!(atoms[serine_n].atom_type(), "N");
        let iron = atoms.iter().find(|atom| atom.name() == "FE").unwrap();
        assert!((iron.charge() - 3.0).abs() < 1.0e-9);
    }
}

/// D25: wwPDB's free nucleobases (ADE, CYT, GUA, THY, URA) and CHES (NHE)
/// share names with legacy force-field nucleotides and Amber's amide cap;
/// they keep their wwPDB meaning and are small molecules for OpenFF Sage
/// (heavy atoms of the CCD ideal coordinates of ADE).
#[test]
fn free_adenine_is_a_small_molecule() {
    let pdb = "\
HETATM    1  N9  ADE A   1      -0.655  -0.000  -2.079  1.00  0.00           N
HETATM    2  C8  ADE A   1       0.680  -0.000  -2.352  1.00  0.00           C
HETATM    3  N7  ADE A   1       1.360  -0.000  -1.242  1.00  0.00           N
HETATM    4  C5  ADE A   1       0.507   0.005  -0.190  1.00  0.00           C
HETATM    5  C6  ADE A   1       0.660  -0.000   1.205  1.00  0.00           C
HETATM    6  N6  ADE A   1       1.919  -0.000   1.780  1.00  0.00           N
HETATM    7  N1  ADE A   1      -0.432  -0.000   1.962  1.00  0.00           N
HETATM    8  C2  ADE A   1      -1.637  -0.000   1.423  1.00  0.00           C
HETATM    9  N3  ADE A   1      -1.829  -0.000   0.121  1.00  0.00           N
HETATM   10  C4  ADE A   1      -0.796  -0.000  -0.715  1.00  0.00           C
END
";
    let fixer = glysys::StructureFixer::new(glysys::FixOptions::default()).unwrap();
    assert_eq!(fixer.component_requests(pdb).unwrap(), ["ADE"]);
    let prepared = builder(ccd(&["ADE"]), true).prepare_pdb_str(pdb).unwrap();
    assert!(prepared.report().warnings.iter().any(
        |w| matches!(w, BuildWarning::SmallMoleculeParameterized(m) if m.contains("A/ADE/1"))
    ));
    assert_eq!(prepared.atom_count(), 15);
}

/// D12: a carbohydrate deposited without an exocyclic atom its name defines
/// is completed by the repair (from the wwPDB definition, like a protein
/// side chain), not read as the smaller sugar its atoms fit: 6GFJ's GLC
/// without O6 was prepared as alpha-D-quinovose (4QA).  Without the repair
/// it is rejected as incomplete.
#[test]
fn an_incomplete_glucose_is_completed_not_renamed() {
    let pdb = include_str!("fixtures/prepare/6gfj_glucose_without_o6.pdb");
    let prepared = builder(ccd(&["GLC"]), true).prepare_pdb_str(pdb).unwrap();
    assert_eq!(glycam_readings(&prepared), ["4GA + ROH", "0GA"]);
    let find = |name: &str| {
        (0..prepared.atom_count())
            .find(|&a| label(&prepared, a) == name)
            .unwrap()
    };
    let (o6, c6) = (find("E/4GA1/O6"), find("E/4GA1/C6"));
    let d = {
        let (a, b) = (
            prepared.atoms()[o6].position(),
            prepared.atoms()[c6].position(),
        );
        ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
    };
    assert!((d - 1.43).abs() < 0.05, "C6-O6 {d}");
    assert!(prepared.report().solute_charge.abs() < 1.0e-6);
    let error = builder(ccd(&["GLC"]), false)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("E/GLC/1") && error.contains("incomplete"),
        "{error}"
    );
}

/// D12: an atom "missing" next to an atom that a LINK bonds elsewhere was
/// replaced by that linkage and is not rebuilt (3OLD: acarbose's G6D has no
/// O4 because its C4 bonds the valienamine N1).
#[test]
fn an_atom_replaced_by_a_linkage_is_not_rebuilt() {
    let fixed = glysys::StructureFixer::new(glysys::FixOptions::default())
        .unwrap()
        .with_components(ccd(&["GLC", "G6D", "ACI"]))
        .fix_pdb_str(include_str!("fixtures/prepare/3old_acarbose_g6d.pdb"))
        .unwrap();
    assert_eq!(fixed.report.heavy_atoms_added, 0);
    assert!(!fixed.pdb.lines().any(|line| {
        line.starts_with("HETATM") && &line[17..20] == "G6D" && line[12..16].trim() == "O4"
    }));
}

/// D5: a chain-end residue deposited with only its N (1HKD THR B49) cannot
/// be placed; the repair removes it and GLY B48 becomes the C terminus
/// (it used to keep the lone N, and preparation failed on the missing CA).
#[test]
fn a_chain_end_residue_with_only_its_nitrogen_is_removed() {
    let pdb = include_str!("fixtures/prepare/1hkd_n_only_terminus.pdb");
    let fixed = glysys::StructureFixer::new(glysys::FixOptions {
        missing_residues: glysys::MissingResidues::Internal,
        ..glysys::FixOptions::default()
    })
    .unwrap()
    .fix_pdb_str(pdb)
    .unwrap();
    assert_eq!(fixed.report.removed_residues.get("THR"), Some(&1));
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(pdb)
        .unwrap();
    assert_eq!(residue_names(&prepared), ["LEU", "SER", "GLY"]);
    assert!(prepared.atoms().iter().any(|atom| atom.name() == "OXT"));
    assert!(prepared.report().solute_charge.abs() < 1.0e-6);
}

/// D19: bonds inside a residue come from its template or chemical component
/// definition.  The repaired file's CONECT records (distance bonding) list
/// the hydrogen on 1UWF's distorted glycerol C2 as bonded to O2 and C3 too;
/// preparation took them as bonds ("no small-molecule bond O2-H2").
#[test]
fn conect_records_inside_a_residue_are_not_bonds() {
    let pdb = include_str!("fixtures/prepare/1uwf_distorted_glycerol.pdb");
    let prepared = builder(ccd(&["GOL"]), true).prepare_pdb_str(pdb).unwrap();
    assert_eq!(prepared.atom_count(), 14);
    // C3H8O3: 13 bonds.
    assert_eq!(prepared.bonds().len(), 13);
    assert!(!has_bond_between(&prepared, "A/GOL1160/O2", "A/GOL1160/H2"));
}

/// D18: a hydrogen on a leaving atom leaves with it, whatever the definition
/// flags it (PLM's H on its leaving O1, 3AYM; DAF's HO1, 1BG9): preparation
/// asked for it after the repair had rightly left it out ("1 hydrogens are
/// missing (H); repair the structure first").  Here an acetyl deposited
/// without its leaving OXT: the error is now the chemistry (a radical).
#[test]
fn a_hydrogen_on_an_absent_leaving_atom_is_not_required() {
    let cif = ACETATE_CIF
        .replace("data_ACT", "data_LVX")
        .replace("_chem_comp.id ACT", "_chem_comp.id LVX")
        .replace(
            "_chem_comp_atom.charge\n",
            "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n",
        )
        .replace("C C 0 ", "C C 0 N ")
        .replace("O O 0 ", "O O 0 N ")
        .replace("OXT O -1 ", "OXT O 0 Y ")
        .replace("CH3 C 0 ", "CH3 C 0 N ")
        .replace("H1 H 0 ", "H1 H 0 N ")
        .replace("H2 H 0 ", "H2 H 0 N ")
        .replace("H3 H 0 ", "H3 H 0 N ")
        .replace("CH3 H3 SING\n", "CH3 H3 SING\nOXT HXT SING\n")
        .replace(
            "H3 H 0 N 0.425 -1.865 -0.887\n",
            "H3 H 0 N 0.425 -1.865 -0.887\nHXT H 0 N 0.152 1.903 0.002\n",
        );
    let mut library = ComponentLibrary::new();
    library.add_cif(&cif).unwrap();
    assert!(library.get("LVX").unwrap().atom("OXT").unwrap().leaving);
    let pdb = "\
HETATM    1  C   LVX A   1       0.000   0.000   0.000  1.00  0.00           C
HETATM    2  O   LVX A   1       1.230   0.000   0.000  1.00  0.00           O
HETATM    3  CH3 LVX A   1      -0.750  -1.300   0.000  1.00  0.00           C
END
";
    let error = builder(library, true)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert!(!error.contains("hydrogens are missing"), "{error}");
}

/// D13: fix and prepare agree on where a chain continues when the deposit
/// lacks a backbone atom at the junction (4U61 PHE C209 without N; 1H3T ASN
/// B276 without CA and TRP B277 without N, CA, CB).  fix used to cap the
/// residue before as a C terminus (OXT) while the rebuilt N closed the
/// peptide bond, and prepare then failed: "heavy atom OXT is not present in
/// template ALA".
#[test]
fn a_missing_backbone_atom_at_a_junction_does_not_break_the_chain() {
    let pdb = include_str!("fixtures/prepare/missing_backbone_atoms_at_junctions.pdb");
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(pdb)
        .unwrap();
    let oxt = prepared
        .atoms()
        .iter()
        .enumerate()
        .filter(|(_, atom)| atom.name() == "OXT")
        .map(|(index, _)| label(&prepared, index))
        .collect::<Vec<_>>();
    assert_eq!(oxt, ["C/PRO210/OXT", "B/VAL279/OXT"]);
    assert!(has_bond_between(&prepared, "C/ALA208/C", "C/PHE209/N"));
    assert!(has_bond_between(&prepared, "B/ASN276/C", "B/TRP277/N"));
    let charge = prepared.report().solute_charge;
    assert!((charge - charge.round()).abs() < 1.0e-6);
}

/// D13: an amino acid bonded to nothing (a free glycine ligand, 6OM2 C/GLY/
/// 601) has no ff14SB template with both termini; it is rejected as such,
/// not prepared with one terminus and a dangling bond.
#[test]
fn a_free_amino_acid_is_rejected_clearly() {
    let pdb = "\
HETATM28563  N   GLY C 601      19.994 -21.017  -2.814  1.00104.33           N
HETATM28564  CA  GLY C 601      18.812 -21.430  -2.080  1.00103.75           C
HETATM28565  C   GLY C 601      18.715 -20.799  -0.703  1.00102.89           C
HETATM28566  O   GLY C 601      18.296 -21.444   0.258  1.00102.26           O
END
";
    for repair in [false, true] {
        let error = builder(ComponentLibrary::new(), repair)
            .prepare_pdb_str(pdb)
            .unwrap_err()
            .to_string();
        assert!(error.contains("free amino acid"), "{error}");
    }

    // a caller working on a cut-out region can take it, and is told
    let options = BuildOptions {
        add_water: false,
        add_ions: false,
        lone_residues: true,
        ..BuildOptions::default()
    };
    let prepared = SystemBuilder::new(options)
        .unwrap()
        .prepare_pdb_str(pdb)
        .unwrap();
    assert!((prepared.report().solute_charge - 1.0).abs() < 1.0e-6);
    let warnings = serde_json::to_string(&prepared.report().warnings).unwrap();
    assert!(
        warnings.contains("lone_residue") && warnings.contains("C/GLY/601"),
        "{warnings}"
    );
}

/// D20: a sulfur bonds one other.  1IGY lists hinge CYS D240 in two SSBOND
/// records (with B240 at 2.05 A and D242 at 2.99 A); both became bonds and
/// preparation failed: "no parameter for angle atom types S-S-S".  The
/// closest pairs are taken (B240-D240, B242-D242).
#[test]
fn a_cysteine_in_two_ssbond_records_bonds_one_partner() {
    let pdb = include_str!("fixtures/prepare/1igy_hinge_disulfides.pdb");
    for repair in [false, true] {
        let prepared = builder(ComponentLibrary::new(), repair)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
        assert!(has_bond_between(&prepared, "B/CYX240/SG", "D/CYX240/SG"));
        assert!(has_bond_between(&prepared, "B/CYX242/SG", "D/CYX242/SG"));
        assert!(!has_bond_between(&prepared, "D/CYX240/SG", "D/CYX242/SG"));
        let charge = prepared.report().solute_charge;
        assert!((charge - charge.round()).abs() < 1.0e-6);
    }
}

/// D2: the two anomers of one galactose deposited as two residues, altloc A
/// (GLA B901, 0.40) and altloc B (GAL B902, 0.60).  Both were kept, bonded to
/// each other through their overlapping atoms, and failed in AM1.  One copy
/// is kept, the higher occupancy, with or without the repair.
#[test]
fn alternates_split_over_two_residues_keep_one_copy() {
    let pdb = include_str!("fixtures/prepare/1oko_split_alternates.pdb");
    for repair in [false, true] {
        let prepared = builder(ComponentLibrary::new(), repair)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
        assert_eq!(glycam_readings(&prepared), ["0LB + ROH"], "repair {repair}");
        assert!(prepared.report().warnings.iter().any(|w| matches!(w,
            BuildWarning::AlternateLocationSelected(m) if m.contains("B/GLA/901") && m.contains("removed"))));
    }
    // At full occupancy they are not alternates: preparation refuses the
    // overlap rather than build two molecules in one place.
    let full = pdb.replace(" 0.40 ", " 1.00 ").replace(" 0.60 ", " 1.00 ");
    let error = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(&full)
        .unwrap_err()
        .to_string();
    assert!(error.contains("overlap"), "{error}");
}

fn unusual(system: &ParameterizedSystem) -> Vec<String> {
    system
        .report()
        .warnings
        .iter()
        .filter_map(|warning| match warning {
            BuildWarning::UnusualGlycanChemistry(message) => Some(message.clone()),
            _ => None,
        })
        .collect()
}

/// Item 9: unnatural chemistry the coordinates give is built as deposited
/// and reported as `unusual_glycan_chemistry`, one warning per residue:
/// 3GHG models the second GlcNAc of an N-glycan alpha.
#[test]
fn an_alpha_glcnac_in_an_n_glycan_is_reported() {
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(include_str!("fixtures/prepare/3ghg_alpha_glcnac.pdb"))
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["4YB", "0YA"]);
    let warnings = unusual(&prepared);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with("W/0YA/2") && warnings[0].contains("H/NLN/364"));
}

/// Item 9: 2W08's NAG on Asn A32 has C2, C3 and C5 modelled inverted, so its
/// coordinates are an L-GalNAc; built as deposited and reported.
#[test]
fn an_l_sugar_where_the_name_means_a_d_sugar_is_reported() {
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(include_str!("fixtures/prepare/2w08_l_galnac_on_asn.pdb"))
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["0vB"]);
    let warnings = unusual(&prepared);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("A/NAG/207") && warnings[0].contains("L-sugar"));
}

/// Improper torsions of a tleap prmtop: (atoms in written order, force).
fn tleap_impropers(prmtop: &str) -> Vec<([usize; 4], f64)> {
    let section = |name: &str| -> Vec<f64> {
        let mut lines = prmtop
            .lines()
            .skip_while(|line| !line.starts_with(&format!("%FLAG {name}")))
            .skip(2);
        let mut values = Vec::new();
        for line in lines.by_ref() {
            if line.starts_with('%') {
                break;
            }
            let width = if name.starts_with("DIHEDRALS") { 8 } else { 16 };
            for chunk in line.as_bytes().chunks(width) {
                let text = std::str::from_utf8(chunk).unwrap().trim();
                if !text.is_empty() {
                    values.push(text.parse::<f64>().unwrap());
                }
            }
        }
        values
    };
    let forces = section("DIHEDRAL_FORCE_CONSTANT");
    let mut impropers = Vec::new();
    for flag in ["DIHEDRALS_INC_HYDROGEN", "DIHEDRALS_WITHOUT_HYDROGEN"] {
        for term in section(flag).chunks(5) {
            if term[3] < 0.0 {
                let atom = |value: f64| (value.abs() / 3.0) as usize;
                impropers.push((
                    [atom(term[0]), atom(term[1]), atom(term[2]), atom(term[3])],
                    forces[term[4] as usize - 1],
                ));
            }
        }
    }
    impropers.sort_by_key(|a| a.0);
    impropers
}

/// D8 and D17: impropers as tleap writes them.  tleap (LEaP parmSet.c)
/// takes one parameter line per centre and puts the atoms in that line's
/// order, wildcard and same-type atoms in ascending index; GlySys used its
/// own neighbour order (backbone C as CA-O-C-N instead of CA-N-C-O), which
/// changes the improper energy, and wrote an improper once per matching line
/// (GlcNS N2 matches "S -Cg-Ng-H" and "Cg-S -Ng-H": written twice).
#[test]
fn impropers_follow_tleap() {
    let prepared = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("fixtures/dipeptide.pdb"))
    .unwrap();
    let mut ours = prepared
        .dihedrals()
        .iter()
        .filter(|dihedral| dihedral.is_improper())
        .map(|dihedral| (dihedral.atoms(), dihedral.force()))
        .collect::<Vec<_>>();
    ours.sort_by_key(|a| a.0);
    let reference = tleap_impropers(include_str!("fixtures/dipeptide.prmtop"));
    assert!(reference.len() >= 3, "{reference:?}");
    assert_eq!(
        ours.iter().map(|(atoms, _)| *atoms).collect::<Vec<_>>(),
        reference
            .iter()
            .map(|(atoms, _)| *atoms)
            .collect::<Vec<_>>()
    );
    for ((_, force), (_, expected)) in ours.iter().zip(&reference) {
        assert!((force - expected).abs() < 1.0e-6);
    }
    // tleap keeps each improper line it uses in sorted form and gives that
    // order to every later use: a chitotetraose built by tleap (sequence
    // { ROH 4YB 4YB 4YB 0YB }) has its first GlcNAc N2 improper as
    // C2N-H2N-N2-C2 (the line "C -H -Ng-Cg") and the later ones as
    // C2N-C2-N2-H2N.
    let glycan = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("fixtures/prepare/chitotetraose_tleap.pdb"))
    .unwrap();
    let mut ours = glycan
        .dihedrals()
        .iter()
        .filter(|dihedral| dihedral.is_improper())
        .map(|dihedral| dihedral.atoms())
        .collect::<Vec<_>>();
    ours.sort();
    let reference = tleap_impropers(include_str!("fixtures/prepare/chitotetraose_tleap.prmtop"))
        .into_iter()
        .map(|(atoms, _)| atoms)
        .collect::<Vec<_>>();
    assert_eq!(ours, reference);
    // One improper per N-sulfated glucosamine N2.
    let gag = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("fixtures/sulfated_gag_with_cap.pdb"))
    .unwrap();
    let sulfamates = gag
        .residues()
        .iter()
        .filter(|residue| matches!(residue.name(), "QYS" | "VYS"))
        .count();
    let n2 = gag
        .dihedrals()
        .iter()
        .filter(|dihedral| {
            let center = dihedral.atoms()[2];
            dihedral.is_improper()
                && gag.atoms()[center].name() == "N2"
                && matches!(
                    gag.residues()[gag.atoms()[center].residue_index()].name(),
                    "QYS" | "VYS"
                )
        })
        .count();
    assert!(sulfamates >= 2);
    assert_eq!(n2, sulfamates);
}

/// D22: 3GVJ's beta-Neu5Ac (SLB) has a distorted C2 whose in-residue triple
/// (C1, C3, O6) is nearly flat with the alpha sign; the triples with O2 give
/// beta clearly.  The anomer is read from all four substituents (it was
/// prepared alpha).
#[test]
fn a_distorted_ketose_anomer_is_read_from_all_four_substituents() {
    let prepared = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(include_str!(
            "fixtures/prepare/3gvj_distorted_sialic_acid.pdb"
        ))
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["0SB + ROH"]);
}

/// Heavy atoms deposited on top of each other (1RZM: the CE of MET A211 and
/// of MET B211 0.49 A apart) are not two positions: the repair rebuilds one
/// side-chain atom from the template and relaxes it; without the repair the
/// overlap is refused.
#[test]
fn an_overlapping_side_chain_atom_is_rebuilt() {
    let pdb = include_str!("fixtures/prepare/1rzm_overlapping_methionines.pdb");
    let prepared = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(pdb)
        .unwrap();
    let find = |name: &str| {
        (0..prepared.atom_count())
            .find(|&a| label(&prepared, a) == name)
            .unwrap()
    };
    let (a, b) = (
        prepared.atoms()[find("A/MET211/CE")].position(),
        prepared.atoms()[find("B/MET211/CE")].position(),
    );
    let d = ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt();
    assert!(d > 2.0, "CE-CE {d}");
    assert!(prepared.report().warnings.iter().any(|w| matches!(w,
        BuildWarning::StructureRepaired(m) if m.contains("MET/211 CE removed"))));
    let error = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert!(error.contains("overlap"), "{error}");
}

/// A glycosidic bond stretched beyond the bonding window, with no record
/// (9RNZ: sucrose deposited as GLC and FRU, GLC C1 1.83 A from FRU O2).  The
/// O1 the glucose would be given lies on FRU O2, which the overlap check
/// refused; the pair is the glycosidic bond, read as Glc-alpha-1,2-Fru-beta.
#[test]
fn a_stretched_glycosidic_bond_is_read_as_a_bond() {
    let prepared = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(include_str!("fixtures/prepare/9rnz_stretched_sucrose.pdb"))
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["0GA", "2CU"]);
    assert_eq!(prepared.atom_count(), 45);
    assert!(prepared.report().solute_charge.abs() < 1.0e-6);
    assert!(has_bond_between(&prepared, "A/0GA505/C1", "A/2CU506/O2"));
    assert!(prepared.report().warnings.iter().any(|w| matches!(w,
        BuildWarning::StretchedGlycosidicBond(m) if m.contains("1.83 A"))));
}

/// An atom a linkage replaced is not missing.  1LTE names a beta-
/// xylopyranose XYL, the code of xylitol, whose definition does not flag O1
/// as leaving; the residue is linked at C1 to BMA O2 and has no O1.  It was
/// refused as incomplete; it is xylose linked at C1, by the record or, without
/// it, by the bonding distance.
#[test]
fn an_anomeric_oxygen_replaced_by_a_linkage_is_not_missing() {
    let pdb = include_str!("fixtures/prepare/1lte_xylose_named_xyl.pdb");
    let without_record = pdb
        .lines()
        .filter(|line| !line.starts_with("LINK"))
        .collect::<Vec<_>>()
        .join("\n");
    for input in [pdb, without_record.as_str()] {
        let prepared = builder(ccd(&["XYL"]), false)
            .prepare_pdb_str(input)
            .unwrap();
        assert_eq!(glycam_readings(&prepared), ["2MB + ROH", "0XB"]);
        assert!(has_bond_between(&prepared, "B/2MB3/O2", "B/0XB4/C1"));
        assert!(prepared.report().solute_charge.abs() < 1.0e-6);
    }
}

/// A carbohydrate completion whose rebuilt atoms land on another residue is
/// undone (the rebuilt atoms are not relaxed).  1Q7T's octyl glucoside BOG
/// B402 is deposited with its octyl chain cut after C1'; the ideal chain ran
/// through the ring of PHE B216 (C6' 1.47 A from CE1) and the contact was
/// refused as a covalent ligand.  It is now refused as incomplete, with the
/// reason in the repair report (before the completion it was prepared as
/// methyl glucoside, another molecule).
#[test]
fn a_completion_that_lands_on_another_residue_is_undone() {
    let pdb = include_str!("fixtures/prepare/1q7t_truncated_octyl_glucoside.pdb");
    let error = builder(ccd(&["BOG"]), true)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("B/BOG/402") && error.contains("incomplete"),
        "{error}"
    );
    let fixed = glysys::StructureFixer::new(glysys::FixOptions::default())
        .unwrap()
        .with_components(ccd(&["BOG"]))
        .fix_pdb_str(pdb)
        .unwrap();
    assert!(
        fixed.report.unresolved.iter().any(|note| note.contains("B/BOG/402: not completed")
            && note.contains("B/PHE/216 CE1")),
        "{:?}",
        fixed.report.unresolved
    );
}

/// Every atom of every prepared system has the mass of its element.  F, Br
/// and I in small molecules were given mass 0 (the element table knew only
/// H, C, N, O, Na, P, S, Cl): written so to the snapshot, prmtop and GROMACS
/// topology, and refused by glysys-md.  Small-molecule atoms take the
/// standard atomic weight; force-field types keep the Amber files' masses,
/// which agree with it to their rounding.  Every fixture that prepares is
/// checked, and a solvated system for water and ions.
#[test]
fn every_atom_has_the_mass_of_its_element() {
    let check = |label: &str, system: &ParameterizedSystem| {
        for (index, atom) in system.atoms().iter().enumerate() {
            let standard = glysys::standard_atomic_weight(atom.element())
                .unwrap_or_else(|| panic!("{label} atom {index}: element {}", atom.element()));
            assert!(
                atom.mass() > 0.0 && (atom.mass() - standard).abs() <= 1.0e-3 * standard,
                "{label} {}: mass {} for element {} ({standard})",
                self::label(system, index),
                atom.mass(),
                atom.element()
            );
            // Small-molecule (Sage) types: the standard weight itself.
            if atom.atom_type().starts_with('s') {
                assert_eq!(
                    atom.mass(),
                    standard,
                    "{label} {}",
                    self::label(system, index)
                );
            }
        }
    };
    let halogens = builder(ccd(&["06C", "2BM", "CFT"]), false)
        .prepare_pdb_str(include_str!("fixtures/prepare/halomethanes_f_br_i.pdb"))
        .unwrap();
    check("halomethanes", &halogens);
    let mass = |name: &str| {
        let atom = halogens
            .atoms()
            .iter()
            .find(|atom| atom.name() == name)
            .unwrap();
        atom.mass()
    };
    assert_eq!(
        (mass("I1"), mass("BR1"), mass("FB1")),
        (126.90, 79.904, 18.998)
    );
    // system.pdb names the element (bromine was written X).
    let elements = halogens
        .pdb_string()
        .lines()
        .filter(|line| line.starts_with("HETATM"))
        .map(|line| line[76..78].trim().to_string())
        .collect::<Vec<_>>();
    assert_eq!(&elements[4..8], ["I", "C", "Br", "Br"]);

    let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/prepare");
    let names = std::fs::read_dir(format!("{directory}/ccd"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let names = names.iter().map(String::as_str).collect::<Vec<_>>();
    let mut prepared = 0;
    let mut paths = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "pdb"))
        .collect::<Vec<_>>();
    paths.sort();
    for path in &paths {
        let pdb = std::fs::read_to_string(path).unwrap();
        let label = path.file_name().unwrap().to_string_lossy();
        for repair in [false, true] {
            if let Ok(system) = builder(ccd(&names), repair).prepare_pdb_str(&pdb) {
                check(&label, &system);
                prepared += 1;
            }
        }
    }
    assert!(prepared >= 30, "{prepared} fixtures prepared");

    let solvated = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(include_str!("fixtures/dipeptide.pdb"))
        .unwrap();
    assert!(solvated.report().waters > 0);
    check("solvated dipeptide", &solvated);
}

/// The completion guard lets the glycosidic oxygen of a linked sugar through.
/// 8Y00's xylose A203 is deposited without O4, and the xylose E1 linked there
/// carries the glycosidic oxygen as its own O1 (0.66 A from where O4
/// belongs).  The rebuilt O4 lies on that copy and 1.3-1.9 A from E1's C1 and
/// O5, its bonded neighbours, not a clash; E1's copy goes as an atom
/// deposited twice and the pair is Xyl-beta-1,4-Xyl.
#[test]
fn a_rebuilt_glycosidic_oxygen_on_a_linked_sugar_is_kept() {
    let prepared = builder(ccd(&["XYP"]), true)
        .prepare_pdb_str(include_str!(
            "fixtures/prepare/8y00_xylose_oxygen_on_linked_sugar.pdb"
        ))
        .unwrap();
    assert_eq!(glycam_readings(&prepared), ["0XB", "4XB + ROH"]);
    assert!(has_bond_between(&prepared, "A/4XB203/O4", "E/0XB1/C1"));
    assert!(prepared.report().solute_charge.abs() < 1.0e-6);
    assert!(prepared.report().warnings.iter().any(|w| matches!(w,
        BuildWarning::DuplicateAtomRemoved(m) if m.contains("E/XYP/1 O1"))));
}

/// The warning that supplied glycan hydrogens were kept counts the
/// hydrogens a GLYCAM carbohydrate keeps: a methanol given with its
/// hydrogens is a small molecule (the warning called its 4 hydrogens
/// "glycan" hydrogens), and the hydrogens the fixer puts on a wwPDB-named
/// GalNAc are rebuilt from the GLYCAM template, not kept; a glycan in
/// GLYCAM naming keeps all of them.
#[test]
fn only_carbohydrate_hydrogens_are_reported_as_glycan_hydrogens() {
    let glycan_hydrogens = |system: &ParameterizedSystem| {
        system
            .report()
            .warnings
            .iter()
            .filter_map(|warning| match warning {
                BuildWarning::InputGlycanHydrogensPreserved(message) => Some(message.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let methanol = "\
HETATM    1  C   MOH A   1       0.737  -0.015  -0.000  1.00  0.00           C
HETATM    2  O   MOH A   1      -0.690   0.068   0.000  1.00  0.00           O
HETATM    3  H1  MOH A   1       1.070  -0.549   0.890  1.00  0.00           H
HETATM    4  H2  MOH A   1       1.070  -0.549  -0.890  1.00  0.00           H
HETATM    5  H3  MOH A   1       1.159   0.990  -0.000  1.00  0.00           H
HETATM    6  HO  MOH A   1      -1.133  -0.792   0.000  1.00  0.00           H
END
";
    let prepared = builder(ccd(&["MOH"]), false)
        .prepare_pdb_str(methanol)
        .unwrap();
    assert_eq!(prepared.atom_count(), 6);
    assert_eq!(glycan_hydrogens(&prepared), Vec::<String>::new());
    let galnac = builder(ccd(&["NGA"]), true)
        .prepare_pdb_str(include_str!("fixtures/prepare/1bcj_galnac_calcium.pdb"))
        .unwrap();
    assert_eq!(glycan_hydrogens(&galnac), Vec::<String>::new());
    // 0YB + ROH in GLYCAM naming with all 15 hydrogens.
    let glycam = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(include_str!("fixtures/glycan.pdb"))
        .unwrap();
    assert_eq!(
        glycan_hydrogens(&glycam),
        [
            "15 supplied glycan hydrogen/deuterium coordinates were retained when compatible with GLYCAM"
        ]
    );
}

/// The closest pair of hydrogens of one residue in a repaired structure
/// (PDB text), with their names.
fn closest_pair(pdb: &str, residue: &str) -> (f64, String, String) {
    let atoms = pdb
        .lines()
        .filter(|line| line.starts_with("HETATM") || line.starts_with("ATOM"))
        .filter(|line| line[17..20].trim() == residue && line[76..78].trim() == "H")
        .map(|line| {
            let coordinate = |start: usize| line[start..start + 8].trim().parse::<f64>().unwrap();
            (
                line[12..16].trim().to_string(),
                [coordinate(30), coordinate(38), coordinate(46)],
            )
        })
        .collect::<Vec<_>>();
    let mut closest = (f64::INFINITY, String::new(), String::new());
    for (index, (first, a)) in atoms.iter().enumerate() {
        for (second, b) in &atoms[index + 1..] {
            let distance = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
            if distance < closest.0 {
                closest = (distance, first.clone(), second.clone());
            }
        }
    }
    closest
}

fn fixed(pdb: &str, components: ComponentLibrary) -> String {
    glysys::StructureFixer::new(glysys::FixOptions::default())
        .unwrap()
        .with_components(components)
        .fix_pdb_str(pdb)
        .unwrap()
        .pdb
}

/// E3 (final benchmark): `fix` put two or three hydrogens of one atom at one
/// point. An acetonitrile methyl (4END) took its torsion reference from the
/// nitrile N, in line with C1-C2, so every hydrogen got the same torsion; a
/// sulfonamide N next to S=O (6TTF) was taken for a planar amide N, and both
/// its hydrogens were placed cis. Preparation refused both: "atoms overlap".
#[test]
fn hydrogens_of_one_atom_are_placed_apart() {
    for (pdb, name, atoms) in [
        (
            include_str!("fixtures/prepare/4end_acetonitrile.pdb"),
            "CCN",
            6,
        ),
        (
            include_str!("fixtures/prepare/6ttf_sulfonamide.pdb"),
            "LZ2",
            24,
        ),
    ] {
        let repaired = fixed(pdb, ccd(&[name]));
        let (distance, first, second) = closest_pair(&repaired, name);
        assert!(distance > 1.4, "{name}: {first}-{second} {distance:.3} A");
        let prepared = builder(ccd(&[name]), true)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(prepared.atom_count(), atoms, "{name}");
    }
}

/// E3 and E5: a ligand bonded to another residue (5D6L: the acetamide's
/// methyl C2 to Cys 265 SG) kept the three hydrogens its definition gives
/// the methyl, two at one point; preparation then failed on the overlap
/// ("atoms overlap") instead of saying that covalently bound ligands are not
/// supported, which it now says before parameterizing the ligand.
#[test]
fn a_covalently_bound_ligand_is_refused_as_such() {
    let pdb = include_str!("fixtures/prepare/5d6l_acetamide_on_cys.pdb");
    let repaired = fixed(pdb, ccd(&["ACM"]));
    let (distance, first, second) = closest_pair(&repaired, "ACM");
    assert!(distance > 1.4, "{first}-{second} {distance:.3} A");
    let methyl = repaired
        .lines()
        .filter(|line| line.starts_with("HETATM") && line[17..20].trim() == "ACM")
        .filter(|line| line[12..16].trim().starts_with("H2"))
        .count();
    assert_eq!(methyl, 2, "{repaired}");
    let error = builder(ccd(&["ACM"]), true)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "covalently bound small molecules are not supported (A/ACM/1211 C2 - A/CYS/265 SG)"
        ),
        "{error}"
    );
}

/// E1: a contact from distance is a bond only if both carbohydrates take it
/// for one. 4ZBC's free GLC 406 has its C6 1.66 A from O6 of GLC 407; for
/// 406 a clash at C6, but 407 was read as 6-linked (6GA + ROH) with no bond
/// made: solute charge -0.194.
#[test]
fn a_clash_one_sugar_refuses_does_not_link_the_other() {
    let pdb = include_str!("fixtures/prepare/4zbc_glucose_clash.pdb");
    for repair in [false, true] {
        let prepared = builder(ccd(&["GLC"]), repair)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
        assert_eq!(glycam_readings(&prepared), ["0GA + ROH", "0GA + ROH"]);
        assert!(prepared.report().solute_charge.abs() < 1.0e-6);
        assert!(prepared.report().warnings.iter().any(|w| matches!(w,
            BuildWarning::ContactNotBonded(m) if m.contains("C6") && m.contains("O6"))));
    }
}

/// E8: a CONECT record between two atoms of one deposited residue stays
/// inside it. A repaired file lists every atom pair of a heterogen within
/// 1.95 A; 2DD4's distorted fructose has its O2 1.80 A from its ring O5,
/// and once the sugar was read as GLYCAM 0CU + ROH (O2 becoming ROH O1) the
/// record bonded ROH O1 to O5: "no parameter for bond atom types Oh-Os".
#[test]
fn a_record_inside_one_deposited_residue_does_not_bond_its_split_parts() {
    let pdb = include_str!("fixtures/prepare/2dd4_distorted_fructose.pdb");
    let prepared = builder(ccd(&["FRU"]), true)
        .prepare_pdb_str(pdb)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(glycam_readings(&prepared).len(), 1);
    assert!(prepared.report().solute_charge.abs() < 1.0e-6);
    for bond in prepared.bonds() {
        let [a, b] = bond.atoms().map(|atom| prepared.atoms()[atom].element());
        assert!(!(a == 8 && b == 8), "{}", label(&prepared, bond.atoms()[0]));
    }
}

/// E8: two oxygens are never bonded in a carbohydrate. A LINK record between
/// O4 of one glucose and O1 of another (added to 4ZBC's glucoses for the
/// test) made GLC 407 a form linked at O1, which GLYCAM does not have.
#[test]
fn a_record_between_two_sugar_oxygens_is_not_a_bond() {
    let pdb = include_str!("fixtures/prepare/glucoses_linked_through_two_oxygens.pdb");
    for repair in [false, true] {
        let prepared = builder(ccd(&["GLC"]), repair)
            .prepare_pdb_str(pdb)
            .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
        assert!(prepared.report().solute_charge.abs() < 1.0e-6);
        assert!(!has_bond_between(&prepared, "B/0GA406/O4", "B/ROH407/O1"));
        assert!(
            prepared.report().warnings.iter().any(|w| matches!(w,
            BuildWarning::ContactNotBonded(m) if m.contains("two oxygens"))),
            "repair {repair}"
        );
    }
}

/// E2: a sugar bonded to a residue GLYCAM has no linkage form for (4CJ8: the
/// GalNAc C1 1.30 A from Gln 192 NE2, bonded by `fix`) was prepared with
/// the linkage residue's +0.194 unbalanced: "solute charge -0.806 is not
/// within tolerance of an integer". It is refused by name.
#[test]
fn glycosylation_at_an_unsupported_residue_is_refused_by_name() {
    let pdb = include_str!("fixtures/prepare/4cj8_galnac_on_gln.pdb");
    let error = builder(ccd(&["NGA"]), true)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("M/GLN/192: glycosylation at Gln NE2 (bonded to M/0VB/1247 C1)")
            && error.contains("Asn ND2, Ser OG, Thr OG1 and Hyp OD1 only"),
        "{error}"
    );
    // GLYCAM's own linkage residues are no glycan: an O-GlcNAc Ser inside a
    // chain (1QLF) keeps its peptide bonds (OLS is a GLYCAM residue, and the
    // check took Pro 3 C - OLS 4 N for a glycosylation of Pro)
    let prepared = builder(ccd(&["NAG"]), true)
        .prepare_pdb_str(include_str!(
            "fixtures/prepare/1qlf_o_glcnac_ser_in_chain.pdb"
        ))
        .unwrap_or_else(|error| panic!("{error}"));
    assert!(residue_names(&prepared).contains(&"OLS".to_string()));
    assert!(has_bond_between(&prepared, "C/PRO3/C", "C/OLS4/N"));
}

/// E4: a missing bonded parameter names the atoms and residues of its term
/// (5L1B: the deposit's LINK between Phe 515 O and Phe 517 N, a clash).
#[test]
fn a_missing_parameter_names_its_atoms() {
    let pdb = include_str!("fixtures/prepare/5l1b_link_at_clash.pdb");
    let error = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(pdb)
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        "no parameter for bond atom types O-N (A/PHE/515 O - A/PHE/517 N)"
    );
}

/// E6: an ACE cap deposited after its chain (7ZBE: ACE 401, with a LINK
/// from its C to the N of Met 1) is ff14SB's ACE before Met 1; it went to
/// the generic force field as acetaldehyde ("1 hydrogens are missing (H)").
/// A free acetyl bonded to nothing (2YET) is its chemical component, and
/// `fix` gives it the component's hydrogens.
#[test]
fn acetyl_caps_away_from_their_chain_and_free_acetyls() {
    let capped = builder(ccd(&["ACE"]), true)
        .prepare_pdb_str(include_str!("fixtures/prepare/7zbe_displaced_acetyl.pdb"))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(residue_names(&capped)[..2], ["ACE", "MET"]);
    assert!(has_bond_between(&capped, "A/ACE401/C", "A/MET1/N"));
    assert!(
        !capped
            .report()
            .warnings
            .iter()
            .any(|w| matches!(w, BuildWarning::SmallMoleculeParameterized(_)))
    );
    assert!((capped.report().solute_charge - capped.report().solute_charge.round()).abs() < 1e-6);
    // A C-terminal amide deposited after a TER with its record (6Q85): `fix`
    // gave the Tyr an OXT, as for a chain end, and preparation, which took
    // the NH2 for its cap, refused "heavy atom OXT is not present in
    // template TYR".
    let amide = builder(ComponentLibrary::new(), true)
        .prepare_pdb_str(include_str!(
            "fixtures/prepare/6q85_amide_cap_after_ter.pdb"
        ))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(amide.atom_count(), 99);
    assert!(has_bond_between(&amide, "E/TYR13/C", "E/NHE202/N"));
    let free = builder(ccd(&["ACE"]), true)
        .prepare_pdb_str(include_str!("fixtures/prepare/2yet_free_acetyl.pdb"))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(free.atom_count(), 7);
    assert!(free.report().warnings.iter().any(|w| matches!(w,
        BuildWarning::SmallMoleculeParameterized(m) if m.contains("ACE"))));
}

/// A chain end deposited without OXT gets one opposite its O, not on it: the
/// template's carboxylate is turned about CA-C, and superposing it put OXT
/// 0.1-0.95 A from O (A/ALA/129 of 7P5B's cut-out at 0.10 A).
#[test]
fn a_rebuilt_terminal_oxygen_lies_opposite_the_carbonyl_oxygen() {
    let pdb: String = include_str!("fixtures/crambin.pdb")
        .lines()
        .filter(|line| !(line.starts_with("ATOM") && line[12..16].trim() == "OXT"))
        .map(|line| format!("{line}\n"))
        .collect();
    let prepared = builder(ComponentLibrary::new(), false)
        .prepare_pdb_str(&pdb)
        .unwrap();
    // OXT is the last atom of the chain's last residue, and only there
    let atoms = prepared.atoms();
    let last = atoms.iter().rposition(|a| a.name() == "OXT").unwrap();
    let find = |name: &str| {
        let index = atoms[..=last].iter().rposition(|a| a.name() == name);
        atoms[index.unwrap()].position()
    };
    let distance = |a: glysys::Vec3, b: glysys::Vec3| {
        ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
    };
    let (alpha, carbon, oxygen, oxt) = (find("CA"), find("C"), find("O"), find("OXT"));
    assert!((distance(carbon, oxt) - 1.25).abs() < 1e-9);
    assert!((2.0..2.4).contains(&distance(oxygen, oxt)));
    assert!((2.2..2.6).contains(&distance(alpha, oxt)));
}

/// An NME cap is prepared whether its methyl carbon is called C (wwPDB, Amber)
/// or CH3 (CHARMM): the code renamed C to CH3, which Amber's template lacks.
#[test]
fn an_nme_cap_is_prepared_under_either_name_of_its_methyl_carbon() {
    let wwpdb = include_str!("fixtures/prepare/ace_ala_nme.pdb");
    for pdb in [wwpdb.to_string(), wwpdb.replace(" C   NME", " CH3 NME")] {
        for repair in [false, true] {
            let prepared = builder(ComponentLibrary::new(), repair)
                .prepare_pdb_str(&pdb)
                .unwrap_or_else(|error| panic!("repair {repair}: {error}"));
            assert_eq!(prepared.atoms().len(), 22);
            assert!(prepared.report().solute_charge.abs() < 1.0e-6);
            assert!(has_bond_between(&prepared, "A/ALA2/C", "A/NME3/N"));
        }
    }
}
