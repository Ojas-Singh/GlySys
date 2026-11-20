use glysys::{
    BuildError, BuildOptions, BuildWarning, ResidueAnnotation, ResidueId, SystemBuilder,
    read_pdb_str, write_pdb_string,
};

const DIPEPTIDE: &str = include_str!("fixtures/dipeptide.pdb");
const GLYCAN: &str = include_str!("fixtures/glycan.pdb");
const DIPEPTIDE_TLEAP_PRMTOP: &str = include_str!("fixtures/dipeptide.prmtop");
/// A structure of the GMML2 reference set. That set is not in the repository
/// (`reference/` is ignored), so it is read when the test runs, not when it
/// is compiled.
const SULFATED_GAG_PATH: &str = "reference/gmml2/tests/correct_outputs/028/00036.pdb";
const SULFATED_GAG_WITH_CAP: &str = include_str!("fixtures/sulfated_gag_with_cap.pdb");

#[test]
fn prepares_deterministic_solvated_protein_bundle() {
    let options = BuildOptions {
        salt_molar: 0.0,
        ..BuildOptions::default()
    };
    let first = SystemBuilder::new(options.clone())
        .unwrap()
        .prepare_pdb_str(DIPEPTIDE)
        .unwrap();
    let second = SystemBuilder::new(options)
        .unwrap()
        .prepare_pdb_str(DIPEPTIDE)
        .unwrap();
    assert_eq!(first.report().solute_atoms, 20);
    assert!(first.report().waters > 500);
    assert_eq!(first.report().sodium_ions, 0);
    assert_eq!(first.report().chloride_ions, 0);
    assert_eq!(first.report().total_atoms, second.report().total_atoms);
    assert_eq!(first.report().box_angstrom, second.report().box_angstrom);

    let directory = tempfile::tempdir().unwrap();
    first.write_bundle(directory.path()).unwrap();
    for name in [
        "system.pdb",
        "system.prmtop",
        "system.inpcrd",
        "system.top",
        "system.gro",
        "manifest.json",
    ] {
        assert!(directory.path().join(name).is_file(), "{name}");
    }
    assert!(
        std::fs::read_to_string(directory.path().join("system.pdb"))
            .unwrap()
            .contains("END")
    );
    let topology = std::fs::read_to_string(directory.path().join("system.top")).unwrap();
    assert!(topology.contains("[ atomtypes ]"));
    assert!(topology.contains("[ settles ]"));
    assert!(!topology.contains("#include"));
    let prmtop = std::fs::read_to_string(directory.path().join("system.prmtop")).unwrap();
    assert!(prmtop.contains("%FLAG POINTERS"));
    assert!(prmtop.contains("%FLAG BOX_DIMENSIONS"));
    let native_charge = numeric_flag(&prmtop, "CHARGE");
    let tleap_charge = numeric_flag(DIPEPTIDE_TLEAP_PRMTOP, "CHARGE");
    assert_eq!(tleap_charge.len(), 20);
    for (native, reference) in native_charge[..20].iter().zip(tleap_charge) {
        assert!((native - reference).abs() < 1.0e-6);
    }
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(directory.path().join("manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["force_field_versions"]["protein"], "Amber ff14SB");
    assert_eq!(manifest["output_sha256"]["system.prmtop"], sha256(&prmtop));
    assert!(matches!(
        first.write_bundle(directory.path()),
        Err(BuildError::OutputExists(_))
    ));
    let coordinates =
        gro_coordinates(&std::fs::read_to_string(directory.path().join("system.gro")).unwrap());
    for axis in 0..3 {
        let minimum = coordinates[..first.report().solute_atoms]
            .iter()
            .map(|point| point[axis])
            .fold(f64::INFINITY, f64::min);
        let maximum = coordinates[..first.report().solute_atoms]
            .iter()
            .map(|point| point[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        let box_length = first.report().box_angstrom[axis] / 10.0;
        assert!((minimum - (box_length - maximum)).abs() < 0.002);
    }
}

#[test]
fn exposes_pdb_string_without_changing_bundle_output() {
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap();
    let bundle = system.bundle_strings().unwrap();

    assert_eq!(system.pdb_string(), bundle["system.pdb"]);
    assert!(system.pdb_string().ends_with("END\n"));
}

#[test]
fn recognizes_and_prepares_standalone_glycam_glycan() {
    let builder = SystemBuilder::new(BuildOptions {
        salt_molar: 0.0,
        ..BuildOptions::default()
    })
    .unwrap();
    let system = builder.prepare_pdb_str(GLYCAN).unwrap();
    assert_eq!(system.report().glycans.len(), 1);
    assert!(system.report().glycans[0].wurcs.starts_with("WURCS=2.0/"));
    assert_eq!(
        system.report().glycans[0].glycam.as_deref(),
        Some("DGlcpNAcb1-OH")
    );
    assert!(system.report().solute_charge.abs() < 1.0e-3);
}

#[test]
#[ignore = "needs the GMML2 reference set in reference/gmml2, which is not in the repository"]
fn prepares_connected_sulfated_gag_chain() {
    let sulfated_gag = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(SULFATED_GAG_PATH),
    )
    .expect("the GMML2 reference set");
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(&sulfated_gag)
    .unwrap();
    let report = system.report();
    assert_eq!(report.glycans.len(), 1);
    assert_eq!(report.glycans[0].residue_count, 7);
    assert!(
        report.glycans[0].glycam.as_deref().is_some_and(|value| {
            value.contains("GlcpNS[3S6S]") && value.contains("GlcpNS[6S]")
        })
    );
    assert_eq!(report.glycans[0].attachment_site, None);
    assert!(report.solute_charge < -11.0);
    assert!(report.solute_charge > -12.0);
}

#[test]
fn solvates_interleaved_sulfated_gag_components() {
    let system = SystemBuilder::new(BuildOptions {
        padding_angstrom: 8.0,
        salt_molar: 0.0,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(SULFATED_GAG_WITH_CAP)
    .unwrap();
    let report = system.report();
    assert_eq!(report.glycans.len(), 1);
    assert_eq!(report.glycans[0].residue_count, 5);
    assert!(report.waters > 0);
    assert_eq!(report.sodium_ions, 8);
    let bundle = system.bundle_strings().unwrap();
    assert!(bundle["system.prmtop"].contains("%FLAG ATOMS_PER_MOLECULE"));
    assert!(bundle["system.pdb"].contains("WAT"));
}

#[test]
fn preserves_supplied_glycan_hydrogen_coordinates() {
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(GLYCAN)
    .unwrap();
    assert!(
        system
            .report()
            .warnings
            .iter()
            .any(|warning| matches!(warning, BuildWarning::InputGlycanHydrogensPreserved(_)))
    );
    let directory = tempfile::tempdir().unwrap();
    system.write_bundle(directory.path()).unwrap();
    let gro = std::fs::read_to_string(directory.path().join("system.gro")).unwrap();
    let h1 = gro
        .lines()
        .skip(2)
        .find(|line| line.get(10..15).is_some_and(|name| name.trim() == "H1"))
        .unwrap();
    let coordinate = [
        h1[20..28].trim().parse::<f64>().unwrap(),
        h1[28..36].trim().parse::<f64>().unwrap(),
        h1[36..44].trim().parse::<f64>().unwrap(),
    ];
    let expected = [1.5828, 0.9286, -1.5045];
    for axis in 0..3 {
        assert!((coordinate[axis] - expected[axis]).abs() < 0.001);
    }
}

#[test]
fn builds_missing_glycan_hydrogens_without_heavy_atom_clashes() {
    let hydrogen_free = GLYCAN
        .lines()
        .filter(|line| {
            !(line.starts_with("ATOM  ") || line.starts_with("HETATM"))
                || (!matches!(line.get(76..78).map(str::trim), Some("H" | "D"))
                    && !line
                        .get(12..16)
                        .is_some_and(|name| matches!(name.trim().chars().next(), Some('H' | 'D'))))
        })
        .collect::<Vec<_>>()
        .join("\n");
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(&hydrogen_free)
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    system.write_bundle(directory.path()).unwrap();
    let records =
        gro_atom_records(&std::fs::read_to_string(directory.path().join("system.gro")).unwrap());
    let prmtop = std::fs::read_to_string(directory.path().join("system.prmtop")).unwrap();
    let h1 = records.iter().find(|(_, name, _)| name == "H1").unwrap().2;
    let c1 = records.iter().find(|(_, name, _)| name == "C1").unwrap().2;
    assert!((distance(h1, c1) - 1.09).abs() < 0.03);

    let atomic_numbers = numeric_flag(&prmtop, "ATOMIC_NUMBER");
    let mut bonded = vec![std::collections::BTreeSet::new(); records.len()];
    for flag in ["BONDS_INC_HYDROGEN", "BONDS_WITHOUT_HYDROGEN"] {
        for bond in numeric_flag(&prmtop, flag).chunks_exact(3) {
            let first = bond[0] as usize / 3;
            let second = bond[1] as usize / 3;
            bonded[first].insert(second);
            bonded[second].insert(first);
        }
    }
    for (hydrogen, atomic_number) in atomic_numbers.iter().enumerate() {
        if *atomic_number != 1.0 {
            continue;
        }
        let parent = *bonded[hydrogen].iter().next().unwrap();
        let bond_length = distance(records[hydrogen].2, records[parent].2);
        assert!((0.94..=1.12).contains(&bond_length));
        for (other, other_atomic_number) in atomic_numbers.iter().enumerate() {
            if *other_atomic_number == 1.0 || other == parent || bonded[hydrogen].contains(&other) {
                continue;
            }
            assert!(
                distance(records[hydrogen].2, records[other].2) > 1.35,
                "generated {} clashes with {}",
                records[hydrogen].1,
                records[other].1
            );
        }
    }
}

#[test]
fn ignores_free_form_pdb_metadata_during_glycan_analysis() {
    let input = format!(
        "REMARK| free-form text that is not a numeric PDB field\nREMARK    generated fixture\n{GLYCAN}"
    );
    let system = SystemBuilder::new(BuildOptions {
        salt_molar: 0.0,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(&input)
    .unwrap();
    assert_eq!(system.report().glycans.len(), 1);
}

/// Ions are spread through the water of a box around a charged glycan: none on
/// the glycan's surface, none crowded against another, as salt is in solution.
#[test]
fn spreads_ions_through_the_solvent_of_a_charged_glycan() {
    let system = SystemBuilder::new(BuildOptions {
        padding_angstrom: 12.0,
        salt_molar: 0.3,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(SULFATED_GAG_WITH_CAP)
    .unwrap();
    let report = system.report();
    assert_eq!(report.sodium_ions, report.chloride_ions + 8);
    assert!(
        report.chloride_ions >= 4,
        "{} chloride",
        report.chloride_ions
    );
    let box_lengths = report.box_angstrom;
    let bundle = system.bundle_strings().unwrap();
    let (mut solute, mut ions) = (Vec::new(), Vec::new());
    for line in bundle["system.pdb"].lines() {
        if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
            continue;
        }
        let at: [f64; 3] =
            [30..38, 38..46, 46..54].map(|range| line[range].trim().parse().unwrap());
        match line[17..21].trim() {
            "WAT" => {}
            "NA" | "CL" => ions.push(at),
            _ => solute.push(at),
        }
    }
    assert_eq!(ions.len(), report.sodium_ions + report.chloride_ions);
    let image = |a: [f64; 3], b: [f64; 3]| {
        (0..3)
            .map(|axis| {
                let delta = a[axis] - b[axis];
                (delta - box_lengths[axis] * (delta / box_lengths[axis]).round()).powi(2)
            })
            .sum::<f64>()
            .sqrt()
    };
    let mut nearest_ion_sum = 0.0;
    for (index, ion) in ions.iter().enumerate() {
        let to_solute = solute
            .iter()
            .map(|atom| image(*ion, *atom))
            .fold(f64::INFINITY, f64::min);
        assert!(
            to_solute >= 4.9,
            "ion {index} is {to_solute:.2} A from the glycan"
        );
        let to_ion = ions
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != index)
            .map(|(_, other)| image(*ion, *other))
            .fold(f64::INFINITY, f64::min);
        assert!(
            to_ion >= 4.9,
            "ion {index} is {to_ion:.2} A from another ion"
        );
        nearest_ion_sum += to_ion;
    }
    // a cluster of ions 5 A apart would give about 5 A here
    let mean_nearest = nearest_ion_sum / ions.len() as f64;
    assert!(
        mean_nearest > 6.5,
        "mean nearest ion at {mean_nearest:.1} A"
    );
}

#[test]
fn adds_neutral_salt_pairs() {
    let system = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(DIPEPTIDE)
        .unwrap();
    assert!(system.report().sodium_ions > 0);
    assert_eq!(system.report().sodium_ions, system.report().chloride_ions);
    assert!(system.report().total_charge.abs() < 1.0e-3);
}

#[test]
fn supports_water_without_ions_and_fully_dry_outputs() {
    let water_only = SystemBuilder::new(BuildOptions {
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap();
    assert!(water_only.report().waters > 0);
    assert_eq!(water_only.report().sodium_ions, 0);
    assert_eq!(water_only.report().chloride_ions, 0);

    let dry = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap();
    assert_eq!(dry.report().total_atoms, dry.report().solute_atoms);
    assert_eq!(dry.report().waters, 0);
    assert_eq!(dry.report().box_angstrom, [0.0; 3]);
    let directory = tempfile::tempdir().unwrap();
    dry.write_bundle(directory.path()).unwrap();
    let prmtop = std::fs::read_to_string(directory.path().join("system.prmtop")).unwrap();
    assert!(!prmtop.contains("%FLAG BOX_DIMENSIONS"));
    let gro = std::fs::read_to_string(directory.path().join("system.gro")).unwrap();
    let records = gro_atom_records(&gro);
    let previous_carbonyl = records
        .iter()
        .find(|(residue, name, _)| *residue == 1 && name == "C")
        .unwrap()
        .2;
    let nitrogen = records
        .iter()
        .find(|(residue, name, _)| *residue == 2 && name == "N")
        .unwrap()
        .2;
    let amide_hydrogen = records
        .iter()
        .find(|(residue, name, _)| *residue == 2 && name == "H")
        .unwrap()
        .2;
    assert!(distance(previous_carbonyl, amide_hydrogen) > 1.7);
    assert!((distance(nitrogen, amide_hydrogen) - 1.01).abs() < 0.02);
}

#[test]
fn solute_of_a_solvated_system_matches_a_dry_build() {
    let solvated = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(GLYCAN)
        .unwrap();
    let dry = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(GLYCAN)
    .unwrap();
    let solute = solvated.solute();
    assert!(solvated.atom_count() > solute.atom_count());
    assert_eq!(solute.atom_count(), dry.atom_count());
    assert_eq!(solute.residues().len(), dry.residues().len());
    assert_eq!(solute.bonds().len(), dry.bonds().len());
    assert_eq!(solute.angles().len(), dry.angles().len());
    assert_eq!(solute.dihedrals().len(), dry.dihedrals().len());
    assert_eq!(solute.one_four_pairs(), dry.one_four_pairs());
    assert_eq!(solute.box_angstrom(), [0.0; 3]);
    assert_eq!(solute.report().waters, 0);
    assert_eq!(solute.report().total_atoms, dry.report().total_atoms);
    for (a, b) in solute.atoms().iter().zip(dry.atoms()) {
        assert_eq!(a.name(), b.name());
        assert_eq!(a.atom_type(), b.atom_type());
        assert!((a.charge() - b.charge()).abs() < 1.0e-12);
    }
    // Solvation may translate the solute; internal geometry is unchanged.
    let shift = |system: &glysys::ParameterizedSystem, i: usize| {
        let (a, b) = (system.atoms()[0].position(), system.atoms()[i].position());
        [b.x - a.x, b.y - a.y, b.z - a.z]
    };
    for i in 1..dry.atom_count() {
        let (a, b) = (shift(&solute, i), shift(&dry, i));
        assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1.0e-6));
    }
}

#[test]
fn rejects_missing_heavy_atoms() {
    let incomplete = DIPEPTIDE.replace(
        "ATOM     19  O   GLY     2       7.395   6.219   0.000  1.00  0.00\n",
        "",
    );
    let error = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(&incomplete)
        .unwrap_err();
    assert!(matches!(error, BuildError::MissingHeavyAtoms { .. }));

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("incomplete.pdb");
    std::fs::write(&path, incomplete).unwrap();
    let report = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .inspect_pdb(path)
        .unwrap();
    assert_eq!(report.missing_heavy_atoms.len(), 1);
}

#[test]
fn reconstructs_missing_protein_sidechain_heavy_atoms() {
    // Keep a complete second residue so the first VAL uses the ordinary
    // N-terminal template rather than the ambiguous single-residue path.
    let incomplete_val = DIPEPTIDE.replace("ALA", "VAL").replace(
        "ATOM     20  OXT GLY     2       9.380   5.481  -0.000  1.00  0.00\n",
        "",
    );
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(&incomplete_val)
    .unwrap();
    assert!(
        system.report().warnings.iter().any(|warning| matches!(
        warning,
        BuildWarning::ProteinHeavyAtomsReconstructed(message)
            if message.contains("/VAL/1") && message.contains("CG1")
        )),
        "warnings: {:?}",
        system.report().warnings
    );
    assert!(system.report().warnings.iter().any(|warning| matches!(
        warning,
        BuildWarning::ProteinHeavyAtomsReconstructed(message)
            if message.contains("/GLY/2") && message.contains("OXT")
    )));
}

#[test]
fn normalizes_wwpdb_nag_atom_names_for_glycam() {
    let pdb = GLYCAN
        .replace("0YB", "NAG")
        .replace("C2N", "C7")
        .replace("O2N", "O7")
        .replace("CME", "C8");
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(&pdb)
    .unwrap();
    assert!(system.report().warnings.iter().any(|warning| matches!(
        warning,
        BuildWarning::GlycanNameNormalized(message)
            if message.contains("as GLYCAM 0YB") && message.contains("C7 -> C2N")
    )));
}

#[test]
fn validates_user_options() {
    let error = SystemBuilder::new(BuildOptions {
        padding_angstrom: 0.0,
        ..BuildOptions::default()
    })
    .unwrap_err();
    assert!(matches!(error, BuildError::InvalidOption(_)));
}

#[test]
fn loads_json_options() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("options.json");
    std::fs::write(&path, r#"{"padding_angstrom": 9.5, "salt_molar": 0.0}"#).unwrap();
    let options = BuildOptions::from_config_file(path).unwrap();
    assert_eq!(options.padding_angstrom, 9.5);
    assert_eq!(options.salt_molar, 0.0);
}

#[test]
fn parameterizes_an_in_memory_structure_and_preserves_metadata() {
    let options = BuildOptions {
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let mut structure = read_pdb_str(DIPEPTIDE, &options).unwrap();
    let residue = ResidueId {
        chain: String::new(),
        number: 1,
        insertion_code: None,
    };
    structure
        .metadata_mut()
        .residue_annotations
        .push(ResidueAnnotation {
            residue: residue.clone(),
            label: "consumer-owned".into(),
        });

    let mut system = SystemBuilder::new(options)
        .unwrap()
        .prepare_structure(&structure)
        .unwrap();
    assert_eq!(system.atom_count(), 20);
    assert_eq!(system.atoms().len(), 20);
    assert_eq!(system.metadata().residue_annotations[0].residue, residue);

    let mut coordinates = system.coordinates();
    coordinates[0].x += 0.25;
    system.set_coordinates(&coordinates).unwrap();
    structure.update_from_parameterized(&system).unwrap();
    assert_eq!(structure.atoms()[0].position, coordinates[0]);
    assert!(system.set_coordinates(&coordinates[..19]).is_err());

    let serialized = write_pdb_string(&structure);
    assert!(serialized.contains("ATOM"));
    assert!(serialized.ends_with("END\n"));
}

fn sha256(contents: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(contents.as_bytes()))
}

fn numeric_flag(contents: &str, name: &str) -> Vec<f64> {
    let marker = format!("%FLAG {name}");
    let mut lines = contents
        .lines()
        .skip_while(|line| line.trim_end() != marker)
        .skip(2);
    let mut values = Vec::new();
    for line in &mut lines {
        if line.starts_with("%FLAG") {
            break;
        }
        values.extend(
            line.split_whitespace()
                .map(|value| value.parse::<f64>().unwrap()),
        );
    }
    values
}

fn gro_coordinates(contents: &str) -> Vec<[f64; 3]> {
    let lines = contents.lines().collect::<Vec<_>>();
    let count: usize = lines[1].trim().parse().unwrap();
    lines[2..2 + count]
        .iter()
        .map(|line| {
            [
                line[20..28].trim().parse().unwrap(),
                line[28..36].trim().parse().unwrap(),
                line[36..44].trim().parse().unwrap(),
            ]
        })
        .collect()
}

fn gro_atom_records(contents: &str) -> Vec<(usize, String, [f64; 3])> {
    let lines = contents.lines().collect::<Vec<_>>();
    let count: usize = lines[1].trim().parse().unwrap();
    lines[2..2 + count]
        .iter()
        .map(|line| {
            (
                line[0..5].trim().parse().unwrap(),
                line[10..15].trim().to_string(),
                [
                    line[20..28].trim().parse::<f64>().unwrap() * 10.0,
                    line[28..36].trim().parse::<f64>().unwrap() * 10.0,
                    line[36..44].trim().parse::<f64>().unwrap() * 10.0,
                ],
            )
        })
        .collect()
}

fn distance(first: [f64; 3], second: [f64; 3]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(left, right)| (left - right).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn a_branched_glycam_web_glycan_is_reported_as_one_glycan() {
    // GLYCAM-Web writes sugars as ATOM records and names a residue linked at
    // two positions with a letter (UYB, VMA, VMB). The manifest has to list
    // the molecule once, whole, not as the pieces between its branch points.
    let options = BuildOptions {
        add_water: false,
        add_ions: false,
        ..Default::default()
    };
    let system = SystemBuilder::new(options)
        .unwrap()
        .prepare_pdb_str(include_str!("fixtures/glycam_web_branched_n_glycan.pdb"))
        .unwrap();
    let glycans = &system.report().glycans;
    assert_eq!(glycans.len(), 1, "{glycans:?}");
    assert_eq!(glycans[0].residue_count, 10);
    assert!(glycans[0].attachment_site.is_none());
    assert_eq!(
        glycans[0].wurcs,
        "WURCS=2.0/5,10,9/[a2122h-1b_1-5_2*NCC/3=O][a1122h-1b_1-5][a1122h-1a_1-5][a2122h-1a_1-5][a1221m-1a_1-5]/1-1-2-3-3-3-3-3-4-5/a4-b1_a6-j1_b4-c1_c3-d1_c6-e1_e3-f1_e6-g1_g2-h1_h3-i1"
    );
}

/// Values of a `%FLAG` section of a prmtop.
fn string_flag(prmtop: &str, name: &str) -> Vec<String> {
    let marker = format!("%FLAG {name}");
    prmtop
        .lines()
        .skip_while(|line| line.trim_end() != marker)
        .skip(2)
        .take_while(|line| !line.starts_with("%FLAG"))
        .flat_map(|line| line.split_whitespace().map(str::to_string))
        .collect()
}

#[test]
fn amber_water_is_written_as_tleap_writes_it() {
    // tleap's TIP3P: O-H, O-H and H-H bonds (HW-HW 553.0, 1.5136 Å) and no
    // H-O-H angle, so Amber's SHAKE and OpenMM's rigidWater/HBonds constrain
    // all three distances. The H-H bond was missing and OpenMM left the water
    // angle flexible (2 constraints per water, H-O-H 102.5 ± 3.0° after 1 ps).
    let system = SystemBuilder::new(BuildOptions {
        padding_angstrom: 8.0,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap();
    let files = system.bundle_strings().unwrap();
    let prmtop = &files["system.prmtop"];
    let labels = string_flag(prmtop, "RESIDUE_LABEL");
    let pointers = numeric_flag(prmtop, "RESIDUE_POINTER");
    let water_of = {
        let mut water_of = vec![None; system.atom_count()];
        for (index, label) in labels.iter().enumerate() {
            if label == "WAT" {
                let first = pointers[index] as usize - 1;
                water_of[first..first + 3].fill(Some(index));
            }
        }
        water_of
    };
    let waters = labels.iter().filter(|label| *label == "WAT").count();
    assert_eq!(waters, system.report().waters);
    let force = numeric_flag(prmtop, "BOND_FORCE_CONSTANT");
    let length = numeric_flag(prmtop, "BOND_EQUIL_VALUE");
    let mut water_bonds = std::collections::BTreeMap::<usize, Vec<(usize, usize, f64, f64)>>::new();
    for record in numeric_flag(prmtop, "BONDS_INC_HYDROGEN")
        .as_chunks::<3>()
        .0
    {
        let (i, j, kind) = (
            record[0] as usize / 3,
            record[1] as usize / 3,
            record[2] as usize - 1,
        );
        if let Some(water) = water_of[i] {
            assert_eq!(water_of[j], Some(water));
            water_bonds
                .entry(water)
                .or_default()
                .push((i, j, force[kind], length[kind]));
        }
    }
    assert_eq!(water_bonds.len(), waters);
    for bonds in water_bonds.values() {
        let oxygen = bonds.iter().map(|b| b.0.min(b.1)).min().unwrap();
        let mut found = bonds
            .iter()
            .map(|&(i, j, k, r)| (i.min(j) - oxygen, i.max(j) - oxygen, k, r))
            .collect::<Vec<_>>();
        found.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            found,
            [
                (0, 1, 553.0, 0.9572),
                (0, 2, 553.0, 0.9572),
                (1, 2, 553.0, 1.5136)
            ]
        );
    }
    for flag_name in ["ANGLES_INC_HYDROGEN", "ANGLES_WITHOUT_HYDROGEN"] {
        for record in numeric_flag(prmtop, flag_name).as_chunks::<4>().0 {
            let atoms = record[..3].iter().map(|&value| value as usize / 3);
            assert!(
                atoms.into_iter().any(|atom| water_of[atom].is_none()),
                "water angle in {flag_name}"
            );
        }
    }
    // exclusions as before: the oxygen excludes both hydrogens, H1 excludes H2
    let counts = numeric_flag(prmtop, "NUMBER_EXCLUDED_ATOMS");
    let excluded = numeric_flag(prmtop, "EXCLUDED_ATOMS_LIST");
    let mut offset = 0;
    for (atom, &count) in counts.iter().enumerate() {
        let list = &excluded[offset..offset + count as usize];
        offset += count as usize;
        if water_of[atom].is_some() {
            let first = (0..=atom)
                .rev()
                .find(|&a| a == 0 || water_of[a - 1] != water_of[atom])
                .unwrap();
            let expected: Vec<f64> = match atom - first {
                0 => vec![(first + 2) as f64, (first + 3) as f64],
                1 => vec![(first + 3) as f64],
                _ => vec![],
            };
            assert_eq!(list, expected.as_slice(), "atom {atom}");
        }
    }
    // GlySys' own model is unchanged: O-H bonds and the H-O-H angle its rigid
    // water is built from, no H-H term counted twice
    let water_atoms = |atoms: &[usize]| atoms.iter().all(|&atom| water_of[atom].is_some());
    assert_eq!(
        system
            .bonds()
            .iter()
            .filter(|b| water_atoms(&b.atoms()))
            .count(),
        2 * waters
    );
    assert_eq!(
        system
            .angles()
            .iter()
            .filter(|a| water_atoms(&a.atoms()))
            .count(),
        waters
    );
    // and GROMACS keeps SETTLE with the water's exclusions
    let topology = &files["system.top"];
    let settles = topology
        .split("[ settles ]")
        .nth(1)
        .unwrap()
        .split("[ exclusions ]")
        .next()
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with(';'))
        .count();
    assert_eq!(settles, waters);
}

#[test]
fn amber_topology_has_what_sander_reads() {
    // sander (AmberTools 24.8) stopped at "Flag TITLE not found in PARM file",
    // and with a title added crashed in rdparm reading the %FLAG line after
    // the empty HBOND_ACOEF section as data.
    let system = SystemBuilder::new(BuildOptions {
        padding_angstrom: 8.0,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap();
    let prmtop = &system.bundle_strings().unwrap()["system.prmtop"];
    let lines = prmtop.lines().collect::<Vec<_>>();
    assert!(lines[0].starts_with("%VERSION"));
    assert_eq!(&lines[1..4], ["%FLAG TITLE", "%FORMAT(20a4)", "GlySys"]);
    for (index, line) in lines.iter().enumerate() {
        if line.starts_with("%FLAG") {
            assert!(lines[index + 1].starts_with("%FORMAT"), "{line}");
            let record = lines.get(index + 2).copied().unwrap_or("%FLAG");
            assert!(!record.starts_with('%'), "{line} has no record");
        }
    }
    let radius_set = lines
        .iter()
        .position(|line| *line == "%FLAG RADIUS_SET")
        .unwrap();
    assert_eq!(
        &lines[radius_set + 1..radius_set + 3],
        ["%FORMAT(1a80)", "modified Bondi radii (mbondi2)"]
    );
}

/// Water and monatomic ions are removed from an input as existing solvent;
/// an input holding nothing else is refused instead of giving an empty
/// bundle ("Prepared 0 atoms").
#[test]
fn water_or_ions_alone_are_refused() {
    let one_water = "\
ATOM      1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O
ATOM      2  H1  HOH A   1       0.957   0.000   0.000  1.00  0.00           H
ATOM      3  H2  HOH A   1      -0.240   0.927   0.000  1.00  0.00           H
END
";
    let salt = "\
HETATM    1 NA    NA A   1       0.000   0.000   0.000  1.00  0.00          NA
HETATM    2 CL    CL A   2       6.000   0.000   0.000  1.00  0.00          CL
END
";
    for repair in [false, true] {
        for input in [one_water, salt] {
            let error = SystemBuilder::new(BuildOptions {
                padding_angstrom: 12.0,
                add_ions: false,
                repair,
                ..BuildOptions::default()
            })
            .unwrap()
            .prepare_pdb_str(input)
            .unwrap_err();
            assert!(
                error.to_string().contains("no solute to prepare"),
                "repair {repair}: {error}"
            );
        }
    }
}
