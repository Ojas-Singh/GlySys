//! ff19SB and the water models other than TIP3P: what each option puts in the
//! system and in the files, and that the defaults are left as they were.

use glysys::{BuildOptions, ParameterizedSystem, ProteinForceField, SystemBuilder, WaterModel};

const CRAMBIN: &str = include_str!("fixtures/crambin.pdb");
const DIPEPTIDE: &str = include_str!("fixtures/dipeptide.pdb");

fn prepare(pdb: &str, protein: ProteinForceField, water: WaterModel) -> ParameterizedSystem {
    SystemBuilder::new(BuildOptions {
        protein_force_field: protein,
        water_model: water,
        padding_angstrom: 8.0,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(pdb)
    .unwrap()
}

#[test]
fn ff19sb_gives_internal_residues_their_cmap_and_xc_alpha_carbons() {
    let system = prepare(CRAMBIN, ProteinForceField::Ff19sb, WaterModel::Opc);
    // 46 residues, the two termini without a neighbour on one side
    assert_eq!(system.cmaps().len(), 44);
    // crambin uses 11 of ff19SB's 16 grids (tleap writes the same 11)
    assert_eq!(system.cmap_grids().len(), 11);
    assert_eq!(system.cmap_grids()[0].title(), "Gly CMAP");
    for cmap in system.cmaps() {
        let names = cmap
            .atoms()
            .map(|atom| system.atoms()[atom].name().to_string());
        assert_eq!(names, ["C", "N", "CA", "C", "N"]);
        assert_eq!(system.atoms()[cmap.atoms()[2]].atom_type(), "XC");
    }
    let files = system.bundle_strings().unwrap();
    let prmtop = &files["system.prmtop"];
    for flag in [
        "CMAP_COUNT",
        "CMAP_RESOLUTION",
        "CMAP_PARAMETER_11",
        "CMAP_INDEX",
    ] {
        assert!(prmtop.contains(&format!("%FLAG {flag}\n")), "{flag}");
    }
    let top = &files["system.top"];
    assert!(top.contains("[ cmaptypes ]") && top.contains("[ cmap ]"));
    assert!(top.contains("C N XC_THR C N 1 24 24"));
    let manifest: serde_json::Value = serde_json::from_str(&files["manifest.json"]).unwrap();
    assert_eq!(manifest["options"]["protein_force_field"], "ff19sb");
    assert_eq!(manifest["force_field_versions"]["protein"], "Amber ff19SB");
    // the snapshot keeps the terms, as version 2, and reads back
    let snapshot = &files["system.snapshot.json"];
    assert!(snapshot.starts_with("{\"version\":2,"));
    let back = ParameterizedSystem::from_snapshot_json(snapshot).unwrap();
    assert_eq!(back.cmaps(), system.cmaps());
    assert_eq!(back.virtual_sites(), system.virtual_sites());
    assert!(system.export_only_reason().is_some());
}

#[test]
fn opc_waters_carry_their_extra_point_as_a_virtual_site() {
    let system = prepare(DIPEPTIDE, ProteinForceField::Ff14sb, WaterModel::Opc);
    let waters = system
        .residues()
        .iter()
        .filter(|residue| residue.name() == "WAT")
        .collect::<Vec<_>>();
    assert!(!waters.is_empty());
    assert_eq!(system.virtual_sites().len(), waters.len());
    for (water, site) in waters.iter().zip(system.virtual_sites()) {
        let first = water.atom_range().start;
        assert_eq!(water.atom_range().len(), 4);
        assert_eq!(site.site(), first + 3);
        assert_eq!(site.atoms(), [first, first + 1, first + 2]);
        let atom = &system.atoms()[site.site()];
        assert_eq!(
            (atom.name(), atom.atom_type(), atom.element()),
            ("EPW", "EP", 0)
        );
        assert_eq!(atom.mass(), 0.0);
        // the site lies 0.1594 A from the oxygen, as frcmod.opc says
        let o = system.atoms()[first].position();
        let p = atom.position();
        let distance = ((p.x - o.x).powi(2) + (p.y - o.y).powi(2) + (p.z - o.z).powi(2)).sqrt();
        assert!((distance - 0.15939833).abs() < 2e-3, "{distance}");
    }
    let charge: f64 = system.atoms().iter().map(|atom| atom.charge()).sum();
    assert!(charge.abs() < 1e-6);
    let files = system.bundle_strings().unwrap();
    let top = &files["system.top"];
    assert!(top.contains("[ virtual_sites3 ]"));
    assert!(top.contains(" 1 0.0872433130 0.1371205100"));
    // NUMEXTRA, the 31st pointer, counts the extra points
    let prmtop = &files["system.prmtop"];
    let pointers = prmtop
        .split("%FLAG POINTERS\n%FORMAT(10I8)\n")
        .nth(1)
        .unwrap()
        .split("%FLAG")
        .next()
        .unwrap()
        .split_whitespace()
        .map(|value| value.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(pointers[30], waters.len());
    let manifest: serde_json::Value = serde_json::from_str(&files["manifest.json"]).unwrap();
    assert_eq!(manifest["options"]["water_model"], "opc");
    assert!(manifest["options"].get("protein_force_field").is_none());
    assert_eq!(manifest["force_field_versions"]["water"], "Amber OPC");
    let density = manifest["density_g_ml"].as_f64().unwrap();
    assert!((0.94..1.0).contains(&density), "{density}");
}

#[test]
fn three_site_models_are_written_as_tleap_writes_them() {
    for (model, oh, hh, charge) in [
        (WaterModel::Opc3, 0.978882, 1.598507, -0.89517),
        (WaterModel::Spce, 1.0, 1.633, -0.8476),
    ] {
        let system = prepare(DIPEPTIDE, ProteinForceField::Ff14sb, model);
        assert!(system.virtual_sites().is_empty());
        let water = system
            .residues()
            .iter()
            .find(|residue| residue.name() == "WAT")
            .unwrap();
        let first = water.atom_range().start;
        assert_eq!(system.atoms()[first].charge(), charge);
        let length = |pair: [usize; 2]| {
            system
                .bonds()
                .iter()
                .find(|bond| bond.atoms() == pair)
                .map(|bond| bond.length())
        };
        assert_eq!(length([first, first + 1]), Some(oh));
        assert_eq!(length([first + 1, first + 2]), Some(hh));
        // no H-O-H angle: the water is held by its three bonds
        assert!(
            !system
                .angles()
                .iter()
                .any(|angle| angle.atoms()[1] == first)
        );
        assert!(system.export_only_reason().is_some(), "{model:?}");
    }
}

#[test]
fn the_ecc_is_refused_with_another_water_model() {
    let options = BuildOptions {
        ecc: true,
        water_model: WaterModel::Opc,
        ..BuildOptions::default()
    };
    assert!(SystemBuilder::new(options).is_err());
}

#[test]
fn defaults_name_neither_option() {
    let system = SystemBuilder::new(BuildOptions::default())
        .unwrap()
        .prepare_pdb_str(DIPEPTIDE)
        .unwrap();
    assert!(system.cmaps().is_empty() && system.virtual_sites().is_empty());
    assert!(system.export_only_reason().is_none());
    let files = system.bundle_strings().unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&files["manifest.json"]).unwrap();
    assert!(manifest["options"].get("protein_force_field").is_none());
    assert!(manifest["options"].get("water_model").is_none());
    assert_eq!(
        manifest["force_field_versions"]["source"],
        "AmberTools 23.6"
    );
    assert!(files["system.snapshot.json"].starts_with("{\"version\":1,"));
    assert!(!files["system.prmtop"].contains("CMAP"));
    assert!(!format!("{:?}", BuildOptions::default()).contains("water_model"));
}
