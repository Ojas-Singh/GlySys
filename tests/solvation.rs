//! Solvated boxes as written: no clash by the minimum image, the template's
//! water density, ions apart from the solute and each other across the faces,
//! salt counted from the water left, and TIP3P in the Amber files as tleap
//! writes it.

use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};

const DIPEPTIDE: &str = include_str!("fixtures/dipeptide.pdb");
const BRANCHED_GLYCAN: &str = include_str!("fixtures/glycam_web_branched_n_glycan.pdb");
const SULFATED_GAG: &str = include_str!("fixtures/sulfated_gag_with_cap.pdb");

fn prepare(pdb: &str, options: BuildOptions) -> glysys::Result<ParameterizedSystem> {
    SystemBuilder::new(options)?.prepare_pdb_str(pdb)
}

fn padded(padding_angstrom: f64) -> BuildOptions {
    BuildOptions {
        padding_angstrom,
        ..BuildOptions::default()
    }
}

/// Minimum-image displacement along one axis, and whether it crosses a face.
fn image(delta: f64, length: f64) -> (f64, bool) {
    let shift = (delta / length).round();
    (delta - shift * length, shift != 0.0)
}

/// Every pair of atoms closer than `limit` by the minimum image, in two
/// molecules or in one molecule and its periodic image. Pairs of solute atoms
/// in the same image are the input's own geometry and are left out.
fn contacts(system: &ParameterizedSystem, limit: f64) -> Vec<(f64, usize, usize)> {
    let atoms = system.atoms();
    let residues = system.residues();
    let lengths = system.box_angstrom();
    let solute = system.solute_atom_count();
    let molecule = atoms
        .iter()
        .map(|atom| residues[atom.residue_index()].component())
        .collect::<Vec<_>>();
    let mut result = Vec::new();
    for i in 0..atoms.len() {
        let p = atoms[i].position();
        for j in i + 1..atoms.len() {
            let q = atoms[j].position();
            let (dx, sx) = image(p.x - q.x, lengths[0]);
            let (dy, sy) = image(p.y - q.y, lengths[1]);
            let (dz, sz) = image(p.z - q.z, lengths[2]);
            let distance2 = dx * dx + dy * dy + dz * dz;
            if distance2 >= limit * limit {
                continue;
            }
            let through_image = sx || sy || sz;
            if !through_image && (molecule[i] == molecule[j] || (i < solute && j < solute)) {
                continue;
            }
            result.push((distance2.sqrt(), i, j));
        }
    }
    result
}

fn heavy(system: &ParameterizedSystem, pairs: &[(f64, usize, usize)]) -> Vec<(f64, usize, usize)> {
    pairs
        .iter()
        .copied()
        .filter(|&(_, i, j)| system.atoms()[i].element() != 1 && system.atoms()[j].element() != 1)
        .collect()
}

fn density_g_ml(system: &ParameterizedSystem) -> f64 {
    let mass = system.atoms().iter().map(|atom| atom.mass()).sum::<f64>();
    mass / system.box_angstrom().iter().product::<f64>() * 1.660_539_066_60
}

#[test]
fn solvated_boxes_have_no_clash_by_the_minimum_image() {
    // Waters were tiled and cut at the faces without looking at their periodic
    // images: these boxes had 14 to 97 contacts under 1.6 Å (closest 0.25 Å).
    for (pdb, padding) in [
        (DIPEPTIDE, 8.0),
        (DIPEPTIDE, 9.0),
        (DIPEPTIDE, 10.0),
        (DIPEPTIDE, 12.0),
        (BRANCHED_GLYCAN, 8.0),
    ] {
        let system = prepare(pdb, padded(padding)).unwrap();
        let close = contacts(&system, 1.6);
        assert!(
            close.is_empty(),
            "padding {padding}: {} contacts under 1.6 Å, {close:?}",
            close.len()
        );
        let heavy_close = heavy(&system, &contacts(&system, 2.4));
        assert!(heavy_close.is_empty(), "padding {padding}: {heavy_close:?}");
    }
}

#[test]
fn the_manifest_reports_the_closest_contacts_and_the_density() {
    let system = prepare(BRANCHED_GLYCAN, padded(9.0)).unwrap();
    let report = system.report();
    let all = contacts(&system, 3.0);
    let closest = all
        .iter()
        .copied()
        .fold(f64::INFINITY, |best, (d, _, _)| best.min(d));
    let closest_heavy = heavy(&system, &all)
        .iter()
        .fold(f64::INFINITY, |best, &(d, _, _)| best.min(d));
    let contact = report.closest_contact.as_ref().unwrap();
    let heavy_contact = report.closest_heavy_atom_contact.as_ref().unwrap();
    assert!((contact.distance_angstrom - closest).abs() < 1e-9);
    assert!((heavy_contact.distance_angstrom - closest_heavy).abs() < 1e-9);
    assert!(
        closest >= 1.6 && closest_heavy >= 2.4,
        "{closest} {closest_heavy}"
    );
    assert!((report.density_g_ml.unwrap() - density_g_ml(&system)).abs() < 1e-12);
    let manifest: serde_json::Value =
        serde_json::from_str(&system.bundle_strings().unwrap()["manifest.json"]).unwrap();
    assert!(manifest["closest_heavy_atom_contact"]["atoms"][1].is_string());
    assert!(manifest["density_g_ml"].as_f64().unwrap() > 0.9);
    // a dry system has no box, and the manifest says nothing about one
    let dry = prepare(
        DIPEPTIDE,
        BuildOptions {
            add_water: false,
            add_ions: false,
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert!(dry.report().density_g_ml.is_none() && dry.report().closest_contact.is_none());
    let manifest = &dry.bundle_strings().unwrap()["manifest.json"];
    assert!(!manifest.contains("density_g_ml") && !manifest.contains("closest_contact"));
    let solute = system.solute();
    assert!(solute.report().density_g_ml.is_none());
}

#[test]
fn solvated_boxes_start_at_the_template_density() {
    // The tiling left an empty slab under each low face and the seams were
    // not refilled: these boxes started at 0.915 to 0.935 g/mL. Amber's
    // TIP3P template box holds 0.976 g/mL.
    for padding in [8.0, 9.0, 10.0, 12.0] {
        let system = prepare(DIPEPTIDE, padded(padding)).unwrap();
        let density = density_g_ml(&system);
        assert!(
            density > 0.96 && density < 1.0,
            "padding {padding}: {density:.4} g/mL"
        );
    }
}

#[test]
fn prepare_refuses_a_solute_that_reaches_its_own_image() {
    // At 0.2 Å padding the dipeptide's oxygens are 1.8 Å from their images.
    let error = prepare(DIPEPTIDE, padded(0.2))
        .err()
        .map(|error| error.to_string());
    assert!(
        error
            .as_deref()
            .is_some_and(|message| message.contains("clash") && message.contains("padding")),
        "{error:?}"
    );
}

#[test]
fn ions_keep_their_distance_across_the_faces_of_the_box() {
    // The distance from a water to the solute was taken within the box, not
    // by the minimum image: at 3 Å padding an ion went 4.1 Å from the image
    // of the solute (5.2 Å from the solute itself) for these seeds.
    for seed in [0, 4, 7] {
        let options = BuildOptions {
            padding_angstrom: 3.0,
            salt_molar: 0.5,
            seed,
            ..BuildOptions::default()
        };
        let system = prepare(SULFATED_GAG, options).unwrap();
        let atoms = system.atoms();
        let lengths = system.box_angstrom();
        let solute = system.solute_atom_count();
        let ions = (solute..atoms.len())
            .filter(|&atom| system.residues()[atoms[atom].residue_index()].name() != "WAT")
            .collect::<Vec<_>>();
        assert_eq!(
            ions.len(),
            system.report().sodium_ions + system.report().chloride_ions
        );
        let distance = |i: usize, j: usize| {
            let (p, q) = (atoms[i].position(), atoms[j].position());
            (image(p.x - q.x, lengths[0]).0.powi(2)
                + image(p.y - q.y, lengths[1]).0.powi(2)
                + image(p.z - q.z, lengths[2]).0.powi(2))
            .sqrt()
        };
        for (k, &ion) in ions.iter().enumerate() {
            let to_solute = (0..solute)
                .map(|atom| distance(ion, atom))
                .fold(f64::INFINITY, f64::min);
            assert!(
                to_solute >= 5.0,
                "seed {seed}: ion {ion} {to_solute:.2} Å from the solute"
            );
            for &other in &ions[..k] {
                assert!(
                    distance(ion, other) >= 5.0,
                    "seed {seed}: ions {ion} {other}"
                );
            }
        }
    }
}

#[test]
fn salt_is_counted_from_the_water_left_after_the_ions() {
    // N0 = c × waters / 55.34 M with the waters the box holds once the ions
    // have replaced some. At 0.79 M the dipeptide box got 11 pairs, counted
    // from the waters before the ions; the 720 waters left hold 10.
    let salt = 0.79;
    let system = prepare(
        DIPEPTIDE,
        BuildOptions {
            salt_molar: salt,
            ..BuildOptions::default()
        },
    )
    .unwrap();
    let report = system.report();
    let pairs = (salt * report.waters as f64 / 55.34).round() as usize;
    assert_eq!((report.sodium_ions, report.chloride_ions), (pairs, pairs));
}

#[test]
fn the_seed_moves_the_ions_and_not_the_water() {
    let options = |seed| BuildOptions {
        seed,
        ..padded(10.0)
    };
    let first = prepare(BRANCHED_GLYCAN, options(3)).unwrap();
    let again = prepare(BRANCHED_GLYCAN, options(3)).unwrap();
    assert_eq!(
        first.bundle_strings().unwrap(),
        again.bundle_strings().unwrap()
    );
    let other = prepare(BRANCHED_GLYCAN, options(4)).unwrap();
    let ion_sites = |system: &ParameterizedSystem| {
        system.atoms()[system.solute_atom_count()..]
            .iter()
            .filter(|atom| system.residues()[atom.residue_index()].name() != "WAT")
            .map(|atom| format!("{:?}", atom.position()))
            .collect::<Vec<_>>()
    };
    let water_and_ion_sites = |system: &ParameterizedSystem| {
        system.atoms()[system.solute_atom_count()..]
            .iter()
            .filter(|atom| atom.element() != 1)
            .map(|atom| format!("{:?}", atom.position()))
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_ne!(ion_sites(&first), ion_sites(&other));
    assert_eq!(water_and_ion_sites(&first), water_and_ion_sites(&other));
}
