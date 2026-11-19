//! Hydrogen mass repartitioning at preparation: the mass rule and every
//! output that carries masses (prmtop, GROMACS topology, snapshot, manifest).
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder};

const DIPEPTIDE: &str = include_str!("fixtures/dipeptide.pdb");

fn prepare(factor: f64, water: bool) -> ParameterizedSystem {
    SystemBuilder::new(BuildOptions {
        padding_angstrom: 8.0,
        mass_repartition_factor: factor,
        mass_repartition_water: water,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap()
}

fn masses(system: &ParameterizedSystem) -> Vec<f64> {
    system.atoms().iter().map(|atom| atom.mass()).collect()
}

fn is_water(system: &ParameterizedSystem, atom: usize) -> bool {
    system.residues()[system.atoms()[atom].residue_index()].name() == "WAT"
}

/// Heavy atom each hydrogen is bonded to.
fn partners(system: &ParameterizedSystem) -> Vec<Option<usize>> {
    let mut partner = vec![None; system.atom_count()];
    for bond in system.bonds() {
        let [a, b] = bond.atoms();
        let (ea, eb) = (system.atoms()[a].element(), system.atoms()[b].element());
        if ea == 1 && eb != 1 {
            partner[a] = Some(b);
        }
        if eb == 1 && ea != 1 {
            partner[b] = Some(a);
        }
    }
    partner
}

fn flag(prmtop: &str, name: &str) -> Vec<f64> {
    let mut lines = prmtop
        .lines()
        .skip_while(|line| *line != format!("%FLAG {name}"));
    lines.next();
    lines
        .skip(1)
        .take_while(|line| !line.starts_with('%'))
        .flat_map(|line| line.split_whitespace())
        .map(|value| value.parse().unwrap())
        .collect()
}

fn topology_masses(top: &str) -> Vec<f64> {
    let mut in_atoms = false;
    let mut out = Vec::new();
    for line in top.lines() {
        let line = line.split(';').next().unwrap().trim();
        if line.starts_with('[') {
            in_atoms = line == "[ atoms ]";
            continue;
        }
        if in_atoms && !line.is_empty() {
            out.push(line.split_whitespace().nth(7).unwrap().parse().unwrap());
        }
    }
    out
}

#[test]
fn hydrogens_take_three_times_their_mass_from_their_heavy_atom() {
    let plain = prepare(1.0, false);
    let hmr = prepare(3.0, false);
    assert_eq!(plain.atom_count(), hmr.atom_count());
    let (before, after) = (masses(&plain), masses(&hmr));
    let total = |m: &[f64]| m.iter().sum::<f64>();
    assert!((total(&before) - total(&after)).abs() < 1e-9);

    let partner = partners(&plain);
    let mut taken = vec![0.0; plain.atom_count()];
    let mut hydrogens = 0;
    for (atom, properties) in plain.atoms().iter().enumerate() {
        if properties.element() != 1 {
            continue;
        }
        if is_water(&plain, atom) {
            assert_eq!(after[atom], before[atom], "water hydrogen {atom}");
            continue;
        }
        assert_eq!(before[atom], 1.008);
        assert!((after[atom] - 3.024).abs() < 1e-12);
        taken[partner[atom].unwrap()] += after[atom] - before[atom];
        hydrogens += 1;
    }
    for (atom, properties) in plain.atoms().iter().enumerate() {
        if properties.element() != 1 {
            assert!(
                (after[atom] - (before[atom] - taken[atom])).abs() < 1e-12,
                "heavy atom {atom}"
            );
        }
    }
    // a methyl carbon keeps 12.01 - 3 x 2.016 Da
    let lightest = after
        .iter()
        .zip(plain.atoms())
        .filter(|(_, atom)| atom.element() != 1)
        .map(|(mass, _)| *mass)
        .fold(f64::INFINITY, f64::min);
    assert!((lightest - 5.962).abs() < 1e-9);

    let record = hmr.report().mass_repartition.as_ref().unwrap();
    assert_eq!(record.hydrogens, hydrogens);
    assert_eq!(record.factor, 3.0);
    assert!(!record.water);
    assert!((record.hydrogen_mass_amu - 3.024).abs() < 1e-12);
    assert!((record.lightest_heavy_atom_amu - 5.962).abs() < 1e-9);
    assert!(plain.report().mass_repartition.is_none());
}

#[test]
fn every_output_carries_the_repartitioned_masses() {
    let plain = prepare(1.0, false);
    let hmr = prepare(3.0, false);
    let bundle = hmr.bundle_strings().unwrap();
    let plain_bundle = plain.bundle_strings().unwrap();
    // the prmtop prints 8 significant digits, the topology 6 decimals
    let close = |written: Vec<f64>, tolerance: f64| {
        written.len() == hmr.atom_count()
            && written
                .iter()
                .zip(masses(&hmr))
                .all(|(a, b)| (a - b).abs() <= tolerance)
    };
    assert!(close(flag(&bundle["system.prmtop"], "MASS"), 1e-7));
    assert!(close(topology_masses(&bundle["system.top"]), 1e-6));
    // only the masses differ from the standard preparation
    let without_masses = |prmtop: &str| {
        prmtop
            .split("%FLAG ")
            .filter(|section| !section.starts_with("MASS") && !section.starts_with("TITLE"))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        without_masses(&bundle["system.prmtop"]),
        without_masses(&plain_bundle["system.prmtop"])
    );
    assert_eq!(bundle["system.gro"], plain_bundle["system.gro"]);

    let manifest: serde_json::Value = serde_json::from_str(&bundle["manifest.json"]).unwrap();
    assert_eq!(manifest["options"]["mass_repartition_factor"], 3.0);
    let solute_hydrogens = hmr.atoms()[..hmr.solute_atom_count()]
        .iter()
        .filter(|atom| atom.element() == 1)
        .count();
    assert_eq!(manifest["mass_repartition"]["hydrogens"], solute_hydrogens);
    let plain_manifest: serde_json::Value =
        serde_json::from_str(&plain_bundle["manifest.json"]).unwrap();
    assert!(
        plain_manifest["options"]
            .get("mass_repartition_factor")
            .is_none()
    );
    assert!(plain_manifest.get("mass_repartition").is_none());

    let restored =
        ParameterizedSystem::from_snapshot_json(&bundle["system.snapshot.json"]).unwrap();
    assert_eq!(masses(&restored), masses(&hmr));
    assert_eq!(restored.report(), hmr.report());
    assert_eq!(restored.bundle_strings().unwrap(), bundle);

    // the dry solute keeps its masses and counts its own hydrogens
    let solute = hmr.solute();
    assert_eq!(masses(&solute), masses(&hmr)[..solute.atom_count()]);
    assert_eq!(
        solute.report().mass_repartition.as_ref().unwrap().hydrogens,
        hmr.report().mass_repartition.as_ref().unwrap().hydrogens
    );
}

#[test]
fn water_is_repartitioned_on_request_and_the_masses_follow_the_factor_alone() {
    let plain = prepare(1.0, false);
    let with_water = prepare(3.0, true);
    for (atom, mass) in masses(&with_water).iter().enumerate() {
        if !is_water(&with_water, atom) {
            continue;
        }
        let expected = if with_water.atoms()[atom].element() == 1 {
            3.024
        } else {
            16.0 - 2.0 * 2.016
        };
        assert!((mass - expected).abs() < 1e-12, "water atom {atom}: {mass}");
    }
    assert!(
        (masses(&with_water).iter().sum::<f64>() - masses(&plain).iter().sum::<f64>()).abs() < 1e-9
    );

    // repeating changes nothing; factor 1 restores the standard masses
    let mut system = prepare(3.0, false);
    let once = masses(&system);
    system.repartition_hydrogen_masses(3.0, false).unwrap();
    assert_eq!(masses(&system), once);
    system.repartition_hydrogen_masses(1.0, false).unwrap();
    for (a, b) in masses(&system).iter().zip(masses(&plain)) {
        assert!((a - b).abs() < 1e-12);
    }
    assert!(system.report().mass_repartition.is_none());
    assert_eq!(system.report().options.mass_repartition_factor, 1.0);
}

#[test]
fn unusable_factors_are_refused() {
    for factor in [0.5, f64::NAN, f64::INFINITY] {
        let options = BuildOptions {
            mass_repartition_factor: factor,
            ..BuildOptions::default()
        };
        assert!(SystemBuilder::new(options).is_err(), "factor {factor}");
    }
    // factor 4 would leave a methyl carbon at 2.94 Da, lighter than its
    // 4.032 Da hydrogens
    let error = SystemBuilder::new(BuildOptions {
        mass_repartition_factor: 4.0,
        ..BuildOptions::default()
    })
    .unwrap()
    .prepare_pdb_str(DIPEPTIDE)
    .unwrap_err()
    .to_string();
    assert!(error.contains("smaller factor"), "{error}");
}

#[test]
fn config_files_take_the_repartitioning_keys() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("options.toml");
    std::fs::write(
        &path,
        "mass_repartition_factor = 3.0\nmass_repartition_water = true\n",
    )
    .unwrap();
    let options = BuildOptions::from_config_file(&path).unwrap();
    assert_eq!(options.mass_repartition_factor, 3.0);
    assert!(options.mass_repartition_water);
    assert_eq!(
        BuildOptions::default().mass_repartition_factor,
        1.0,
        "off unless asked for"
    );
}
