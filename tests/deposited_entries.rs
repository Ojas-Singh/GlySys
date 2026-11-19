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
        add(labels, format!("{:.6} {:.6}", angle.force(), angle.radians()));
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
