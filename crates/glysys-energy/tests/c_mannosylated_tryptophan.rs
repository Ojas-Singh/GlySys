//! The CPU energy of a C-mannosylated tryptophan (TRC with ChA on CD1 - C1): the terms of the
//! link are those of the prmtop, and the analytic gradient is the derivative of the energy
//! at the atoms of the link.
use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder, Vec3};
use glysys_energy::{EnergyEvaluator, EnergyOptions};

/// ALA 7 - TRP 8 - THR 9 of PDB 3T5O with the C-linked alpha-D-mannose MAN 1008.
fn cutout() -> ParameterizedSystem {
    SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..Default::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!(
        "../../../tests/fixtures/cman/3t5o_ala7_trp8_thr9_man1008.pdb"
    ))
    .unwrap()
}

fn atom(system: &ParameterizedSystem, residue: &str, name: &str) -> usize {
    let residue = system
        .residues()
        .iter()
        .find(|candidate| candidate.name() == residue)
        .unwrap();
    residue
        .atom_range()
        .find(|&index| system.atoms()[index].name() == name)
        .unwrap()
}

fn moved(coordinates: &[Vec3], atom: usize, axis: usize, step: f64) -> Vec<Vec3> {
    let mut moved = coordinates.to_vec();
    match axis {
        0 => moved[atom].x += step,
        1 => moved[atom].y += step,
        _ => moved[atom].z += step,
    }
    moved
}

#[test]
fn the_energy_is_what_openmm_gives_the_prmtop() {
    // OpenMM 8.6.1, Reference platform, no cutoff, on GlySys' own prmtop and inpcrd of this
    // system (results/c-mannose/parity/awt_ff14/comparison.json, kcal/mol): bonds, angles,
    // proper and improper torsions, Lennard-Jones (nonbonded + 1-4) and electrostatics
    // (nonbonded + 1-4).
    let system = cutout();
    let evaluator = EnergyEvaluator::new(
        &system,
        EnergyOptions {
            obc2: None,
            ..EnergyOptions::default()
        },
    )
    .unwrap();
    let c = evaluator.components(&system.coordinates()).unwrap();
    for (name, actual, expected) in [
        ("bonds", c.bonds, 9.031713904624493),
        ("angles", c.angles, 18.546205012308956),
        ("proper torsions", c.proper_torsions, 36.839853858940096),
        (
            "improper torsions",
            c.improper_torsions,
            0.44366814976775304,
        ),
        (
            "van der Waals",
            c.van_der_waals,
            52.35283184817134 - 11.964403917620173,
        ),
        (
            "electrostatics",
            c.electrostatics,
            405.3547638644859 - 313.3714465107119,
        ),
    ] {
        assert!(
            (actual - expected).abs() < 2.0e-4 + 1.0e-6 * expected.abs(),
            "{name}: {actual} against OpenMM's {expected}"
        );
    }
}

#[test]
fn the_gradient_at_the_link_is_the_derivative_of_the_energy() {
    let system = cutout();
    let evaluator = EnergyEvaluator::new(
        &system,
        EnergyOptions {
            obc2: None,
            ..EnergyOptions::default()
        },
    )
    .unwrap();
    let coordinates = system.coordinates();
    let gradient = evaluator
        .energy_and_gradient(&coordinates)
        .unwrap()
        .gradients
        .unwrap();
    let energy = |coordinates: &[Vec3]| evaluator.components(coordinates).unwrap().total();
    let step = 1.0e-5;
    for (residue, name) in [
        ("TRC", "CD1"),
        ("TRC", "NE1"),
        ("TRC", "CG"),
        ("ChA", "C1"),
        ("ChA", "O5"),
        ("ChA", "H1"),
    ] {
        let index = atom(&system, residue, name);
        for (axis, analytic) in [gradient[index].x, gradient[index].y, gradient[index].z]
            .into_iter()
            .enumerate()
        {
            let numeric = (energy(&moved(&coordinates, index, axis, step))
                - energy(&moved(&coordinates, index, axis, -step)))
                / (2.0 * step);
            assert!(
                (numeric - analytic).abs() < 1.0e-5 * (1.0 + analytic.abs()),
                "{residue} {name} axis {axis}: {numeric} against {analytic}"
            );
        }
    }
}
