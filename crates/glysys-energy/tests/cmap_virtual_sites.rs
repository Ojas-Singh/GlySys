//! CMAP terms (ff19SB) and virtual sites (OPC water) in the CPU reference
//! evaluators: the analytic gradient is the derivative of the energy, with
//! the extra point following its water.
use glysys::{
    BuildOptions, ParameterizedSystem, ProteinForceField, SystemBuilder, Vec3, WaterModel,
};
use glysys_energy::pbc::{BoxVectors, PbcForceField, PbcNeighborList, ReactionField};
use glysys_energy::pme::{PmeEngine, PmeParameters};
use glysys_energy::{EnergyEvaluator, EnergyOptions};

fn crambin(water: bool) -> ParameterizedSystem {
    SystemBuilder::new(BuildOptions {
        protein_force_field: ProteinForceField::Ff19sb,
        water_model: WaterModel::Opc,
        add_water: water,
        add_ions: water,
        padding_angstrom: 6.0,
        ..Default::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("../../../tests/fixtures/crambin.pdb"))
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

fn component(vector: Vec3, axis: usize) -> f64 {
    [vector.x, vector.y, vector.z][axis]
}

#[test]
fn cmap_gradient_is_the_derivative_of_the_cmap_energy() {
    let system = crambin(false);
    assert_eq!(system.cmaps().len(), 44);
    let options = EnergyOptions {
        obc2: None,
        ..EnergyOptions::default()
    };
    let evaluator = EnergyEvaluator::new(&system, options).unwrap();
    let coordinates = system.coordinates();
    let energy = evaluator.components(&coordinates).unwrap();
    assert!(energy.cmap.abs() > 1.0, "{}", energy.cmap);
    // only the CMAP (torsion weight) and nothing else
    let gradient = evaluator
        .weighted_gradient(&coordinates, [0., 0., 1., 0., 0., 0., 0., 0., 0.])
        .unwrap();
    let cmap_energy = |coordinates: &[Vec3]| {
        let components = evaluator.components(coordinates).unwrap();
        components.cmap + components.proper_torsions
    };
    let step = 1e-5;
    for cmap in &system.cmaps()[..6] {
        for atom in cmap.atoms() {
            for axis in 0..3 {
                let numeric = (cmap_energy(&moved(&coordinates, atom, axis, step))
                    - cmap_energy(&moved(&coordinates, atom, axis, -step)))
                    / (2.0 * step);
                let analytic = component(gradient[atom], axis);
                assert!(
                    (numeric - analytic).abs() < 1e-5 * (1.0 + analytic.abs()),
                    "atom {atom} axis {axis}: {numeric} vs {analytic}"
                );
            }
        }
    }
}

#[test]
fn opc_box_gradient_includes_the_extra_points() {
    let system = crambin(true);
    assert!(!system.virtual_sites().is_empty());
    let box_vec = BoxVectors::from_system(&system).unwrap();
    let cutoff = 8.0;
    let field = PbcForceField::new(&system, vec![]).unwrap();
    let parameters = PmeParameters::for_box(&box_vec, cutoff, 1e-5, 1.0, 5).unwrap();
    let coordinates = system.coordinates();
    let wrapped: Vec<Vec3> = coordinates.iter().map(|p| box_vec.wrap(*p)).collect();
    // a skin so that the pair list holds through the small displacements
    let pairs = PbcNeighborList::build(&wrapped, &box_vec, cutoff, 2.0)
        .unwrap()
        .pairs;
    let pme_energy = |coordinates: &[Vec3]| {
        let mut engine = PmeEngine::new(&system, parameters).unwrap();
        field
            .evaluate_pme(&mut engine, coordinates, &box_vec, &pairs, cutoff)
            .unwrap()
    };
    let reference = pme_energy(&coordinates);
    assert!(reference.components.cmap != 0.0);
    // the extra point carries no force of its own
    for site in system.virtual_sites() {
        let g = reference.gradients[site.site()];
        assert_eq!((g.x, g.y, g.z), (0.0, 0.0, 0.0));
    }
    let site = system.virtual_sites()[7];
    let [oxygen, hydrogen, _] = site.atoms();
    let cmap_atom = system.cmaps()[3].atoms()[2];
    let step = 1e-5;
    for atom in [oxygen, hydrogen, cmap_atom] {
        for axis in 0..3 {
            let numeric = (pme_energy(&moved(&coordinates, atom, axis, step))
                .components
                .total()
                - pme_energy(&moved(&coordinates, atom, axis, -step))
                    .components
                    .total())
                / (2.0 * step);
            let analytic = component(reference.gradients[atom], axis);
            assert!(
                (numeric - analytic).abs() < 2e-4 * (1.0 + analytic.abs()),
                "atom {atom} axis {axis}: {numeric} vs {analytic}"
            );
        }
    }
    // reaction field: the same placement and spreading
    let backend = ReactionField::new(cutoff, 78.5).unwrap();
    let rf = |coordinates: &[Vec3]| {
        field
            .evaluate(coordinates, &box_vec, &pairs, &backend, cutoff)
            .unwrap()
    };
    let reference = rf(&coordinates);
    for axis in 0..3 {
        let numeric = (rf(&moved(&coordinates, oxygen, axis, step))
            .components
            .total()
            - rf(&moved(&coordinates, oxygen, axis, -step))
                .components
                .total())
            / (2.0 * step);
        let analytic = component(reference.gradients[oxygen], axis);
        assert!(
            (numeric - analytic).abs() < 2e-4 * (1.0 + analytic.abs()),
            "axis {axis}: {numeric} vs {analytic}"
        );
    }
}

#[test]
fn the_fused_traversal_and_a_subsystem_keep_the_cmap_terms() {
    let system = crambin(false);
    let options = EnergyOptions {
        obc2: None,
        ..EnergyOptions::default()
    };
    let coordinates = system.coordinates();
    let evaluator = EnergyEvaluator::new(&system, options.clone()).unwrap();
    let separate = evaluator.energy_and_gradient(&coordinates).unwrap();
    let zero = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    let mut fused = vec![zero; coordinates.len()];
    let energy = evaluator
        .total_and_gradient_into(&coordinates, &mut fused)
        .unwrap();
    assert!((energy - separate.components.total()).abs() < 1e-9);
    for (a, b) in fused.iter().zip(separate.gradients.as_ref().unwrap()) {
        for axis in 0..3 {
            assert!((component(*a, axis) - component(*b, axis)).abs() < 1e-9);
        }
    }
    // the whole solute as a subsystem is the solute
    let all: Vec<usize> = (0..coordinates.len()).collect();
    let copy = system.subsystem(&all).unwrap();
    assert_eq!(copy.cmaps().len(), system.cmaps().len());
    let copied = EnergyEvaluator::new(&copy, options)
        .unwrap()
        .components(&coordinates)
        .unwrap();
    assert_eq!(copied.cmap, separate.components.cmap);
    // and one without its first ten residues keeps only the CMAP terms inside it
    let first = system.cmaps()[10].atoms()[0];
    let part: Vec<usize> = (first..coordinates.len()).collect();
    let cut = system.subsystem(&part).unwrap();
    let inside = system
        .cmaps()
        .iter()
        .filter(|cmap| cmap.atoms().iter().all(|&atom| atom >= first))
        .count();
    assert_eq!(cut.cmaps().len(), inside);
    assert!(inside < system.cmaps().len());
}
