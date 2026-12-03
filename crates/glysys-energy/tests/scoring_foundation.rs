use glysys::{BuildOptions, SystemBuilder, Vec3};
use glysys_energy::{EnergyOptions, geometry::KinematicTree, scoring::*};
use std::sync::Arc;
fn scene() -> PreparedScene {
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..Default::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("../../../tests/fixtures/glycan.pdb"))
    .unwrap();
    PreparedScene::new(
        Arc::new(system),
        EnergyOptions::default(),
        Boundary::NonPeriodic,
    )
    .unwrap()
}
#[test]
fn topology_tree_preserves_rings_and_cartesian_chain_rule() {
    let scene = scene();
    let atom = |name: &str| {
        scene
            .system
            .atoms()
            .iter()
            .position(|a| a.name() == name)
            .unwrap()
    };
    assert!(KinematicTree::new(&scene.system, &[[atom("C1"), atom("C2")]]).is_err());
    let tree = KinematicTree::new(&scene.system, &[[atom("C5"), atom("C6")]]).unwrap();
    assert_eq!(tree.rigid_fragments.len(), 2);
    let mut pose = Pose::cartesian(1, scene.system.coordinates());
    pose.torsions = tree.updates(&[0.3]).unwrap();
    let eval = PreparedEvaluator::new(scene, ScoreModel::amber()).unwrap();
    let result = eval
        .evaluate(
            &PoseBatch {
                poses: vec![pose.clone()],
            },
            &EvaluationRequest {
                pose_derivatives: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut plus = pose.clone();
    let mut minus = pose;
    plus.torsions[0].radians += 1e-5;
    minus.torsions[0].radians -= 1e-5;
    let values = eval
        .evaluate(
            &PoseBatch {
                poses: vec![plus, minus],
            },
            &Default::default(),
        )
        .unwrap();
    let finite = (values[0].total - values[1].total) / 2e-5;
    let analytic = result[0].pose_derivatives.as_ref().unwrap().torsions[0];
    assert!(
        (finite - analytic).abs() < 1e-3,
        "torsion {finite} {analytic}"
    );
}
#[test]
fn rigid_pose_rotation_and_translation_derivatives() {
    let scene = scene();
    let mut pose = Pose::cartesian(2, scene.system.coordinates());
    pose.transformed_atoms = (3..8).collect();
    pose.transform.translation = Vec3 {
        x: 0.2,
        y: 0.1,
        z: 0.,
    };
    let eval = PreparedEvaluator::new(scene, ScoreModel::amber()).unwrap();
    let result = eval
        .evaluate(
            &PoseBatch {
                poses: vec![pose.clone()],
            },
            &EvaluationRequest {
                pose_derivatives: true,
                ..Default::default()
            },
        )
        .unwrap();
    let d = result[0].pose_derivatives.as_ref().unwrap();
    for rotation in [false, true] {
        let mut plus = pose.clone();
        let mut minus = pose.clone();
        if rotation {
            let angle = 1e-6_f64;
            plus.transform.rotation = [
                [angle.cos(), -angle.sin(), 0.],
                [angle.sin(), angle.cos(), 0.],
                [0., 0., 1.],
            ];
            minus.transform.rotation = [
                [angle.cos(), angle.sin(), 0.],
                [-angle.sin(), angle.cos(), 0.],
                [0., 0., 1.],
            ];
        } else {
            plus.transform.translation.x += 1e-6;
            minus.transform.translation.x -= 1e-6;
        }
        let values = eval
            .evaluate(
                &PoseBatch {
                    poses: vec![plus, minus],
                },
                &Default::default(),
            )
            .unwrap();
        let finite = (values[0].total - values[1].total) / 2e-6;
        let analytic = if rotation {
            d.rotation.z
        } else {
            d.translation.x
        };
        assert!(
            (finite - analytic).abs() < 1e-3 + 1e-6 * analytic.abs(),
            "pose {finite} {analytic}"
        );
    }
}
#[test]
fn exported_generated_hydrogens_retain_evaluated_coordinates() {
    let options = BuildOptions {
        add_water: false,
        add_ions: false,
        ..Default::default()
    };
    let source = include_str!("../../../tests/fixtures/dipeptide.pdb");
    let mut structure = glysys::read_pdb_str(source, &options).unwrap();
    let original = structure.atoms().len();
    let mut system = SystemBuilder::new(options)
        .unwrap()
        .prepare_structure(&structure)
        .unwrap();
    let mut coordinates = system.coordinates();
    for (atom, p) in system.atoms().iter().zip(&mut coordinates) {
        if atom.element() == 1 {
            p.x += 0.123;
        }
    }
    system.set_coordinates(&coordinates).unwrap();
    structure
        .update_with_parameterized_hydrogens(&system)
        .unwrap();
    assert!(structure.atoms().len() > original);
    for atom in system.atoms() {
        let r = &system.residues()[atom.residue_index()];
        let id = glysys::ResidueId {
            chain: r.chain().into(),
            number: r.number(),
            insertion_code: r.insertion_code(),
        };
        let source = structure.find_atom(&id, atom.name()).unwrap();
        assert_eq!(structure.atom_position(source).unwrap(), atom.position());
    }
}

/// The fused single-pass energy-and-gradient must agree with the two passes it replaces, which the
/// docking search relies on: it is adopted only because it changes nothing.
#[test]
fn fused_energy_and_gradient_matches_the_two_pass_path() {
    use glysys::SystemBuilder;
    use glysys_energy::EnergyEvaluator;
    // the glycan (GLYCAM: no 1-4 Lennard-Jones scaling) and a peptide (AMBER: 1-4 terms scaled by 2),
    // so the neutral pair loop is checked with and without its unit-scaling shortcut
    for fixture in [
        include_str!("../../../tests/fixtures/glycan.pdb"),
        include_str!("../../../tests/fixtures/dipeptide.pdb"),
    ] {
        let system = SystemBuilder::new(BuildOptions {
            add_water: false,
            add_ions: false,
            ..Default::default()
        })
        .unwrap()
        .prepare_pdb_str(fixture)
        .unwrap();
        for (dielectric, charged) in [(1.0, false), (4.0, true)] {
            let subject = if charged {
                system.clone()
            } else {
                system.without_charges()
            };
            let evaluator = EnergyEvaluator::new(
                &subject,
                EnergyOptions {
                    cutoff: None,
                    dielectric,
                    obc2: None,
                    ..EnergyOptions::default()
                },
            )
            .unwrap();
            let base = subject.coordinates();
            // the deposited geometry and a displaced one, so no term sits at a stationary point
            for shift in [0.0_f64, 0.21] {
                let coords: Vec<Vec3> = base
                    .iter()
                    .enumerate()
                    .map(|(i, p)| Vec3 {
                        x: p.x + shift * ((i % 3) as f64 - 1.0),
                        y: p.y - shift * ((i % 5) as f64 - 2.0) * 0.5,
                        z: p.z + shift * ((i % 7) as f64 - 3.0) * 0.25,
                    })
                    .collect();
                let expected_energy = evaluator.components(&coords).unwrap().total();
                let expected_gradient = evaluator.gradient_only(&coords).unwrap();
                let mut fused = vec![
                    Vec3 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0
                    };
                    coords.len()
                ];
                let energy = evaluator
                    .total_and_gradient_into(&coords, &mut fused)
                    .unwrap();
                assert_eq!(
                    energy.to_bits(),
                    expected_energy.to_bits(),
                    "dielectric {dielectric} charged {charged} shift {shift}: energy {energy} vs {expected_energy}"
                );
                for (i, (a, b)) in fused.iter().zip(&expected_gradient).enumerate() {
                    for (axis, (x, y)) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)].iter().enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "atom {i} axis {axis} (dielectric {dielectric}, shift {shift}): {x} vs {y}"
                        );
                    }
                }
            }
        }
    }
}

/// `with_rigid_fragments`: cut the glycan at one rotatable bond, turn one side about it, and the energy
/// of the reduced evaluator (moving terms plus the constant) must be the full energy, and so must its
/// derivative along the torsion; only rounding may differ.
#[test]
fn rigid_fragments_keep_the_energy_of_rigid_and_torsion_moves() {
    use glysys::SystemBuilder;
    use glysys_energy::EnergyEvaluator;
    let system = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        ..Default::default()
    })
    .unwrap()
    .prepare_pdb_str(include_str!("../../../tests/fixtures/glycan.pdb"))
    .unwrap()
    .without_charges();
    let n = system.atom_count();
    let bonds: Vec<[usize; 2]> = system.bonds().iter().map(|b| b.atoms()).collect();
    let side = |cut: usize| -> Vec<bool> {
        // atoms reached from the cut bond's second atom without crossing it
        let mut seen = vec![false; n];
        let mut stack = vec![bonds[cut][1]];
        seen[bonds[cut][1]] = true;
        while let Some(a) = stack.pop() {
            for (k, b) in bonds.iter().enumerate() {
                if k == cut {
                    continue;
                }
                let other = if b[0] == a {
                    b[1]
                } else if b[1] == a {
                    b[0]
                } else {
                    continue;
                };
                if !seen[other] {
                    seen[other] = true;
                    stack.push(other);
                }
            }
        }
        seen
    };
    // the bridge with the most balanced halves (heavy atoms on both ends)
    let heavy = |i: usize| system.atoms()[i].element() != 1;
    let (cut, moving) = (0..bonds.len())
        .filter(|&k| heavy(bonds[k][0]) && heavy(bonds[k][1]))
        .map(|k| (k, side(k)))
        .filter(|(k, s)| !s[bonds[*k][0]])
        .max_by_key(|(_, s)| {
            let m = s.iter().filter(|&&x| x).count();
            m.min(n - m)
        })
        .unwrap();
    assert!(moving.iter().filter(|&&x| x).count() > 6);
    let fragment: Vec<u32> = moving.iter().map(|&m| u32::from(m)).collect();
    let options = || EnergyOptions {
        cutoff: None,
        dielectric: 1.0,
        obc2: None,
        ..EnergyOptions::default()
    };
    let full = EnergyEvaluator::new(&system, options()).unwrap();
    let reduced = EnergyEvaluator::new(&system, options())
        .unwrap()
        .with_rigid_fragments(fragment)
        .unwrap();
    let base = system.coordinates();
    let [a, b] = bonds[cut];
    let origin = base[a];
    let axis = {
        let d = Vec3 {
            x: base[b].x - origin.x,
            y: base[b].y - origin.y,
            z: base[b].z - origin.z,
        };
        let l = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
        Vec3 {
            x: d.x / l,
            y: d.y / l,
            z: d.z / l,
        }
    };
    for angle in [0.0_f64, 0.7, 2.1, -1.3] {
        let (s, c) = angle.sin_cos();
        let coords: Vec<Vec3> = base
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if !moving[i] {
                    return *p;
                }
                // Rodrigues rotation about the bond
                let v = Vec3 {
                    x: p.x - origin.x,
                    y: p.y - origin.y,
                    z: p.z - origin.z,
                };
                let k = axis;
                let cross = Vec3 {
                    x: k.y * v.z - k.z * v.y,
                    y: k.z * v.x - k.x * v.z,
                    z: k.x * v.y - k.y * v.x,
                };
                let dot = k.x * v.x + k.y * v.y + k.z * v.z;
                Vec3 {
                    x: origin.x + v.x * c + cross.x * s + k.x * dot * (1.0 - c),
                    y: origin.y + v.y * c + cross.y * s + k.y * dot * (1.0 - c),
                    z: origin.z + v.z * c + cross.z * s + k.z * dot * (1.0 - c),
                }
            })
            .collect();
        let zero = Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        let (mut g_full, mut g_reduced) = (vec![zero; n], vec![zero; n]);
        let e_full = full.total_and_gradient_into(&coords, &mut g_full).unwrap();
        let e_reduced = reduced
            .total_and_gradient_into(&coords, &mut g_reduced)
            .unwrap();
        assert!(
            (e_full - e_reduced).abs() <= 1.0e-9 * e_full.abs().max(1.0),
            "angle {angle}: {e_full} vs {e_reduced}"
        );
        // the derivative along the torsion: sum over the moving atoms of g . (axis x (r - origin))
        let along = |g: &[Vec3]| -> f64 {
            (0..n)
                .filter(|&i| moving[i])
                .map(|i| {
                    let r = Vec3 {
                        x: coords[i].x - origin.x,
                        y: coords[i].y - origin.y,
                        z: coords[i].z - origin.z,
                    };
                    let t = Vec3 {
                        x: axis.y * r.z - axis.z * r.y,
                        y: axis.z * r.x - axis.x * r.z,
                        z: axis.x * r.y - axis.y * r.x,
                    };
                    g[i].x * t.x + g[i].y * t.y + g[i].z * t.z
                })
                .sum()
        };
        let (d_full, d_reduced) = (along(&g_full), along(&g_reduced));
        assert!(
            (d_full - d_reduced).abs() <= 1.0e-7 * d_full.abs().max(1.0),
            "angle {angle}: torsion derivative {d_full} vs {d_reduced}"
        );
        // and the net force on the whole molecule (a rigid translation): zero in both, to rounding
        let net = |g: &[Vec3]| g.iter().fold(0.0, |acc, v| acc + v.x);
        assert!(
            (net(&g_full) - net(&g_reduced)).abs()
                <= 1.0e-7 * g_full.iter().map(|v| v.x.abs()).sum::<f64>().max(1.0)
        );
    }
}
