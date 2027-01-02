//! End-to-end CPU <-> GPU alchemical parity on Vulkan/GB10 (`--ignored --test-threads=1`).

use glysys::{BuildOptions, SystemBuilder};
use glysys_energy::alchemical::{
    evaluate_alchemical_cpu, evaluate_alchemical_cpu_with_c4, AlchemicalLambda, AlchemicalRole,
    AlchemicalSpec,
};
use glysys_energy::pbc::{BoxVectors, NonbondedElectrostatics};
use glysys_energy::pme::{
    PmeParameters, DEFAULT_EWALD_RTOL, DEFAULT_FOURIER_SPACING_ANGSTROM,
    DEFAULT_INTERPOLATION_ORDER,
};
use glysys_gpu::alchemical::GpuAlchemicalEvaluator;
use glysys_gpu::{GpuContext, GpuContextOptions};

#[test]
#[ignore = "requires Vulkan GPU adapter; run with VK_ICD_FILENAMES and --test-threads=1"]
fn gpu_alchemical_pme_matches_cpu_across_lambdas_and_overlap() {
    pollster::block_on(async {
        let pdb_env = "\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00  0.00           C
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00  0.00           C
ATOM      4  O   ALA A   1      11.251  12.390  10.000  1.00  0.00           O
ATOM      5  CB  ALA A   1      11.970   9.260  11.230  1.00  0.00           C
END
";
        let builder = SystemBuilder::new(BuildOptions {
            add_water: false,
            add_ions: false,
            repair: true,
            lone_residues: true,
            ..BuildOptions::default()
        })
        .unwrap();
        let m_env = builder.prepare_pdb_str(pdb_env).unwrap();
        let mut sys = m_env
            .concat_disjoint(&m_env)
            .unwrap()
            .concat_disjoint(&m_env)
            .unwrap();
        let m = m_env.atom_count();
        let mut coords = sys.coordinates();
        // StateA overlaps Env at r = 0.5 A; StateB sits clear ~7 A away (still < cutoff 9 A for Ewald exc!).
        for i in 0..m {
            coords[m + i].x += 0.5;
            coords[2 * m + i].x += 5.2;
            coords[2 * m + i].y += 4.7;
        }
        sys.set_coordinates(&coords).unwrap();
        let mut roles = vec![AlchemicalRole::Environment; 3 * m];
        for i in 0..m {
            roles[m + i] = AlchemicalRole::StateA;
            roles[2 * m + i] = AlchemicalRole::StateB;
        }
        let mut ex_pairs = Vec::with_capacity(m * m);
        for i in 0..m {
            for j in 0..m {
                ex_pairs.push((m + i, 2 * m + j));
            }
        }
        sys.add_exclusions(&ex_pairs).unwrap();

        let charges_a: Vec<f64> = sys.atoms().iter().map(|a| a.charge()).collect();
        let mut charges_b = charges_a.clone();
        for i in 0..m {
            charges_b[i] *= 0.85;
        }
        let spec = AlchemicalSpec {
            roles,
            charges_a,
            charges_b,
        };

        let bv = BoxVectors::new(30.0, 30.0, 30.0).unwrap();
        let cutoff = 9.0;
        let pme_params = PmeParameters::for_box(
            &bv,
            cutoff,
            DEFAULT_EWALD_RTOL,
            DEFAULT_FOURIER_SPACING_ANGSTROM,
            DEFAULT_INTERPOLATION_ORDER,
        )
        .unwrap();
        let backend = NonbondedElectrostatics::Pme {
            alpha_per_angstrom: pme_params.alpha_per_angstrom,
            grid: pme_params.grid,
            interpolation_order: pme_params.interpolation_order,
        };
        let ctx = GpuContext::new(GpuContextOptions::default()).await.unwrap();
        let mut gpu = GpuAlchemicalEvaluator::new(&ctx, &sys, bv, cutoff, 1.5, &backend, spec.clone(), 1)
            .await
            .unwrap();

        let mut coords_far = coords.clone();
        for i in 0..m {
            coords_far[m + i].x += 5.0;
            coords_far[m + i].y += 5.0;
        }
        let cases: Vec<(&[glysys::Vec3], f64, &str)> = vec![
            (&coords_far, 0.0, "end_a_clear"),
            (&coords, 0.25, "overlap_0.5A_0.25"),
            (&coords, 0.5, "overlap_0.5A_0.50"),
            (&coords, 0.75, "overlap_0.5A_0.75"),
            (&coords, 1.0, "overlap_0.5A_1.00"),
        ];
        for (c_case, lam_s, label) in cases {
            let lam = AlchemicalLambda {
                elec_a: 1.0 - lam_s,
                vdw_a: 1.0 - lam_s,
                elec_b: lam_s,
                vdw_b: lam_s,
                core_mix: lam_s,
                alpha_sc: 0.5,
            };
            let (e_cpu, g_cpu) =
                evaluate_alchemical_cpu(&sys, c_case, &spec, &lam, Some(bv), Some(cutoff), &[], &[])
                    .unwrap();
            let res = gpu.evaluate_frame(c_case, bv, &lam, true).await.unwrap();
            assert!(!res.neighbor_overflow, "overflow on {label}");
            let e_gpu = res.lj + res.rf + res.bonds + res.angles + res.proper_torsions + res.improper_torsions;
            let de = (e_gpu - e_cpu).abs();
            let g_gpu = res.gradients.unwrap();
            let mut max_dg = 0.0_f64;
            for i in 0..g_cpu.len() {
                max_dg = max_dg
                    .max((f64::from(g_gpu[i][0]) - g_cpu[i].x).abs())
                    .max((f64::from(g_gpu[i][1]) - g_cpu[i].y).abs())
                    .max((f64::from(g_gpu[i][2]) - g_cpu[i].z).abs());
            }
            println!(
                "{label}: e_cpu={e_cpu:.6} e_gpu={e_gpu:.6} |dE|={de:.3e} max|dG|={max_dg:.3e}"
            );
            assert!(de < 1.0e-3, "{label}: |dE|={de:.3e} >= 1e-3");
            assert!(max_dg < 1.0e-2, "{label}: max|dG|={max_dg:.3e} >= 1e-2");
        }
    });
}

#[test]
#[ignore = "requires Vulkan GPU adapter; run with VK_ICD_FILENAMES and --test-threads=1"]
fn gpu_alchemical_c4_calcium_matches_cpu_across_lambdas() {
    pollster::block_on(async {
        let pdb = "\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00  0.00           C
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00  0.00           C
ATOM      4  O   ALA A   1      11.251  12.390  10.000  1.00  0.00           O
ATOM      5  CB  ALA A   1      11.970   9.260  11.230  1.00  0.00           C
TER
HETATM    6 CA    CA B   1      10.500  14.400  10.000  1.00  0.00          CA
END
";
        let builder = SystemBuilder::new(BuildOptions {
            add_water: false,
            add_ions: false,
            repair: true,
            lone_residues: true,
            ..BuildOptions::default()
        })
        .unwrap();
        let m_env = builder.prepare_pdb_str(pdb).unwrap();
        let pdb_ala = "\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00  0.00           C
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00  0.00           C
ATOM      4  O   ALA A   1      11.251  12.390  10.000  1.00  0.00           O
ATOM      5  CB  ALA A   1      11.970   9.260  11.230  1.00  0.00           C
END
";
        let m_lig = builder.prepare_pdb_str(pdb_ala).unwrap();
        let mut sys = m_env.concat_disjoint(&m_lig).unwrap().concat_disjoint(&m_lig).unwrap();
        let n_env = m_env.atom_count();
        let m = m_lig.atom_count();
        let mut coords = sys.coordinates();
        for i in 0..m {
            coords[n_env + i].x += 0.2;
            coords[n_env + i].y += 6.2;
            coords[n_env + m + i].x += 3.5;
            coords[n_env + m + i].y += 5.5;
        }
        sys.set_coordinates(&coords).unwrap();
        let mut roles = vec![AlchemicalRole::Environment; sys.atom_count()];
        for i in 0..m {
            roles[n_env + i] = AlchemicalRole::StateA;
            roles[n_env + m + i] = AlchemicalRole::StateB;
        }
        let mut ex = Vec::with_capacity(m * m);
        for i in 0..m {
            for j in 0..m {
                ex.push((n_env + i, n_env + m + j));
            }
        }
        sys.add_exclusions(&ex).unwrap();
        let charges: Vec<f64> = sys.atoms().iter().map(|a| a.charge()).collect();
        let spec = AlchemicalSpec {
            roles,
            charges_a: charges.clone(),
            charges_b: charges,
        };
        let bv = BoxVectors::new(30.0, 30.0, 30.0).unwrap();
        let cutoff = 9.0;
        let pme_params = PmeParameters::for_box(
            &bv,
            cutoff,
            DEFAULT_EWALD_RTOL,
            DEFAULT_FOURIER_SPACING_ANGSTROM,
            DEFAULT_INTERPOLATION_ORDER,
        )
        .unwrap();
        let backend = NonbondedElectrostatics::Pme {
            alpha_per_angstrom: pme_params.alpha_per_angstrom,
            grid: pme_params.grid,
            interpolation_order: pme_params.interpolation_order,
        };
        let ctx = GpuContext::new(GpuContextOptions::default()).await.unwrap();
        let mut gpu =
            GpuAlchemicalEvaluator::new_with_c4(&ctx, &sys, bv, cutoff, 1.5, &backend, spec.clone(), 1, true)
                .await
                .unwrap();

        for lam_s in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let lam = AlchemicalLambda {
                elec_a: 1.0 - lam_s,
                vdw_a: 1.0 - lam_s,
                elec_b: lam_s,
                vdw_b: lam_s,
                core_mix: lam_s,
                alpha_sc: 0.5,
            };
            let (e_cpu, g_cpu) = evaluate_alchemical_cpu_with_c4(
                &sys,
                &coords,
                &spec,
                &lam,
                Some(bv),
                Some(cutoff),
                &[],
                &[],
                true,
            )
            .unwrap();
            if lam_s == 0.0 {
                let (e0, _) = evaluate_alchemical_cpu_with_c4(
                    &sys,
                    &coords,
                    &spec,
                    &lam,
                    Some(bv),
                    Some(cutoff),
                    &[],
                    &[],
                    false,
                )
                .unwrap();
                assert!((e_cpu - e0).abs() > 0.5, "C4 term unexpectedly tiny: {}", e_cpu - e0);
            }
            let res = gpu.evaluate_frame(&coords, bv, &lam, true).await.unwrap();
            assert!(!res.neighbor_overflow, "overflow at lam={lam_s}");
            let e_gpu = res.lj + res.rf + res.bonds + res.angles + res.proper_torsions + res.improper_torsions;
            let de = (e_gpu - e_cpu).abs();
            let g_gpu = res.gradients.unwrap();
            let mut max_dg = 0.0_f64;
            for i in 0..g_cpu.len() {
                max_dg = max_dg
                    .max((f64::from(g_gpu[i][0]) - g_cpu[i].x).abs())
                    .max((f64::from(g_gpu[i][1]) - g_cpu[i].y).abs())
                    .max((f64::from(g_gpu[i][2]) - g_cpu[i].z).abs());
            }
            println!("C4 lam={lam_s:.2}: e_cpu={e_cpu:.6} e_gpu={e_gpu:.6} |dE|={de:.3e} max|dG|={max_dg:.3e}");
            assert!(de < 2.0e-4, "C4 lam={lam_s}: |dE|={de:.3e} >= 2e-4");
            assert!(max_dg < 5.0e-3, "C4 lam={lam_s}: max|dG|={max_dg:.3e} >= 5e-3");
        }
    });
}
