//! Dual-topology alchemical system builders for pure-Rust GlySys FEP.
//!
//! - [`build_dual_glycan_hybrid`]: overlays two monosaccharides/glycans on their
//!   pyranose ring core with harmonic distance-0 overlay bonds (`k = 2.0 kcal/mol/A^2`),
//!   mutual `(StateA, StateB)` exclusions, and explicit TIP3P solvation.
//! - [`build_protein_mutation_hybrid`]: grafts a mutant side chain onto the shared
//!   WT `CA`/backbone with zero cross-state angles/dihedrals, mutual `(StateA, StateB)`
//!   exclusions, explicit TIP3P solvation, and optional co-alchemical bulk counterion
//!   when `|delta_q| = 1`.

use std::collections::{BTreeSet, HashSet};

use glysys::{BuildOptions, ParameterizedSystem, SystemBuilder, Vec3};
use glysys_energy::alchemical::{AlchemicalRole, AlchemicalSpec};
use glysys_energy::pbc::BoxVectors;

use crate::{Error, Result};

/// Solvated dual-topology alchemical system ready for CPU or GPU FEP.
#[derive(Clone)]
pub struct HybridSystem {
    pub system: ParameterizedSystem,
    pub spec: AlchemicalSpec,
    pub box_vec: BoxVectors,
    pub n_state_a: usize,
    pub n_state_b: usize,
    pub n_solvent: usize,
    pub overlay_pairs: Vec<(usize, usize)>,
    pub coalch_ion_atom: Option<usize>,
    pub delta_q: i32,
}

fn dist2(a: Vec3, b: Vec3) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
}

/// Solvate `solv_pdb` with TIP3P waters and neutralizing ions, keeping every
/// water/ion that stays at least `2.2 Å` away from all heavy atoms of `avoid_orig`.
/// Returns `(solvent_sys, box_vec, shift)` where `shift = solv[0] - orig_atom0`
/// is the rigid translation `SystemBuilder(add_water: true)` applied to the solute.
fn build_filtered_solvent(
    solv_pdb: &str,
    orig_atom0: Vec3,
    orig_atom0_name: &str,
    avoid_orig: &[Vec3],
    pad_angstrom: f64,
    add_ions: bool,
) -> Result<(ParameterizedSystem, BoxVectors, Vec3)> {
    let solv = SystemBuilder::new(BuildOptions {
        add_water: true,
        add_ions,
        padding_angstrom: pad_angstrom,
        repair: true,
        lone_residues: true,
        ..BuildOptions::default()
    })
    .map_err(|e| Error::Invalid(e.to_string()))?
    .prepare_pdb_str(solv_pdb)
    .map_err(|e| Error::Invalid(e.to_string()))?;
    let bv = BoxVectors::from_system(&solv)?;
    let n_solute = solv.solute_atom_count();
    let coords = solv.coordinates();
    let atoms = solv.atoms();
    if n_solute == 0 || atoms[0].name() != orig_atom0_name {
        return Err(Error::Invalid(format!(
            "solvated atom 0 ({:?}) does not match original atom 0 ({orig_atom0_name:?})",
            atoms.first().map(|a| a.name())
        )));
    }
    let shift = Vec3 {
        x: coords[0].x - orig_atom0.x,
        y: coords[0].y - orig_atom0.y,
        z: coords[0].z - orig_atom0.z,
    };
    let avoid: Vec<Vec3> = avoid_orig
        .iter()
        .map(|p| Vec3 {
            x: p.x + shift.x,
            y: p.y + shift.y,
            z: p.z + shift.z,
        })
        .collect();
    let clash2 = 2.2 * 2.2;
    let mut keep = Vec::new();
    for res in solv.residues() {
        let range = res.atom_range();
        if range.start < n_solute {
            continue;
        }
        let clashes = range.clone().any(|i| {
            atoms[i].element() != 1
                && avoid.iter().any(|&p| dist2(coords[i], p) < clash2)
        });
        if !clashes {
            keep.extend(range);
        }
    }
    keep.sort_unstable();
    keep.dedup();
    let solvent_sys = solv
        .subsystem(&keep)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    Ok((solvent_sys, bv, shift))
}

/// Align `b_coords` onto `a_coords` via Horn's quaternion rigid superposition
/// (proper rotation `det(R) = +1`, zero reflection) over matching atom names.
/// Returns `(matched_pairs, rmsd_after_angstrom)`.
pub fn kabsch_align_ring(
    a_sys: &ParameterizedSystem,
    b_sys: &mut ParameterizedSystem,
    ring_names: &[&str],
) -> (Vec<(usize, usize)>, f64) {
    let a_coords = a_sys.coordinates();
    let mut b_coords = b_sys.coordinates();
    let mut pairs = Vec::new();
    for &nm in ring_names {
        let ia = a_sys.atoms().iter().position(|a| a.name() == nm);
        let ib = b_sys.atoms().iter().position(|a| a.name() == nm);
        if let (Some(i), Some(j)) = (ia, ib) {
            pairs.push((i, j));
        }
    }
    if pairs.is_empty() {
        return (pairs, 0.0);
    }
    let inv = 1.0 / pairs.len() as f64;
    let mut ca = [0.0_f64; 3];
    let mut cb = [0.0_f64; 3];
    for &(i, j) in &pairs {
        ca[0] += a_coords[i].x; ca[1] += a_coords[i].y; ca[2] += a_coords[i].z;
        cb[0] += b_coords[j].x; cb[1] += b_coords[j].y; cb[2] += b_coords[j].z;
    }
    ca = ca.map(|v| v * inv);
    cb = cb.map(|v| v * inv);

    if pairs.len() >= 3 {
        // Covariance S = sum (b - cb)(a - ca)^T for Horn's 4x4 quaternion matrix N.
        let mut s = [[0.0_f64; 3]; 3];
        for &(i, j) in &pairs {
            let x = [b_coords[j].x - cb[0], b_coords[j].y - cb[1], b_coords[j].z - cb[2]];
            let y = [a_coords[i].x - ca[0], a_coords[i].y - ca[1], a_coords[i].z - ca[2]];
            for r in 0..3 {
                for c in 0..3 {
                    s[r][c] += x[r] * y[c];
                }
            }
        }
        let mut n = [
            [
                s[0][0] + s[1][1] + s[2][2],
                s[1][2] - s[2][1],
                s[2][0] - s[0][2],
                s[0][1] - s[1][0],
            ],
            [
                s[1][2] - s[2][1],
                s[0][0] - s[1][1] - s[2][2],
                s[0][1] + s[1][0],
                s[2][0] + s[0][2],
            ],
            [
                s[2][0] - s[0][2],
                s[0][1] + s[1][0],
                -s[0][0] + s[1][1] - s[2][2],
                s[1][2] + s[2][1],
            ],
            [
                s[0][1] - s[1][0],
                s[2][0] + s[0][2],
                s[1][2] + s[2][1],
                -s[0][0] - s[1][1] + s[2][2],
            ],
        ];
        // Symmetric 4x4 Jacobi eigendecomposition to get largest eigenvector exactly.
        let mut v = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            v[i][i] = 1.0;
        }
        for _ in 0..50 {
            let mut p = 0;
            let mut q = 1;
            let mut max_off = 0.0_f64;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let av = n[i][j].abs();
                    if av > max_off {
                        max_off = av;
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off < 1.0e-14 {
                break;
            }
            let diff = n[q][q] - n[p][p];
            let t = if diff.abs() < 1.0e-30 {
                1.0
            } else {
                let phi = diff / (2.0 * n[p][q]);
                let sign = if phi >= 0.0 { 1.0 } else { -1.0 };
                sign / (phi.abs() + (phi * phi + 1.0).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * c;
            let app = n[p][p];
            let aqq = n[q][q];
            let apq = n[p][q];
            n[p][p] = app - t * apq;
            n[q][q] = aqq + t * apq;
            n[p][q] = 0.0;
            n[q][p] = 0.0;
            for r in 0..4 {
                if r != p && r != q {
                    let arp = n[r][p];
                    let arq = n[r][q];
                    n[r][p] = c * arp - sn * arq;
                    n[p][r] = n[r][p];
                    n[r][q] = sn * arp + c * arq;
                    n[q][r] = n[r][q];
                }
            }
            for r in 0..4 {
                let vrp = v[r][p];
                let vrq = v[r][q];
                v[r][p] = c * vrp - sn * vrq;
                v[r][q] = sn * vrp + c * vrq;
            }
        }
        let mut best_k = 0;
        for k in 1..4 {
            if n[k][k] > n[best_k][best_k] {
                best_k = k;
            }
        }
        let (w, x, y, z) = (v[0][best_k], v[1][best_k], v[2][best_k], v[3][best_k]);
        let r = [
            [
                w * w + x * x - y * y - z * z,
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                w * w - x * x + y * y - z * z,
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                w * w - x * x - y * y + z * z,
            ],
        ];
        for p in &mut b_coords {
            let rx = p.x - cb[0];
            let ry = p.y - cb[1];
            let rz = p.z - cb[2];
            p.x = ca[0] + r[0][0] * rx + r[0][1] * ry + r[0][2] * rz;
            p.y = ca[1] + r[1][0] * rx + r[1][1] * ry + r[1][2] * rz;
            p.z = ca[2] + r[2][0] * rx + r[2][1] * ry + r[2][2] * rz;
        }
    } else {
        let dx = ca[0] - cb[0];
        let dy = ca[1] - cb[1];
        let dz = ca[2] - cb[2];
        for p in &mut b_coords {
            p.x += dx;
            p.y += dy;
            p.z += dz;
        }
    }
    let _ = b_sys.set_coordinates(&b_coords);
    let mut sum_d2 = 0.0_f64;
    for &(i, j) in &pairs {
        sum_d2 += dist2(a_coords[i], b_coords[j]);
    }
    let rmsd = (sum_d2 * inv).sqrt();
    (pairs, rmsd)
}

/// Build a solvated dual-topology glycan transformation (`StateA <-> StateB`)
/// with pyranose ring-core overlay harmonic bonds (`r0 = 0.0, k = overlay_k`)
/// and mutual `(StateA, StateB)` exclusions.
pub fn build_dual_glycan_hybrid(
    pdb_a: &str,
    pdb_b: &str,
    pad_angstrom: f64,
    overlay_k: f64,
) -> Result<HybridSystem> {
    let builder = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        repair: true,
        lone_residues: true,
        ..BuildOptions::default()
    })
    .map_err(|e| Error::Invalid(e.to_string()))?;
    let sys_a = builder
        .prepare_pdb_str(pdb_a)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    let mut sys_b = builder
        .prepare_pdb_str(pdb_b)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    let n_a = sys_a.atom_count();
    let n_b = sys_b.atom_count();

    let ring_names = ["C1", "C2", "C3", "C4", "C5", "O5"];
    let (raw_pairs, _rmsd) = kabsch_align_ring(&sys_a, &mut sys_b, &ring_names);
    let b_heavy: Vec<Vec3> = sys_b
        .coordinates()
        .into_iter()
        .zip(sys_b.atoms())
        .filter(|(_, a)| a.element() != 1)
        .map(|(p, _)| p)
        .collect();

    let mut dual = sys_a
        .concat_disjoint(&sys_b)
        .map_err(|e| Error::Invalid(e.to_string()))?;

    // Mutual (StateA, StateB) exclusions
    let mut ex_pairs = Vec::with_capacity(n_a * n_b);
    for i in 0..n_a {
        for j in 0..n_b {
            ex_pairs.push((i, n_a + j));
        }
    }
    dual.add_exclusions(&ex_pairs)
        .map_err(|e| Error::Invalid(e.to_string()))?;

    // Harmonic overlay bonds (connect A and B into one molecule for whole-molecule PBC wrap!)
    let mut overlay_pairs = Vec::with_capacity(raw_pairs.len());
    for (ia, ib) in raw_pairs {
        dual.add_bond(ia, n_a + ib, overlay_k, 0.0)
            .map_err(|e| Error::Invalid(e.to_string()))?;
        overlay_pairs.push((ia, n_a + ib));
    }

    // Solvate A with TIP3P, remove waters clashing with shifted B heavy atoms, align dual onto solvent frame.
    let orig_a0 = sys_a.coordinates()[0];
    let orig_a0_name = sys_a.atoms()[0].name().to_string();
    let (solvent, bv, shift) =
        build_filtered_solvent(pdb_a, orig_a0, &orig_a0_name, &b_heavy, pad_angstrom, false)?;
    let mut dual_coords = dual.coordinates();
    for p in &mut dual_coords {
        p.x += shift.x;
        p.y += shift.y;
        p.z += shift.z;
    }
    dual.set_coordinates(&dual_coords)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    let n_solvent = solvent.atom_count();
    let mut full = dual
        .concat_disjoint(&solvent)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    full.set_box_angstrom(bv.as_array())
        .map_err(|e| Error::Invalid(e.to_string()))?;

    let n_tot = full.atom_count();
    let mut roles = vec![AlchemicalRole::Environment; n_tot];
    for r in roles.iter_mut().take(n_a) {
        *r = AlchemicalRole::StateA;
    }
    for r in roles.iter_mut().skip(n_a).take(n_b) {
        *r = AlchemicalRole::StateB;
    }
    let charges: Vec<f64> = full.atoms().iter().map(|a| a.charge()).collect();
    let spec = AlchemicalSpec {
        roles,
        charges_a: charges.clone(),
        charges_b: charges,
    };
    spec.validate(&full)?;
    Ok(HybridSystem {
        system: full,
        spec,
        box_vec: bv,
        n_state_a: n_a,
        n_state_b: n_b,
        n_solvent,
        overlay_pairs,
        coalch_ion_atom: None,
        delta_q: 0,
    })
}

fn is_backbone_name(name: &str) -> bool {
    matches!(name, "N" | "H" | "H1" | "H2" | "H3" | "CA" | "C" | "O" | "OXT")
}

/// Build a solvated dual-topology protein point-mutation hybrid (`WT -> MUT`,
/// including self-mutations `WT -> WT` for null controls) by grafting `MUT`'s
/// side chain onto the shared `CA` backbone with zero cross-state angles/dihedrals
/// and default harmonic side-chain overlay (`overlay_k = 2.0 kcal/mol/A^2`).
pub fn build_protein_mutation_hybrid(
    wt_pdb: &str,
    mut_pdb: &str,
    chain: &str,
    resseq: i32,
    pad_angstrom: f64,
    add_ions: bool,
) -> Result<HybridSystem> {
    build_protein_mutation_hybrid_with_overlay(
        wt_pdb,
        mut_pdb,
        chain,
        resseq,
        pad_angstrom,
        add_ions,
        2.0,
    )
}

/// Same as [`build_protein_mutation_hybrid`], with explicit harmonic overlay
/// force constant (`kcal/mol/A^2`, `0.0` to disable) between matching heavy
/// side-chain atom names (`CB`, `CG`, `CD1`, ...) of `StateA` and `StateB`.
pub fn build_protein_mutation_hybrid_with_overlay(
    wt_pdb: &str,
    mut_pdb: &str,
    chain: &str,
    resseq: i32,
    pad_angstrom: f64,
    add_ions: bool,
    overlay_k: f64,
) -> Result<HybridSystem> {
    let builder = SystemBuilder::new(BuildOptions {
        add_water: false,
        add_ions: false,
        repair: true,
        lone_residues: true,
        ..BuildOptions::default()
    })
    .map_err(|e| Error::Invalid(e.to_string()))?;
    let mut sys_wt = builder
        .prepare_pdb_str(wt_pdb)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    let sys_mut = builder
        .prepare_pdb_str(mut_pdb)
        .map_err(|e| Error::Invalid(e.to_string()))?;

    let wt_res_idx = sys_wt
        .residues()
        .iter()
        .position(|r| r.chain() == chain && r.number() == resseq)
        .ok_or_else(|| Error::Invalid(format!("WT residue {chain}:{resseq} not found")))?;
    let mut_res_idx = sys_mut
        .residues()
        .iter()
        .position(|r| r.chain() == chain && r.number() == resseq)
        .ok_or_else(|| Error::Invalid(format!("MUT residue {chain}:{resseq} not found")))?;

    let wt_range = sys_wt.residues()[wt_res_idx].atom_range();
    let mut_range = sys_mut.residues()[mut_res_idx].atom_range();

    let mut wt_sc = Vec::new();
    let mut mut_sc = Vec::new();
    for i in wt_range.clone() {
        if !is_backbone_name(sys_wt.atoms()[i].name()) {
            wt_sc.push(i);
        }
    }
    for i in mut_range.clone() {
        if !is_backbone_name(sys_mut.atoms()[i].name()) {
            mut_sc.push(i);
        }
    }

    // Build shared backbone map (target residue backbone + adjacent prev C / next N for proper torsions).
    let mut backbone_map = Vec::new();
    let mut shared_charge_updates = Vec::<(usize, f64)>::new();
    for mi in mut_range.clone() {
        let nm = sys_mut.atoms()[mi].name();
        if !is_backbone_name(nm) {
            continue;
        }
        if let Some(wi) = wt_range.clone().find(|&w| sys_wt.atoms()[w].name() == nm) {
            backbone_map.push((mi, wi));
            shared_charge_updates.push((wi, sys_mut.atoms()[mi].charge()));
        }
    }
    // Map immediate neighbor residues' backbone atoms by (chain, number, name) so cross-peptide dihedrals map cleanly.
    for delta_r in [-1i32, 1i32] {
        let wr = sys_wt
            .residues()
            .iter()
            .find(|r| r.chain() == chain && r.number() == resseq + delta_r);
        let mr = sys_mut
            .residues()
            .iter()
            .find(|r| r.chain() == chain && r.number() == resseq + delta_r);
        if let (Some(wr), Some(mr)) = (wr, mr) {
            for mi in mr.atom_range() {
                let nm = sys_mut.atoms()[mi].name();
                if matches!(nm, "N" | "CA" | "C" | "O" | "H") {
                    if let Some(wi) = wr.atom_range().find(|&w| sys_wt.atoms()[w].name() == nm) {
                        backbone_map.push((mi, wi));
                    }
                }
            }
        }
    }

    // Record WT coordinates and Mutant side-chain heavy coordinates for clash-free solvation.
    let mut_coords = sys_mut.coordinates();
    let b_heavy: Vec<Vec3> = mut_sc
        .iter()
        .filter(|&&i| sys_mut.atoms()[i].element() != 1)
        .map(|&i| mut_coords[i])
        .collect();
    let wt_ca_pos = {
        let ca = wt_range
            .clone()
            .find(|&i| sys_wt.atoms()[i].name() == "CA")
            .ok_or_else(|| Error::Invalid("WT target residue missing CA".into()))?;
        sys_wt.coordinates()[ca]
    };

    let n_wt_orig = sys_wt.atom_count();
    let grafted = sys_wt
        .graft_sidechain(&sys_mut, &mut_sc, &backbone_map, wt_res_idx, &wt_sc)
        .map_err(|e| Error::Invalid(e.to_string()))?;

    // Build solvent around WT structure, drop waters overlapping Mutant side chain, align solute onto solvent frame.
    let orig_w0 = sys_wt.coordinates()[0];
    let orig_w0_name = sys_wt.atoms()[0].name().to_string();
    let (solvent, bv, shift) =
        build_filtered_solvent(wt_pdb, orig_w0, &orig_w0_name, &b_heavy, pad_angstrom, add_ions)?;
    let mut wt_dual_coords = sys_wt.coordinates();
    for p in &mut wt_dual_coords {
        p.x += shift.x;
        p.y += shift.y;
        p.z += shift.z;
    }
    sys_wt
        .set_coordinates(&wt_dual_coords)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    let wt_ca_pos = Vec3 {
        x: wt_ca_pos.x + shift.x,
        y: wt_ca_pos.y + shift.y,
        z: wt_ca_pos.z + shift.z,
    };
    let n_solvent = solvent.atom_count();
    let mut full = sys_wt
        .concat_disjoint(&solvent)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    full.set_box_angstrom(bv.as_array())
        .map_err(|e| Error::Invalid(e.to_string()))?;

    let n_tot = full.atom_count();
    let mut roles = vec![AlchemicalRole::Environment; n_tot];
    let wt_sc_set: HashSet<usize> = wt_sc.iter().copied().collect();
    let b_set: BTreeSet<usize> = grafted.iter().copied().collect();
    for &i in &wt_sc {
        roles[i] = AlchemicalRole::StateA;
    }
    for &i in &grafted {
        roles[i] = AlchemicalRole::StateB;
    }
    let charges_a: Vec<f64> = full.atoms().iter().map(|a| a.charge()).collect();
    let mut charges_b = charges_a.clone();
    // Apply backbone charge differences cleanly on shared Environment atoms via core_mix.
    for (wi, qb) in shared_charge_updates {
        charges_b[wi] = qb;
    }
    // Verify charge difference between State A (with wt_sc active, grafted off) and State B (opposite).
    let qa_sum: f64 = (0..n_tot)
        .filter(|i| roles[*i] != AlchemicalRole::StateB)
        .map(|i| charges_a[i])
        .sum();
    let qb_sum: f64 = (0..n_tot)
        .filter(|i| roles[*i] != AlchemicalRole::StateA)
        .map(|i| charges_b[i])
        .sum();
    let delta_q = (qb_sum - qa_sum).round() as i32;

    // Harmonic overlay bonds between matching heavy side-chain atoms of StateA and StateB
    // prevent decoupled ghost side-chain rotamer tumbling / end-state asymmetry.
    let mut overlay_pairs = Vec::new();
    if overlay_k > 0.0 {
        for &wa in &wt_sc {
            if full.atoms()[wa].element() == 1 {
                continue;
            }
            let wname = full.atoms()[wa].name();
            if let Some(&gb) = grafted
                .iter()
                .find(|&&bi| full.atoms()[bi].element() != 1 && full.atoms()[bi].name() == wname)
            {
                full.add_bond(wa, gb, overlay_k, 0.0)
                    .map_err(|e| Error::Invalid(e.to_string()))?;
                overlay_pairs.push((wa, gb));
            }
        }
    }

    // Optional co-alchemical bulk counterion when |delta_q| == 1 (keeps box charge 0 at endpoints).
    let mut coalch_ion_atom = None;
    if delta_q.abs() == 1 {
        let target_ion = if delta_q > 0 { "Na+" } else { "Cl-" };
        let full_coords = full.coordinates();
        // Find the farthest matching ion (>= 12 A from target CA) to vanish with StateA.
        let best = full
            .atoms()
            .iter()
            .enumerate()
            .skip(n_wt_orig)
            .filter(|(_, a)| a.name() == target_ion || (delta_q > 0 && a.element() == 11) || (delta_q < 0 && a.element() == 17))
            .map(|(idx, _)| (idx, dist2(full_coords[idx], wt_ca_pos).sqrt()))
            .filter(|&(_, d)| d >= 12.0)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((ion_idx, _)) = best {
            roles[ion_idx] = AlchemicalRole::StateA;
            let ex_ion: Vec<(usize, usize)> = b_set.iter().map(|&bi| (ion_idx, bi)).collect();
            full.add_exclusions(&ex_ion)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            // Localize the co-alchemical counterion with 3 harmonic bonds (k = 0.5 kcal/mol/A^2)
            // to 3 well-separated protein CA atoms (>= 14 A from mutation CA, strictly excluding
            // ligand chains so holo and apo legs share identical anchors for clean cancellation).
            let mut ca_candidates: Vec<(i32, String, usize, f64)> = full
                .residues()
                .iter()
                .filter(|r| {
                    r.chain() != "Z"
                        && matches!(
                            r.name(),
                            "ALA" | "ARG" | "ASN" | "ASP" | "CYS" | "CYX" | "GLN" | "GLU"
                                | "GLY" | "HIS" | "HID" | "HIE" | "HIP" | "ILE" | "LEU"
                                | "LYS" | "MET" | "PHE" | "PRO" | "SER" | "THR" | "TRP"
                                | "TYR" | "VAL" | "ASH" | "GLH"
                        )
                })
                .filter_map(|r| {
                    let ca = r
                        .atom_range()
                        .find(|&i| full.atoms()[i].name() == "CA")?;
                    let d_mut = dist2(full_coords[ca], wt_ca_pos).sqrt();
                    if d_mut >= 14.0 {
                        Some((r.number(), r.chain().to_string(), ca, d_mut))
                    } else {
                        None
                    }
                })
                .collect();
            ca_candidates.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
            let mut anchors: Vec<usize> = Vec::with_capacity(3);
            if !ca_candidates.is_empty() {
                // First anchor deterministic by residue order, then greedily maximize min separation.
                let first = ca_candidates[ca_candidates.len() / 2].2;
                anchors.push(first);
                while anchors.len() < 3 && anchors.len() < ca_candidates.len() {
                    let next = ca_candidates
                        .iter()
                        .map(|&(_, _, idx, _)| idx)
                        .filter(|idx| !anchors.contains(idx))
                        .max_by(|&a, &b| {
                            let da = anchors
                                .iter()
                                .map(|&x| dist2(full_coords[a], full_coords[x]))
                                .fold(f64::INFINITY, f64::min);
                            let db = anchors
                                .iter()
                                .map(|&x| dist2(full_coords[b], full_coords[x]))
                                .fold(f64::INFINITY, f64::min);
                            da.total_cmp(&db)
                        });
                    if let Some(idx) = next {
                        anchors.push(idx);
                    } else {
                        break;
                    }
                }
            }
            for anchor in anchors {
                let d0 = bv.displacement(full_coords[ion_idx], full_coords[anchor]);
                let r0 = (d0.x * d0.x + d0.y * d0.y + d0.z * d0.z).sqrt();
                full.add_bond(ion_idx, anchor, 0.5, r0)
                    .map_err(|e| Error::Invalid(e.to_string()))?;
            }
            coalch_ion_atom = Some(ion_idx);
        } else {
            eprintln!(
                "warning: |delta_q|={delta_q} at {chain}:{resseq} but no bulk {target_ion} ion found >=12 A from CA (add_ions={add_ions})"
            );
        }
    }

    let _ = wt_sc_set;
    let spec = AlchemicalSpec {
        roles,
        charges_a,
        charges_b,
    };
    spec.validate(&full)?;
    Ok(HybridSystem {
        system: full,
        spec,
        box_vec: bv,
        n_state_a: wt_sc.len(),
        n_state_b: grafted.len(),
        n_solvent,
        overlay_pairs,
        coalch_ion_atom,
        delta_q,
    })
}
