//! Pure-Rust alchemical free-energy evaluation: Beutler soft-core Lennard-Jones
//! and decoupled electrostatics with exact analytic gradients (both non-periodic
//! and periodic PME).

use glysys::{ParameterizedSystem, Vec3};
use serde::{Deserialize, Serialize};

use crate::pbc::{BoxVectors, COULOMB};
use crate::pme::{
    DEFAULT_EWALD_RTOL, DEFAULT_FOURIER_SPACING_ANGSTROM, DEFAULT_INTERPOLATION_ORDER, PmeEngine,
    PmeParameters, erfc,
};
use crate::{EnergyError, Result};

/// Role of each atom in a dual-topology alchemical transformation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlchemicalRole {
    /// Shared protein, solvent, ions, or unchanging core atoms.
    Environment = 0,
    /// Unique atoms belonging only to end state A (decoupled as `lambda_a -> 0`).
    StateA = 1,
    /// Unique atoms belonging only to end state B (coupled as `lambda_b -> 1`).
    StateB = 2,
}

/// Thermodynamic coupling parameters for one alchemical window.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlchemicalLambda {
    pub elec_a: f64,
    pub vdw_a: f64,
    pub elec_b: f64,
    pub vdw_b: f64,
    /// Interpolation weight for shared `Environment` atoms whose charges differ
    /// between state A and state B: `(1 - core_mix) * q_a + core_mix * q_b`.
    pub core_mix: f64,
    /// Beutler soft-core parameter (default `0.5`).
    pub alpha_sc: f64,
}

impl AlchemicalLambda {
    pub fn state_a() -> Self {
        Self {
            elec_a: 1.0,
            vdw_a: 1.0,
            elec_b: 0.0,
            vdw_b: 0.0,
            core_mix: 0.0,
            alpha_sc: 0.5,
        }
    }

    pub fn state_b() -> Self {
        Self {
            elec_a: 0.0,
            vdw_a: 0.0,
            elec_b: 1.0,
            vdw_b: 1.0,
            core_mix: 1.0,
            alpha_sc: 0.5,
        }
    }

    /// Strictly separated staged schedule:
    /// 1. Discharge A (`elec_a: 1 -> 0` at `vdw_a = 1, vdw_b = 0, elec_b = 0`),
    /// 2. Soft-core vdW swap + `core_mix` (`vdw_a: 1 -> 0, vdw_b: 0 -> 1` at `elec_a = elec_b = 0`),
    /// 3. Recharge B (`elec_b: 0 -> 1` at `vdw_a = 0, vdw_b = 1, elec_a = 0`).
    /// Never mixes charge changes and soft-core vdW in the same window transition!
    pub fn staged_schedule(windows: usize, alpha_sc: f64) -> Vec<Self> {
        // Default canonical 21-window (5+11+5) or proportional (n_q, n_v, n_q) split.
        let total = windows.max(9);
        let n_q = ((total - 1) / 4).max(2);
        let n_v = total.saturating_sub(2 * n_q + 1).max(4);
        let mut out = Vec::with_capacity(2 * n_q + n_v + 1);
        // Phase 1: discharge A (n_q steps: 1.0 -> 0.0, inclusive of 1.0 and 0.0)
        for k in 0..=n_q {
            let ea = 1.0 - (k as f64 / n_q as f64);
            out.push(Self {
                elec_a: ea,
                vdw_a: 1.0,
                elec_b: 0.0,
                vdw_b: 0.0,
                core_mix: 0.0,
                alpha_sc,
            });
        }
        // Phase 2: soft-core vdW swap + core_mix (n_v steps: strictly > 0 to 1.0)
        for k in 1..=n_v {
            let s = k as f64 / n_v as f64;
            out.push(Self {
                elec_a: 0.0,
                vdw_a: 1.0 - s,
                elec_b: 0.0,
                vdw_b: s,
                core_mix: s,
                alpha_sc,
            });
        }
        // Phase 3: recharge B (n_q steps: strictly > 0 to 1.0)
        for k in 1..=n_q {
            let eb = k as f64 / n_q as f64;
            out.push(Self {
                elec_a: 0.0,
                vdw_a: 0.0,
                elec_b: eb,
                vdw_b: 1.0,
                core_mix: 1.0,
                alpha_sc,
            });
        }
        out
    }
}

/// Per-atom alchemical specification bound to a prepared `ParameterizedSystem`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AlchemicalSpec {
    pub roles: Vec<AlchemicalRole>,
    pub charges_a: Vec<f64>,
    pub charges_b: Vec<f64>,
}

impl AlchemicalSpec {
    pub fn validate(&self, system: &ParameterizedSystem) -> Result<()> {
        let n = system.atom_count();
        if self.roles.len() != n || self.charges_a.len() != n || self.charges_b.len() != n {
            return Err(EnergyError::InvalidConfiguration(
                "alchemical spec length does not match system atom count".into(),
            ));
        }
        let ex = system.exclusions();
        for i in 0..n {
            if self.roles[i] != AlchemicalRole::StateA {
                continue;
            }
            for j in 0..n {
                if self.roles[j] == AlchemicalRole::StateB && !ex[i].contains(&j) {
                    return Err(EnergyError::InvalidConfiguration(format!(
                        "StateA atom {i} and StateB atom {j} must be mutually excluded"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn effective_charges(&self, lambda: &AlchemicalLambda) -> Vec<f64> {
        self.roles
            .iter()
            .zip(&self.charges_a)
            .zip(&self.charges_b)
            .map(|((&role, &qa), &qb)| match role {
                AlchemicalRole::Environment => (1.0 - lambda.core_mix) * qa + lambda.core_mix * qb,
                AlchemicalRole::StateA => lambda.elec_a * qa,
                AlchemicalRole::StateB => lambda.elec_b * qb,
            })
            .collect()
    }
}

/// Returns `(lambda_vdw, is_softcore, is_excluded)` for pair `(ra, rb)`.
#[inline]
pub fn pair_lj_coupling(
    ra: AlchemicalRole,
    rb: AlchemicalRole,
    lambda: &AlchemicalLambda,
) -> (f64, bool, bool) {
    match (ra, rb) {
        (AlchemicalRole::StateA, AlchemicalRole::StateB)
        | (AlchemicalRole::StateB, AlchemicalRole::StateA) => (0.0, false, true),
        (AlchemicalRole::StateA, AlchemicalRole::Environment)
        | (AlchemicalRole::Environment, AlchemicalRole::StateA) => (lambda.vdw_a, true, false),
        (AlchemicalRole::StateB, AlchemicalRole::Environment)
        | (AlchemicalRole::Environment, AlchemicalRole::StateB) => (lambda.vdw_b, true, false),
        _ => (1.0, false, false),
    }
}

/// Beutler soft-core Lennard-Jones in Amber `R_min = r_i + r_j` convention (`sigma^6 = R_min^6 / 2`).
/// Returns `(energy, force_factor)` where `grad_i = force_factor * (r_i - r_j)`.
#[inline]
pub fn softcore_lj_pair(
    r2: f64,
    r_min: f64,
    epsilon: f64,
    scnb: f64,
    lambda_vdw: f64,
    alpha_sc: f64,
) -> (f64, f64) {
    if lambda_vdw == 0.0 || epsilon == 0.0 || r_min <= 0.0 {
        return (0.0, 0.0);
    }
    let r2_safe = r2.max(1.0e-16);
    let r6 = r2_safe * r2_safe * r2_safe;
    let r_min2 = r_min * r_min;
    let r_min6 = r_min2 * r_min2 * r_min2;
    let x = alpha_sc * (1.0 - lambda_vdw) + 2.0 * r6 / r_min6;
    let inv_x = 1.0 / x;
    let coeff = 4.0 * lambda_vdw * epsilon / scnb;
    let energy = coeff * (inv_x * inv_x - inv_x);
    let r4 = r2_safe * r2_safe;
    let force_factor = 48.0 * lambda_vdw * epsilon * r4 * (x - 2.0) / (scnb * r_min6 * x * x * x);
    (energy, force_factor)
}

/// Exact CPU reference evaluator for alchemical energy & analytic gradients (non-periodic or PME).
pub fn evaluate_alchemical_cpu(
    system: &ParameterizedSystem,
    coords: &[Vec3],
    spec: &AlchemicalSpec,
    lambda: &AlchemicalLambda,
    box_vec: Option<BoxVectors>,
    pme_cutoff: Option<f64>,
    restraints: &[(usize, Vec3, f64)],
    dist_restraints: &[(usize, usize, f64, f64)],
) -> Result<(f64, Vec<Vec3>)> {
    spec.validate(system)?;
    let n = system.atom_count();
    let atoms = system.atoms();
    let q_eff = spec.effective_charges(lambda);
    let mut grad = vec![Vec3 { x: 0.0, y: 0.0, z: 0.0 }; n];
    let mut energy = 0.0_f64;

    // 1. Bonded terms (unscaled in dual-topology)
    for b in system.bonds() {
        let [i, j] = b.atoms();
        let dx = coords[i].x - coords[j].x;
        let dy = coords[i].y - coords[j].y;
        let dz = coords[i].z - coords[j].z;
        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-12);
        let d = r - b.length();
        energy += b.force() * d * d;
        let f = 2.0 * b.force() * d / r;
        grad[i].x += f * dx;
        grad[i].y += f * dy;
        grad[i].z += f * dz;
        grad[j].x -= f * dx;
        grad[j].y -= f * dy;
        grad[j].z -= f * dz;
    }
    for a in system.angles() {
        let [i, c, j] = a.atoms();
        let ux = coords[i].x - coords[c].x;
        let uy = coords[i].y - coords[c].y;
        let uz = coords[i].z - coords[c].z;
        let vx = coords[j].x - coords[c].x;
        let vy = coords[j].y - coords[c].y;
        let vz = coords[j].z - coords[c].z;
        let ru2 = (ux * ux + uy * uy + uz * uz).max(1.0e-24);
        let rv2 = (vx * vx + vy * vy + vz * vz).max(1.0e-24);
        let ru = ru2.sqrt();
        let rv = rv2.sqrt();
        let dot_uv = ux * vx + uy * vy + uz * vz;
        let cx = uy * vz - uz * vy;
        let cy = uz * vx - ux * vz;
        let cz = ux * vy - uy * vx;
        let norm_c = (cx * cx + cy * cy + cz * cz).sqrt();
        let theta = norm_c.atan2(dot_uv);
        let delta = theta - a.radians();
        energy += a.force() * delta * delta;
        let sin_t = (norm_c / (ru * rv)).max(1.0e-8);
        let cos_t = (dot_uv / (ru * rv)).clamp(-1.0, 1.0);
        let fac = -2.0 * a.force() * delta / sin_t;
        let gui = Vec3 {
            x: fac * (vx / (ru * rv) - cos_t * ux / ru2),
            y: fac * (vy / (ru * rv) - cos_t * uy / ru2),
            z: fac * (vz / (ru * rv) - cos_t * uz / ru2),
        };
        let gvj = Vec3 {
            x: fac * (ux / (ru * rv) - cos_t * vx / rv2),
            y: fac * (uy / (ru * rv) - cos_t * vy / rv2),
            z: fac * (uz / (ru * rv) - cos_t * vz / rv2),
        };
        grad[i].x += gui.x;
        grad[i].y += gui.y;
        grad[i].z += gui.z;
        grad[j].x += gvj.x;
        grad[j].y += gvj.y;
        grad[j].z += gvj.z;
        grad[c].x -= gui.x + gvj.x;
        grad[c].y -= gui.y + gvj.y;
        grad[c].z -= gui.z + gvj.z;
    }
    for t in system.dihedrals() {
        let [i0, i1, i2, i3] = t.atoms();
        let p0 = coords[i0];
        let p1 = coords[i1];
        let p2 = coords[i2];
        let p3 = coords[i3];
        let b0 = Vec3 { x: p1.x - p0.x, y: p1.y - p0.y, z: p1.z - p0.z };
        let b1 = Vec3 { x: p2.x - p1.x, y: p2.y - p1.y, z: p2.z - p1.z };
        let b2 = Vec3 { x: p3.x - p2.x, y: p3.y - p2.y, z: p3.z - p2.z };
        let cross = |u: Vec3, v: Vec3| Vec3 {
            x: u.y * v.z - u.z * v.y,
            y: u.z * v.x - u.x * v.z,
            z: u.x * v.y - u.y * v.x,
        };
        let dot = |u: Vec3, v: Vec3| u.x * v.x + u.y * v.y + u.z * v.z;
        let n1 = cross(b0, b1);
        let n2 = cross(b1, b2);
        let nb1 = dot(b1, b1).sqrt().max(1.0e-12);
        let phi = dot(cross(n1, n2), Vec3 { x: b1.x / nb1, y: b1.y / nb1, z: b1.z / nb1 })
            .atan2(dot(n1, n2));
        let arg = (t.periodicity() as f64) * phi - t.phase();
        energy += t.force() * (1.0 + arg.cos());
        let de = -(t.periodicity() as f64) * t.force() * arg.sin();
        let n1_2 = dot(n1, n1).max(1.0e-16);
        let n2_2 = dot(n2, n2).max(1.0e-16);
        let b1_2 = dot(b1, b1).max(1.0e-16);
        let f0 = Vec3 { x: de * nb1 / n1_2 * n1.x, y: de * nb1 / n1_2 * n1.y, z: de * nb1 / n1_2 * n1.z };
        let f3 = Vec3 { x: -de * nb1 / n2_2 * n2.x, y: -de * nb1 / n2_2 * n2.y, z: -de * nb1 / n2_2 * n2.z };
        let c0 = -dot(b0, b1) / b1_2;
        let c2 = -dot(b2, b1) / b1_2;
        let s = Vec3 {
            x: c0 * f0.x - c2 * f3.x,
            y: c0 * f0.y - c2 * f3.y,
            z: c0 * f0.z - c2 * f3.z,
        };
        grad[i0].x -= f0.x; grad[i0].y -= f0.y; grad[i0].z -= f0.z;
        grad[i1].x += f0.x - s.x; grad[i1].y += f0.y - s.y; grad[i1].z += f0.z - s.z;
        grad[i2].x += f3.x + s.x; grad[i2].y += f3.y + s.y; grad[i2].z += f3.z + s.z;
        grad[i3].x -= f3.x; grad[i3].y -= f3.y; grad[i3].z -= f3.z;
    }

    // 2. Build 1-4 scale map
    let mut one_four = std::collections::HashMap::<(usize, usize), (f64, f64)>::new();
    for (pair, scee, scnb) in system.one_four_pairs() {
        let key = (pair[0].min(pair[1]), pair[0].max(pair[1]));
        one_four.insert(key, (scee, scnb));
    }
    let exclusions = system.exclusions();

    // 3. Optional PME engine built with effective charges
    let pme_info = match (box_vec, pme_cutoff) {
        (Some(bv), Some(rc)) => {
            let mut q_sys = system.clone();
            q_sys.set_charges(&q_eff)
                .map_err(|e| EnergyError::InvalidConfiguration(e.to_string()))?;
            let params = PmeParameters::for_box(
                &bv,
                rc,
                DEFAULT_EWALD_RTOL,
                DEFAULT_FOURIER_SPACING_ANGSTROM,
                DEFAULT_INTERPOLATION_ORDER,
            )?;
            let alpha = params.alpha_per_angstrom;
            let pme = PmeEngine::new(&q_sys, params)?;
            Some((pme, alpha, rc, bv))
        }
        _ => None,
    };

    // 4. Nonbonded pairs
    for i in 0..n {
        for j in (i + 1)..n {
            let (lam_lj, is_sc, excl_ab) = pair_lj_coupling(spec.roles[i], spec.roles[j], lambda);
            if excl_ab {
                continue;
            }
            let delta = match box_vec {
                Some(bv) => bv.displacement(coords[i], coords[j]),
                None => Vec3 {
                    x: coords[i].x - coords[j].x,
                    y: coords[i].y - coords[j].y,
                    z: coords[i].z - coords[j].z,
                },
            };
            let r2 = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
            if let Some(rc) = pme_cutoff {
                if r2 > rc * rc {
                    continue;
                }
            }
            let scale = one_four.get(&(i, j)).copied();
            if exclusions[i].contains(&j) && scale.is_none() {
                continue;
            }
            let (scee, scnb) = scale.unwrap_or((1.0, 1.0));
            let r = r2.sqrt().max(1.0e-8);
            let r_min = atoms[i].lennard_jones_radius() + atoms[j].lennard_jones_radius();
            let eps = (atoms[i].lennard_jones_epsilon() * atoms[j].lennard_jones_epsilon()).sqrt();
            let (e_lj, f_lj) = if is_sc {
                softcore_lj_pair(r2, r_min, eps, scnb, lam_lj, lambda.alpha_sc)
            } else if eps > 0.0 {
                let s6 = (r_min / r).powi(6);
                (
                    eps * (s6 * s6 - 2.0 * s6) / scnb,
                    12.0 * eps * (s6 - s6 * s6) / (scnb * r * r),
                )
            } else {
                (0.0, 0.0)
            };
            let qq = COULOMB * q_eff[i] * q_eff[j] / scee;
            let (e_c, f_c) = if let Some((_, alpha, _, _)) = &pme_info {
                if qq == 0.0 {
                    (0.0, 0.0)
                } else if scale.is_some() {
                    // PME excluded corrections subtract the full mesh erf(alpha r)/r term,
                    // so direct-space 1-4 uses bare scaled Coulomb qq_scaled / r.
                    (qq / r, -qq / (r * r * r))
                } else {
                    let ar = alpha * r;
                    let erfc_ar = erfc(ar);
                    let exp_ar = (-ar * ar).exp();
                    let e = qq * erfc_ar / r;
                    let dedr = -qq
                        * (erfc_ar / (r * r)
                            + 2.0 * alpha * exp_ar / (std::f64::consts::PI.sqrt() * r));
                    (e, dedr / r)
                }
            } else {
                (qq / r, -qq / (r * r * r))
            };
            energy += e_lj + e_c;
            let ff = f_lj + f_c;
            grad[i].x += ff * delta.x;
            grad[i].y += ff * delta.y;
            grad[i].z += ff * delta.z;
            grad[j].x -= ff * delta.x;
            grad[j].y -= ff * delta.y;
            grad[j].z -= ff * delta.z;
        }
    }

    // 5. PME long-range (reciprocal + self + excluded corrections + background)
    if let Some((mut pme, _, _, bv)) = pme_info {
        let mut pme_grad = vec![Vec3 { x: 0.0, y: 0.0, z: 0.0 }; n];
        let lr = pme.evaluate_into(coords, &bv, &mut pme_grad, true)?;
        energy += lr.energy;
        for i in 0..n {
            grad[i].x += pme_grad[i].x;
            grad[i].y += pme_grad[i].y;
            grad[i].z += pme_grad[i].z;
        }
    }

    // 6. Positional & overlay distance restraints
    for &(atom, ref_pos, k) in restraints {
        let dx = coords[atom].x - ref_pos.x;
        let dy = coords[atom].y - ref_pos.y;
        let dz = coords[atom].z - ref_pos.z;
        energy += k * (dx * dx + dy * dy + dz * dz);
        grad[atom].x += 2.0 * k * dx;
        grad[atom].y += 2.0 * k * dy;
        grad[atom].z += 2.0 * k * dz;
    }
    for &(i, j, r0, k) in dist_restraints {
        let dx = coords[i].x - coords[j].x;
        let dy = coords[i].y - coords[j].y;
        let dz = coords[i].z - coords[j].z;
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r0 == 0.0 {
            energy += k * (dx * dx + dy * dy + dz * dz);
            grad[i].x += 2.0 * k * dx;
            grad[i].y += 2.0 * k * dy;
            grad[i].z += 2.0 * k * dz;
            grad[j].x -= 2.0 * k * dx;
            grad[j].y -= 2.0 * k * dy;
            grad[j].z -= 2.0 * k * dz;
        } else if r > 1.0e-12 {
            let d = r - r0;
            energy += k * d * d;
            let f = 2.0 * k * d / r;
            grad[i].x += f * dx;
            grad[i].y += f * dy;
            grad[i].z += f * dz;
            grad[j].x -= f * dx;
            grad[j].y -= f * dy;
            grad[j].z -= f * dz;
        }
    }

    Ok((energy, grad))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glysys::{BuildOptions, SystemBuilder};

    #[test]
    fn cpu_alchemical_finite_difference_gradients_nonperiodic_and_pme() {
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
        // First verify pure single-molecule bonded + nonbonded FD gradient!
        let c0 = m_env.coordinates();
        let spec0 = AlchemicalSpec {
            roles: vec![AlchemicalRole::Environment; m_env.atom_count()],
            charges_a: m_env.atoms().iter().map(|a| a.charge()).collect(),
            charges_b: m_env.atoms().iter().map(|a| a.charge()).collect(),
        };
        let (e_ref, g_ref) = evaluate_alchemical_cpu(
            &m_env, &c0, &spec0, &AlchemicalLambda::state_a(), None, None, &[], &[],
        ).unwrap();
        let hh = 1.0e-6;
        let mut max_single = 0.0_f64;
        for at in 0..m_env.atom_count() {
            for ax in 0..3 {
                let mut cp = c0.clone(); let mut cm = c0.clone();
                match ax { 0 => { cp[at].x += hh; cm[at].x -= hh; } 1 => { cp[at].y += hh; cm[at].y -= hh; } _ => { cp[at].z += hh; cm[at].z -= hh; } }
                let (ep, _) = evaluate_alchemical_cpu(&m_env, &cp, &spec0, &AlchemicalLambda::state_a(), None, None, &[], &[]).unwrap();
                let (em, _) = evaluate_alchemical_cpu(&m_env, &cm, &spec0, &AlchemicalLambda::state_a(), None, None, &[], &[]).unwrap();
                let fd = (ep - em) / (2.0 * hh);
                let g = match ax { 0 => g_ref[at].x, 1 => g_ref[at].y, _ => g_ref[at].z };
                let err = (fd - g).abs();
                if err > 1.0e-4 {
                    eprintln!("SINGLE MISMATCH at={at} ({}) ax={ax} e={e_ref:.3} fd={fd:.6e} g={g:.6e} err={err:.3e}", m_env.atoms()[at].name());
                }
                max_single = max_single.max(err);
            }
        }
        assert!(max_single < 1.0e-4, "single mol FD err={max_single:.3e}");
        let mut sys = m_env.concat_disjoint(&m_env).unwrap().concat_disjoint(&m_env).unwrap();
        let m = m_env.atom_count();
        let mut coords = sys.coordinates();
        // Shift StateA (m..2m) so atom m is 0.5 A from Env atom 0; shift StateB (2m..3m) so StateB stays clear of Env.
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
        // Add mutual (StateA, StateB) exclusions.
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
            charges_b[i] *= 0.8;
        }
        let spec = AlchemicalSpec {
            roles,
            charges_a,
            charges_b,
        };
        let bv = BoxVectors::new(30.0, 30.0, 30.0).unwrap();
        let h = 1.0e-5;
        let test_atoms = [0usize, 1, m, m + 1, 2 * m, 2 * m + 1];
        // Test overlap r = 0.5 A with soft-core active (vdw_a in {0.0, 0.25, 0.5, 0.75}) so E stays finite
        // without f64 cancellation from pure r^-12 ~ 1e9 kcal/mol; also test hard-core endpoints at r = 2.0 A.
        let mut coords_far = coords.clone();
        for i in 0..m {
            coords_far[m + i].x += 5.0;
            coords_far[m + i].y += 5.0;
        }
        let cases: Vec<(&[Vec3], f64, &str)> = vec![
            (&coords_far, 0.0, "end_a_2A"),
            (&coords, 0.25, "overlap_0.5A"),
            (&coords, 0.5, "overlap_0.5A"),
            (&coords, 0.75, "overlap_0.5A"),
            (&coords, 1.0, "overlap_0.5A_decoupled_a"),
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
            let restraints = vec![(0usize, c_case[0], 1.5)];
            let dist_restraints = vec![(m, 2 * m, 0.0, 2.0), (m + 1, 2 * m + 1, 1.5, 1.0)];
            for mode in [None, Some((bv, 9.0))] {
                let (b_opt, rc_opt) = match mode {
                    Some((b, r)) => (Some(b), Some(r)),
                    None => (None, None),
                };
                let (e0, grad) = evaluate_alchemical_cpu(
                    &sys,
                    c_case,
                    &spec,
                    &lam,
                    b_opt,
                    rc_opt,
                    &restraints,
                    &dist_restraints,
                )
                .unwrap();
                assert!(e0.is_finite());
                let mut max_err = 0.0_f64;
                for &at in &test_atoms {
                    for ax in 0..3 {
                        let mut cp = c_case.to_vec();
                        let mut cm = c_case.to_vec();
                        match ax {
                            0 => { cp[at].x += h; cm[at].x -= h; }
                            1 => { cp[at].y += h; cm[at].y -= h; }
                            _ => { cp[at].z += h; cm[at].z -= h; }
                        }
                        let (ep, _) = evaluate_alchemical_cpu(
                            &sys,
                            &cp,
                            &spec,
                            &lam,
                            b_opt,
                            rc_opt,
                            &restraints,
                            &dist_restraints,
                        )
                        .unwrap();
                        let (em, _) = evaluate_alchemical_cpu(
                            &sys,
                            &cm,
                            &spec,
                            &lam,
                            b_opt,
                            rc_opt,
                            &restraints,
                            &dist_restraints,
                        )
                        .unwrap();
                        let fd = (ep - em) / (2.0 * h);
                        let g = match ax {
                            0 => grad[at].x,
                            1 => grad[at].y,
                            _ => grad[at].z,
                        };
                        let abs_err = (fd - g).abs();
                        if abs_err > 1.0e-5 {
                            eprintln!("MISMATCH {label} at={at} ax={ax} lam={lam_s} pme={} e0={e0:.2} fd={fd:.6e} g={g:.6e} abs={abs_err:.3e}", mode.is_some());
                        }
                        max_err = max_err.max(abs_err);
                    }
                }
                assert!(
                    max_err < 1.0e-5,
                    "FD err={max_err:.3e} {label} lam={lam_s} pme={}",
                    mode.is_some()
                );
            }
        }
    }
}
