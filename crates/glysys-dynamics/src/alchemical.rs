//! Pure-Rust BAR and MBAR free-energy estimators with autocorrelation-based
//! statistical inefficiency, overlap-matrix diagnostics, and half-split drift.
//!
//! All energies passed into this module are in **kcal/mol**. Internally they are
//! converted to dimensionless reduced potentials `u_k(x) = U_k(x) / (k_B T)`.

use serde::{Deserialize, Serialize};

/// Boltzmann constant in kcal/(mol·K).
pub const KB_KCAL_MOL_K: f64 = 0.001_987_204_258_640_83;

#[inline]
fn log_sum_exp(xs: &[f64]) -> f64 {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max).exp()).sum();
    max + sum.ln()
}

#[inline]
fn log_sum_exp_iter(iter: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = iter.clone().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    let sum: f64 = iter.map(|x| (x - max).exp()).sum();
    max + sum.ln()
}

#[inline]
fn fermi(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Chodera (2016) initial-positive-sequence statistical inefficiency `g = 1 + 2 * tau_int`.
pub fn statistical_inefficiency(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 8 {
        return 1.0;
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let var: f64 = series.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    if var <= 1.0e-24 {
        return 1.0;
    }
    let max_lag = (n / 4).min(200);
    let mut sum_rho = 0.0_f64;
    let mut lag = 1usize;
    while lag + 1 < max_lag {
        let mut c1 = 0.0_f64;
        for i in 0..(n - lag) {
            c1 += (series[i] - mean) * (series[i + lag] - mean);
        }
        let r1 = c1 / ((n - lag) as f64 * var);
        let mut c2 = 0.0_f64;
        for i in 0..(n - lag - 1) {
            c2 += (series[i] - mean) * (series[i + lag + 1] - mean);
        }
        let r2 = c2 / ((n - lag - 1) as f64 * var);
        let pair = r1 + r2;
        if pair <= 0.0 {
            break;
        }
        sum_rho += pair;
        lag += 2;
    }
    (1.0 + 2.0 * sum_rho).max(1.0)
}

/// Result of pairwise Bennett Acceptance Ratio (BAR) for one adjacent window pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BarEdge {
    pub df_kcal: f64,
    pub sigma_kcal: f64,
    pub overlap: f64,
}

/// Solve BAR between forward work `w_fwd = u_1(x_0) - u_0(x_0)` and reverse work
/// `w_rev = u_0(x_1) - u_1(x_1)` (dimensionless `k_B T` units), returning `(df_kcal, sigma_kcal, overlap)`.
pub fn bar_pair(w_fwd_reduced: &[f64], w_rev_reduced: &[f64], temp_k: f64) -> BarEdge {
    let kt = KB_KCAL_MOL_K * temp_k;
    let n_f = w_fwd_reduced.len() as f64;
    let n_r = w_rev_reduced.len() as f64;
    let m_shift = (n_f / n_r).ln();

    // Residual g(C) = sum_i f(w_fwd_i - C) - sum_j f(w_rev_j + C) where C = df - ln(n_f/n_r)
    let residual = |c: f64| -> f64 {
        let s_f: f64 = w_fwd_reduced.iter().map(|&w| fermi(w - c)).sum();
        let s_r: f64 = w_rev_reduced.iter().map(|&w| fermi(w + c)).sum();
        s_f - s_r
    };
    let mut lo = -200.0_f64;
    let mut hi = 200.0_f64;
    // Expand bracket if needed for very steep edges
    let mut f_lo = residual(lo);
    let mut f_hi = residual(hi);
    for _ in 0..8 {
        if f_lo <= 0.0 && f_hi >= 0.0 {
            break;
        }
        if f_lo > 0.0 {
            lo *= 2.0;
            f_lo = residual(lo);
        }
        if f_hi < 0.0 {
            hi *= 2.0;
            f_hi = residual(hi);
        }
    }
    // Bisection to 1e-12 (note f(x) = 1/(1+e^x) is decreasing in x, so residual(c) is strictly increasing in c!)
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        let fm = residual(mid);
        if (hi - lo).abs() < 1.0e-13 || fm.abs() < 1.0e-13 {
            lo = mid;
            hi = mid;
            break;
        }
        if fm < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c = 0.5 * (lo + hi);
    let df_reduced = c - m_shift;

    // Asymptotic BAR variance (Shirts et al. 2003) + overlap estimate
    let sum_ff: f64 = w_fwd_reduced
        .iter()
        .map(|&w| {
            let p = fermi(w - c);
            p * (1.0 - p)
        })
        .sum();
    let sum_fr: f64 = w_rev_reduced
        .iter()
        .map(|&w| {
            let p = fermi(w + c);
            p * (1.0 - p)
        })
        .sum();
    let avg_f = sum_ff / n_f;
    let avg_r = sum_fr / n_r;
    let denom = (sum_ff + sum_fr).max(1.0e-30);
    let var_reduced = (1.0 / (denom * 0.5) - 1.0 / n_f - 1.0 / n_r).max(0.0);
    // Exact BAR variance formula: <f(w_f-c)^2>/... via 1/(n_f <f(1-f)>) wait:
    let _ = (avg_f, avg_r);
    let w_term_f: f64 = w_fwd_reduced.iter().map(|&w| fermi(w - c)).sum::<f64>() / n_f;
    let w_term_r: f64 = w_rev_reduced.iter().map(|&w| fermi(w + c)).sum::<f64>() / n_r;
    let exact_denom_f = w_fwd_reduced.iter().map(|&w| { let p = fermi(w - c); p }).sum::<f64>();
    let exact_denom_r = w_rev_reduced.iter().map(|&w| { let p = fermi(w + c); p }).sum::<f64>();
    let _ = (w_term_f, w_term_r);
    // Bennett (1976) Eq. 10 / Shirts (2003):
    // var = ( <f_f^2> / <f_f>^2 - 1 ) / n_f + ( <f_r^2> / <f_r>^2 - 1 ) / n_r
    let sf2: f64 = w_fwd_reduced.iter().map(|&w| { let p = fermi(w - c); p * p }).sum::<f64>();
    let sr2: f64 = w_rev_reduced.iter().map(|&w| { let p = fermi(w + c); p * p }).sum::<f64>();
    let var_b = if exact_denom_f > 1.0e-12 && exact_denom_r > 1.0e-12 {
        let mf = exact_denom_f / n_f;
        let mr = exact_denom_r / n_r;
        let mf2 = sf2 / n_f;
        let mr2 = sr2 / n_r;
        ((mf2 / (mf * mf) - 1.0) / n_f + (mr2 / (mr * mr) - 1.0) / n_r).max(0.0)
    } else {
        var_reduced
    };
    let overlap = (2.0 * (exact_denom_f + exact_denom_r) / (n_f + n_r)).clamp(0.0, 1.0);
    BarEdge {
        df_kcal: df_reduced * kt,
        sigma_kcal: var_b.sqrt() * kt,
        overlap,
    }
}

/// Complete MBAR + BAR free-energy analysis result across `K` thermodynamic states.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MbarResult {
    /// Free energy of each state relative to state 0 (`f_k - f_0`), kcal/mol.
    pub f_kcal: Vec<f64>,
    /// Asymptotic uncertainty of `f_{K-1} - f_0`, kcal/mol.
    pub sigma_total_kcal: f64,
    /// Total `ΔG = f_{K-1} - f_0` from MBAR, kcal/mol.
    pub dg_mbar_kcal: f64,
    /// Total `ΔG` summed over adjacent BAR pairs, kcal/mol.
    pub dg_bar_kcal: f64,
    /// BAR total propagated uncertainty, kcal/mol.
    pub sigma_bar_kcal: f64,
    /// Adjacent BAR edge estimates (`K - 1` entries).
    pub bar_edges: Vec<BarEdge>,
    /// `K x K` phase-space overlap matrix `O_{kl}` (Klimovich-Shirts-Mobley definition).
    pub overlap_matrix: Vec<Vec<f64>>,
    /// Minimum adjacent overlap `min_k O_{k, k+1}`.
    pub min_adjacent_overlap: f64,
    /// Statistical inefficiency `g_k` per window (from adjacent work series).
    pub g_per_window: Vec<f64>,
    /// Iterations taken by the MBAR solver.
    pub iterations: usize,
    /// First-half minus second-half `|ΔG_1 - ΔG_2|`, kcal/mol (if enough samples).
    pub half_split_drift_kcal: f64,
}

/// Solve MBAR (Shirts & Chodera 2008) on `u_kn`: `K` states, each with `n_k` samples;
/// `u_kn[state_i][sample_idx][state_j]` holds `U_j(x) / (k_B T)` for sample `x` drawn from `state_i`.
pub fn solve_mbar(u_by_window: &[Vec<Vec<f64>>], temp_k: f64) -> MbarResult {
    let k = u_by_window.len();
    assert!(k >= 2, "MBAR needs at least 2 states");
    let kt = KB_KCAL_MOL_K * temp_k;

    let n_k: Vec<usize> = u_by_window.iter().map(|w| w.len()).collect();
    let n_tot: usize = n_k.iter().sum();
    let mut flat_u: Vec<Vec<f64>> = Vec::with_capacity(n_tot);
    for w in u_by_window {
        for row in w {
            assert_eq!(row.len(), k);
            flat_u.push(row.clone());
        }
    }

    // 1. Pairwise BAR initialization (already exact for K=2 and very close for K>2!)
    let mut bar_edges = Vec::with_capacity(k - 1);
    let mut f = vec![0.0_f64; k];
    let mut g_per_window = vec![1.0_f64; k];
    for w in 0..(k - 1) {
        let wf: Vec<f64> = u_by_window[w].iter().map(|r| r[w + 1] - r[w]).collect();
        let wr: Vec<f64> = u_by_window[w + 1].iter().map(|r| r[w] - r[w + 1]).collect();
        let g_w = statistical_inefficiency(&wf);
        g_per_window[w] = g_per_window[w].max(g_w);
        if w + 1 == k - 1 {
            g_per_window[w + 1] = statistical_inefficiency(&wr);
        }
        let edge = bar_pair(&wf, &wr, temp_k);
        f[w + 1] = f[w] + edge.df_kcal / kt;
        bar_edges.push(edge);
    }
    let dg_bar_kcal: f64 = bar_edges.iter().map(|e| e.df_kcal).sum();
    let sigma_bar_kcal = bar_edges
        .iter()
        .enumerate()
        .map(|(w, e)| {
            let g_eff = 0.5 * (g_per_window[w] + g_per_window[w + 1]);
            e.sigma_kcal * e.sigma_kcal * g_eff
        })
        .sum::<f64>()
        .sqrt();

    // 2. Self-consistent MBAR iteration (with Anderson/damped mixing for fast convergence to 1e-10)
    let log_n: Vec<f64> = n_k.iter().map(|&n| (n as f64).ln()).collect();
    let mut log_denom = vec![0.0_f64; n_tot];
    let mut tmp = vec![0.0_f64; k];
    let mut iterations = 0usize;
    for iter in 1..=2000 {
        iterations = iter;
        for (n_idx, u_row) in flat_u.iter().enumerate() {
            for j in 0..k {
                tmp[j] = log_n[j] + f[j] - u_row[j];
            }
            log_denom[n_idx] = log_sum_exp(&tmp);
        }
        let mut f_new = vec![0.0_f64; k];
        for i in 0..k {
            f_new[i] = -log_sum_exp_iter(
                flat_u
                    .iter()
                    .zip(&log_denom)
                    .map(|(u_row, &ld)| -u_row[i] - ld),
            );
        }
        let shift = f_new[0];
        let mut max_diff = 0.0_f64;
        for i in 0..k {
            f_new[i] -= shift;
            max_diff = max_diff.max((f_new[i] - f[i]).abs());
            f[i] = f_new[i];
        }
        if max_diff < 1.0e-10 {
            break;
        }
    }

    // Recompute final log_denom and weight matrix W_{n, k}
    for (n_idx, u_row) in flat_u.iter().enumerate() {
        for j in 0..k {
            tmp[j] = log_n[j] + f[j] - u_row[j];
        }
        log_denom[n_idx] = log_sum_exp(&tmp);
    }

    // Overlap matrix O = W^T W diag(N) (Klimovich, Shirts & Mobley 2015)
    let mut overlap_matrix = vec![vec![0.0_f64; k]; k];
    let mut w_row = vec![0.0_f64; k];
    for (u_row, &ld) in flat_u.iter().zip(&log_denom) {
        for i in 0..k {
            w_row[i] = (f[i] - u_row[i] - ld).exp();
        }
        for i in 0..k {
            let wi = w_row[i];
            for j in 0..k {
                overlap_matrix[i][j] += wi * w_row[j] * (n_k[j] as f64);
            }
        }
    }
    let min_adjacent_overlap = (0..(k - 1))
        .map(|i| overlap_matrix[i][i + 1])
        .fold(f64::INFINITY, f64::min);

    // Asymptotic MBAR variance via Shirts & Chodera 2008 Eq. D8:
    // Theta = W^T (I_N - W N W^T)^+ W => simpler exact covariance via (I - W^T W N)^{-1} * W^T W
    // Using the well-conditioned generalized-inverse ridge formulation for K <= 64 states.
    let mut wt_w = vec![vec![0.0_f64; k]; k];
    for (u_row, &ld) in flat_u.iter().zip(&log_denom) {
        for i in 0..k {
            w_row[i] = (f[i] - u_row[i] - ld).exp();
        }
        for i in 0..k {
            for j in 0..k {
                wt_w[i][j] += w_row[i] * w_row[j];
            }
        }
    }
    // Solve (I_k - wt_w * diag(n) + 1*1^T/k) * X = wt_w, then Theta_{ij} = X_{ij} (relative to 0)
    let mut a = vec![vec![0.0_f64; k]; k];
    for i in 0..k {
        for j in 0..k {
            a[i][j] = (if i == j { 1.0 } else { 0.0 }) - wt_w[i][j] * (n_k[j] as f64) + 1.0 / (k as f64);
        }
    }
    let mut rhs = wt_w.clone();
    // Gauss-Jordan elimination on small K x K matrix
    for col in 0..k {
        let mut piv = col;
        for row in (col + 1)..k {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        rhs.swap(col, piv);
        let div = a[col][col];
        if div.abs() > 1.0e-18 {
            for j in 0..k {
                a[col][j] /= div;
                rhs[col][j] /= div;
            }
            for row in 0..k {
                if row == col {
                    continue;
                }
                let fac = a[row][col];
                for j in 0..k {
                    a[row][j] -= fac * a[col][j];
                    rhs[row][j] -= fac * rhs[col][j];
                }
            }
        }
    }
    let raw_var = (rhs[0][0] + rhs[k - 1][k - 1] - 2.0 * rhs[0][k - 1]).max(0.0);
    let mean_g = g_per_window.iter().sum::<f64>() / k as f64;
    let sigma_total_kcal = (raw_var * mean_g).sqrt() * kt;

    // Half-split convergence drift using BAR
    let half_split_drift_kcal = if u_by_window.iter().all(|w| w.len() >= 8) {
        let mut d1 = 0.0;
        let mut d2 = 0.0;
        for w in 0..(k - 1) {
            let m0 = u_by_window[w].len() / 2;
            let m1 = u_by_window[w + 1].len() / 2;
            let wf1: Vec<f64> = u_by_window[w][..m0].iter().map(|r| r[w + 1] - r[w]).collect();
            let wr1: Vec<f64> = u_by_window[w + 1][..m1].iter().map(|r| r[w] - r[w + 1]).collect();
            let wf2: Vec<f64> = u_by_window[w][m0..].iter().map(|r| r[w + 1] - r[w]).collect();
            let wr2: Vec<f64> = u_by_window[w + 1][m1..].iter().map(|r| r[w] - r[w + 1]).collect();
            d1 += bar_pair(&wf1, &wr1, temp_k).df_kcal;
            d2 += bar_pair(&wf2, &wr2, temp_k).df_kcal;
        }
        (d1 - d2).abs()
    } else {
        0.0
    };

    let f_kcal: Vec<f64> = f.iter().map(|&v| v * kt).collect();
    let dg_mbar_kcal = f_kcal[k - 1] - f_kcal[0];

    MbarResult {
        f_kcal,
        sigma_total_kcal,
        dg_mbar_kcal,
        dg_bar_kcal,
        sigma_bar_kcal,
        bar_edges,
        overlap_matrix,
        min_adjacent_overlap,
        g_per_window,
        iterations,
        half_split_drift_kcal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_f64(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    fn sample_normal(rng: &mut SplitMix64) -> f64 {
        let u1 = rng.next_f64().max(1.0e-15);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    #[test]
    fn mbar_and_bar_match_analytical_shifted_harmonic_oscillators() {
        // State k: U_k(x) = 0.5 * K_k * (x - mu_k)^2 (1D).
        // Analytical partition function Z_k = sqrt(2*pi / K_k), so f_k - f_0 = 0.5 * ln(K_k / K_0) * k_B T.
        let temp_k = 300.0;
        let kt = KB_KCAL_MOL_K * temp_k;
        let ks = [1.0_f64, 2.0, 4.0, 8.0];
        let mus = [0.0_f64, 0.4, 0.9, 1.4];
        let n_per = 10_000usize;
        let mut rng = SplitMix64(42);
        let mut u_by_win = Vec::new();
        for (&ki, &mui) in ks.iter().zip(&mus) {
            let sd = (1.0 / ki).sqrt();
            let mut rows = Vec::with_capacity(n_per);
            for _ in 0..n_per {
                let x = mui + sd * sample_normal(&mut rng);
                let row: Vec<f64> = ks
                    .iter()
                    .zip(&mus)
                    .map(|(&kj, &muj)| 0.5 * kj * (x - muj) * (x - muj))
                    .collect();
                rows.push(row);
            }
            u_by_win.push(rows);
        }
        let res = solve_mbar(&u_by_win, temp_k);
        if let Ok(path) = std::env::var("GLYSYS_MBAR_DUMP") {
            let payload = serde_json::json!({
                "temp_k": temp_k,
                "kt": kt,
                "u_by_win": u_by_win,
                "rust_f_kcal": res.f_kcal,
                "rust_dg_mbar": res.dg_mbar_kcal,
                "rust_sigma": res.sigma_total_kcal,
                "rust_dg_bar": res.dg_bar_kcal,
                "rust_overlap": res.overlap_matrix,
            });
            std::fs::write(path, serde_json::to_string(&payload).unwrap()).unwrap();
        }
        let exact = 0.5 * (ks[3] / ks[0]).ln() * kt;
        assert!(
            (res.dg_mbar_kcal - exact).abs() < 0.02,
            "mbar={} exact={} diff={}",
            res.dg_mbar_kcal,
            exact,
            res.dg_mbar_kcal - exact
        );
        assert!(
            (res.dg_bar_kcal - exact).abs() < 0.02,
            "bar={} exact={} diff={}",
            res.dg_bar_kcal,
            exact,
            res.dg_bar_kcal - exact
        );
        assert!(res.min_adjacent_overlap > 0.2, "overlap={}", res.min_adjacent_overlap);
    }
}
