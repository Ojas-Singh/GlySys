//! CMAP corrections (ff19SB) and virtual sites (four-site water).
//!
//! A CMAP grid gives the energy at (phi, psi) grid points; between them the
//! energy is the bicubic interpolant of the values and of derivatives taken
//! from periodic cubic splines through the grid, as OpenMM's
//! `CMAPTorsionForce` (and Amber's and CHARMM's CMAP) compute it. A virtual
//! site sits at a fixed linear combination of three atoms; its force is
//! handed to them in proportion to the weights.

use glysys::{ParameterizedSystem, Vec3};

use crate::pbc::dihedral_with_gradient;

/// Bicubic coefficients of every patch of every grid of a system.
#[derive(Debug, Clone)]
pub struct CmapTables {
    grids: Vec<Grid>,
}

#[derive(Debug, Clone)]
struct Grid {
    size: usize,
    delta: f64,
    /// Per patch (phi index i, psi index j) at `i + size * j`: the coefficient
    /// of t^a u^b at `4 * a + b`, with t and u the fractions of the patch.
    patches: Vec<[f64; 16]>,
}

impl CmapTables {
    /// `None` for a system without CMAP terms.
    pub fn new(system: &ParameterizedSystem) -> Option<Self> {
        if system.cmaps().is_empty() {
            return None;
        }
        Some(Self {
            grids: system
                .cmap_grids()
                .iter()
                .map(|grid| Grid::new(grid.resolution(), grid.values()))
                .collect(),
        })
    }

    /// Total CMAP energy (kcal/mol); with `gradient`, adds `weight` times its
    /// derivative to every atom `include` accepts.
    pub fn evaluate(
        &self,
        system: &ParameterizedSystem,
        coordinates: &[Vec3],
        mut gradient: Option<(&mut [Vec3], f64)>,
        include: impl Fn(&[usize; 5]) -> bool,
    ) -> f64 {
        let mut energy = 0.0;
        for cmap in system.cmaps() {
            let atoms = cmap.atoms();
            if !include(&atoms) {
                continue;
            }
            let p = atoms.map(|atom| coordinates[atom]);
            let (phi, phi_gradient) = dihedral_with_gradient(p[0], p[1], p[2], p[3]);
            let (psi, psi_gradient) = dihedral_with_gradient(p[1], p[2], p[3], p[4]);
            let (value, d_phi, d_psi) = self.grids[cmap.grid()].value(phi, psi);
            energy += value;
            if let Some((gradient, weight)) = gradient.as_mut() {
                for (local, atom) in atoms[..4].iter().enumerate() {
                    add(&mut gradient[*atom], phi_gradient[local], *weight * d_phi);
                }
                for (local, atom) in atoms[1..].iter().enumerate() {
                    add(&mut gradient[*atom], psi_gradient[local], *weight * d_psi);
                }
            }
        }
        energy
    }
}

impl Grid {
    fn new(size: usize, values: &[f64]) -> Self {
        // `values[size * i + j]` is at phi_i = -pi + i delta, psi_j likewise
        // (phi the slower index, as in CHARMM's and Amber's files).
        let energy = |i: usize, j: usize| values[size * (i % size) + (j % size)];
        let delta = std::f64::consts::TAU / size as f64;
        let mut d_phi = vec![0.0; size * size];
        let mut d_psi = vec![0.0; size * size];
        let mut d_cross = vec![0.0; size * size];
        for j in 0..size {
            let along = (0..size).map(|i| energy(i, j)).collect::<Vec<_>>();
            for (i, d) in periodic_spline_derivatives(&along, delta)
                .into_iter()
                .enumerate()
            {
                d_phi[i + size * j] = d;
            }
        }
        for i in 0..size {
            let along = (0..size).map(|j| energy(i, j)).collect::<Vec<_>>();
            for (j, d) in periodic_spline_derivatives(&along, delta)
                .into_iter()
                .enumerate()
            {
                d_psi[i + size * j] = d;
            }
        }
        for j in 0..size {
            let along = (0..size).map(|i| d_psi[i + size * j]).collect::<Vec<_>>();
            for (i, d) in periodic_spline_derivatives(&along, delta)
                .into_iter()
                .enumerate()
            {
                d_cross[i + size * j] = d;
            }
        }
        let mut patches = Vec::with_capacity(size * size);
        for j in 0..size {
            for i in 0..size {
                // corners counter-clockwise from (i, j), as Numerical
                // Recipes' bcucof takes them
                let corners = [
                    (i, j),
                    ((i + 1) % size, j),
                    ((i + 1) % size, (j + 1) % size),
                    (i, (j + 1) % size),
                ];
                let mut x = [0.0; 16];
                for (k, &(a, b)) in corners.iter().enumerate() {
                    x[k] = energy(a, b);
                    x[k + 4] = d_phi[a + size * b] * delta;
                    x[k + 8] = d_psi[a + size * b] * delta;
                    x[k + 12] = d_cross[a + size * b] * delta * delta;
                }
                let mut coefficients = [0.0; 16];
                for (row, coefficient) in coefficients.iter_mut().enumerate() {
                    *coefficient = (0..16)
                        .map(|column| f64::from(BICUBIC[row][column]) * x[column])
                        .sum();
                }
                patches.push(coefficients);
            }
        }
        Self {
            size,
            delta,
            patches,
        }
    }

    /// Energy and its derivatives in phi and psi (radians).
    fn value(&self, phi: f64, psi: f64) -> (f64, f64, f64) {
        let locate = |angle: f64| {
            let mut offset = (angle + std::f64::consts::PI) / self.delta;
            offset -= (offset / self.size as f64).floor() * self.size as f64;
            let index = (offset.floor() as usize).min(self.size - 1);
            (index, offset - index as f64)
        };
        let (i, t) = locate(phi);
        let (j, u) = locate(psi);
        let c = &self.patches[i + self.size * j];
        let (mut energy, mut d_t, mut d_u) = (0.0, 0.0, 0.0);
        for a in (0..4).rev() {
            let row = |b: usize| c[4 * a + b];
            energy = t * energy + ((row(3) * u + row(2)) * u + row(1)) * u + row(0);
            d_t = u * d_t + (3.0 * c[12 + a] * t + 2.0 * c[8 + a]) * t + c[4 + a];
            d_u = t * d_u + (3.0 * row(3) * u + 2.0 * row(2)) * u + row(1);
        }
        (energy, d_t / self.delta, d_u / self.delta)
    }
}

/// Numerical Recipes' bicubic weight matrix (bcucof): coefficients from the
/// corner values, first derivatives and cross derivative.
const BICUBIC: [[i8; 16]; 16] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    [-3, 0, 0, 3, 0, 0, 0, 0, -2, 0, 0, -1, 0, 0, 0, 0],
    [2, 0, 0, -2, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, -3, 0, 0, 3, 0, 0, 0, 0, -2, 0, 0, -1],
    [0, 0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 0, 1, 0, 0, 1],
    [-3, 3, 0, 0, -2, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, -3, 3, 0, 0, -2, -1, 0, 0],
    [9, -9, 9, -9, 6, 3, -3, -6, 6, -6, -3, 3, 4, 2, 1, 2],
    [-6, 6, -6, 6, -4, -2, 2, 4, -3, 3, 3, -3, -2, -1, -1, -2],
    [2, -2, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 1, 1, 0, 0],
    [-6, 6, -6, 6, -3, -3, 3, 3, -4, 4, 2, -2, -2, -2, -1, -1],
    [4, -4, 4, -4, 2, 2, -2, -2, 2, -2, -2, 2, 1, 1, 1, 1],
];

/// First derivatives at the knots of the periodic cubic spline through
/// `values` (knots `spacing` apart, the last joining the first).
fn periodic_spline_derivatives(values: &[f64], spacing: f64) -> Vec<f64> {
    let n = values.len();
    // second derivatives m: m[k-1] + 4 m[k] + m[k+1] = 6 (y[k+1] - 2 y[k] + y[k-1]) / h^2,
    // a cyclic tridiagonal system, solved by dense elimination (n is 24)
    let mut matrix = vec![vec![0.0; n + 1]; n];
    for k in 0..n {
        let (previous, next) = ((k + n - 1) % n, (k + 1) % n);
        matrix[k][k] += 4.0;
        matrix[k][previous] += 1.0;
        matrix[k][next] += 1.0;
        matrix[k][n] =
            6.0 * (values[next] - 2.0 * values[k] + values[previous]) / (spacing * spacing);
    }
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))
            .expect("non-empty");
        matrix.swap(column, pivot);
        let pivot_row = matrix[column].clone();
        for (row, values) in matrix.iter_mut().enumerate() {
            let factor = values[column] / pivot_row[column];
            if row != column && factor != 0.0 {
                for (value, above) in values[column..].iter_mut().zip(&pivot_row[column..]) {
                    *value -= factor * above;
                }
            }
        }
    }
    let second = (0..n)
        .map(|k| matrix[k][n] / matrix[k][k])
        .collect::<Vec<_>>();
    // slope at the start of each interval
    (0..n)
        .map(|k| {
            let next = (k + 1) % n;
            (values[next] - values[k]) / spacing - spacing * (2.0 * second[k] + second[next]) / 6.0
        })
        .collect()
}

fn add(target: &mut Vec3, vector: Vec3, factor: f64) {
    target.x += factor * vector.x;
    target.y += factor * vector.y;
    target.z += factor * vector.z;
}

/// The coordinates with every virtual site placed from its atoms, or `None`
/// when the system has no virtual sites.
pub fn place_virtual_sites(
    system: &ParameterizedSystem,
    coordinates: &[Vec3],
) -> Option<Vec<Vec3>> {
    if system.virtual_sites().is_empty() || coordinates.len() != system.atom_count() {
        return None;
    }
    let mut placed = coordinates.to_vec();
    for site in system.virtual_sites() {
        placed[site.site()] = site.position(coordinates);
    }
    Some(placed)
}

/// Hand the gradient on every virtual site to its atoms (weights times the
/// site's gradient) and clear it on the site: the derivative with respect to
/// the atoms the site follows.
pub fn spread_virtual_site_gradient(system: &ParameterizedSystem, gradient: &mut [Vec3]) {
    for site in system.virtual_sites() {
        let on_site = gradient[site.site()];
        for (atom, weight) in site.atoms().into_iter().zip(site.weights()) {
            add(&mut gradient[atom], on_site, weight);
        }
        gradient[site.site()] = Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spline_derivatives_of_a_sine_are_its_cosine() {
        let n = 24;
        let h = std::f64::consts::TAU / n as f64;
        let values = (0..n).map(|k| (k as f64 * h).sin()).collect::<Vec<_>>();
        for (k, d) in periodic_spline_derivatives(&values, h)
            .into_iter()
            .enumerate()
        {
            assert!((d - (k as f64 * h).cos()).abs() < 2e-3, "{k}: {d}");
        }
    }

    #[test]
    fn bicubic_patches_reproduce_the_grid_and_their_derivatives() {
        let n = 24;
        let h = std::f64::consts::TAU / n as f64;
        let f = |phi: f64, psi: f64| {
            1.3 * phi.sin() + 0.4 * (2.0 * psi).cos() + 0.2 * (phi + psi).sin()
        };
        let mut values = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                let (phi, psi) = (
                    -std::f64::consts::PI + i as f64 * h,
                    -std::f64::consts::PI + j as f64 * h,
                );
                values[n * i + j] = f(phi, psi);
            }
        }
        let grid = Grid::new(n, &values);
        for (i, j) in [(0, 0), (5, 17), (23, 23), (12, 3)] {
            let (phi, psi) = (
                -std::f64::consts::PI + i as f64 * h,
                -std::f64::consts::PI + j as f64 * h,
            );
            assert!((grid.value(phi, psi).0 - values[n * i + j]).abs() < 1e-12);
        }
        // the interpolant is smooth and close to the function between points
        let (phi, psi, step) = (0.4321, -2.1234, 1e-6);
        let (e, dphi, dpsi) = grid.value(phi, psi);
        assert!((e - f(phi, psi)).abs() < 2e-3);
        let numeric_phi =
            (grid.value(phi + step, psi).0 - grid.value(phi - step, psi).0) / (2.0 * step);
        let numeric_psi =
            (grid.value(phi, psi + step).0 - grid.value(phi, psi - step).0) / (2.0 * step);
        assert!((dphi - numeric_phi).abs() < 1e-6, "{dphi} {numeric_phi}");
        assert!((dpsi - numeric_psi).abs() < 1e-6, "{dpsi} {numeric_psi}");
        // periodic: -pi and pi are the same point
        let a = grid.value(std::f64::consts::PI - 1e-12, 0.1).0;
        let b = grid.value(-std::f64::consts::PI, 0.1).0;
        assert!((a - b).abs() < 1e-9);
    }
}
