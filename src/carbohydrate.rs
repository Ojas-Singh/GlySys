//! Carbohydrate residues identified from their atoms, not their names.
//!
//! A residue's heavy-atom graph and the configuration of its stereocentres,
//! read from the coordinates, select the GLYCAM residue type; the bonds it
//! makes to other residues select the linkage form.  Atoms that are not part
//! of the GLYCAM residue split off as the GLYCAM residue for an aglycone
//! (`ROH`, `OME`) or an O-substituent (`SO3`, `MEX`, `ACX`).  Residue and atom
//! names are only a tie-breaker, so a CCD, CHARMM or GLYCAM-named input and
//! an input whose names contradict its coordinates all resolve the same way.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::forcefield::{Template, TemplateSet};
use crate::model::Vec3;
use crate::pdb::PdbResidue;

/// Stereocentres where the GLYCAM library's own coordinates contradict the
/// residue they name, found by reading every template with crabWURCS, and
/// left as they are: an input with the library's configuration there is
/// reported.  (residue suffix, atom, what an input with the library's
/// configuration is)
const LIBRARY_STEREO_ERRORS: &[(&str, &str, &str)] = &[];

/// Stereocentres the GLYCAM library builds inverted and GlySys corrects.
/// GLYCAM-Web's galactofuranose forms (`xLU` beta, `xLD` alpha) have C5 in the
/// L-altro configuration and C1 anomeric relative to that wrong C5, so the
/// residue it builds for beta-D-Galf is beta-L-altrofuranose: relative to the
/// residue named, C1 and C5 are both inverted (crabWURCS reads the library
/// coordinates as LAltf).  Its beta-D-glucosamine (`xYn`, charged differently
/// from the alpha `xYN`) is built with C1 alpha.  The templates are corrected
/// when they are loaded ([`correct_library_stereochemistry`]); an input with
/// the library's configuration (anything GLYCAM-Web built) is rebuilt from the
/// corrected template when it carries the GLYCAM name
/// ([`rebuild_glycam_web_residues`]) and refused otherwise, as it cannot be
/// inverted in place.  (residue suffix, centre, the two neighbours kept in place)
pub(crate) const CORRECTED_CENTRES: &[(&str, &str, [&str; 2])] = &[
    ("LU", "C5", ["C4", "C6"]),
    ("LU", "C1", ["O4", "C2"]),
    ("LD", "C5", ["C4", "C6"]),
    ("LD", "C1", ["O4", "C2"]),
    ("Yn", "C1", ["O5", "C2"]),
];

/// How a residue GLYCAM-Web built from the uncorrected library is recognised
/// and rebuilt: (residue suffix, the centre whose library configuration marks
/// it, with the three atoms its handedness is read from; the ring atoms the
/// corrected template is superposed on).  For the galactofuranoses that is C5
/// (GLYCAM-Web places C1 by the linkage, so its builds are wrong at C5 alone),
/// for glucosamine C1.
const GLYCAM_WEB_MARKERS: &[(&str, &str, [&str; 3], &[&str])] = &[
    (
        "LU",
        "C5",
        ["C4", "C6", "O5"],
        &["C1", "C2", "C3", "C4", "O4"],
    ),
    (
        "LD",
        "C5",
        ["C4", "C6", "O5"],
        &["C1", "C2", "C3", "C4", "O4"],
    ),
    (
        "Yn",
        "C1",
        ["O5", "C2", "H1"],
        &["C1", "C2", "C3", "C4", "C5", "O5"],
    ),
];

/// The phrase that marks a refusal of an input that follows GLYCAM-Web's
/// library at a corrected centre: such a residue is refused even when its
/// name is a GLYCAM template (preparing it by name would keep the wrong sugar).
pub(crate) const LIBRARY_REFUSAL: &str = "as GLYCAM-Web builds it";

/// What an input that follows the library at a corrected centre is.
const CORRECTED_MEANING: &[(&str, &str)] = &[
    (
        "LU",
        "beta-L-altrofuranose, which is what GLYCAM-Web builds for beta-D-galactofuranose (C1 and C5 inverted)",
    ),
    (
        "LD",
        "alpha-L-altrofuranose, which is what GLYCAM-Web builds for alpha-D-galactofuranose (C1 and C5 inverted)",
    ),
    (
        "Yn",
        "alpha-D-glucosamine, which is what GLYCAM-Web builds for beta-D-glucosamine (C1 inverted)",
    ),
];

/// The phrase of the warning for a residue rebuilt from a corrected template.
pub(crate) const REBUILT: &str = "rebuilt from the corrected template";

/// Invert the stereocentre `centre` in place: the substituents other than
/// `keep` (with every atom bonded beyond them, the centre excluded) are
/// reflected through the plane of the centre and the two kept neighbours, so
/// every bond length and angle stays as it was.  `neighbours` is the bond
/// graph.  Returns false (and changes nothing) when a moved atom would be one
/// of `keep` (the centre is in a ring through them) or the plane is
/// degenerate.
pub(crate) fn invert_centre(
    positions: &mut [Vec3],
    neighbours: &[Vec<usize>],
    centre: usize,
    keep: [usize; 2],
) -> bool {
    let p = positions[centre];
    let (a, b) = (positions[keep[0]], positions[keep[1]]);
    let Some(normal) = normalized(cross(
        [a.x - p.x, a.y - p.y, a.z - p.z],
        [b.x - p.x, b.y - p.y, b.z - p.z],
    )) else {
        return false;
    };
    let mut moved = vec![false; positions.len()];
    let mut stack: Vec<usize> = neighbours[centre]
        .iter()
        .copied()
        .filter(|n| !keep.contains(n))
        .collect();
    while let Some(atom) = stack.pop() {
        if atom == centre || moved[atom] {
            continue;
        }
        if keep.contains(&atom) {
            return false;
        }
        moved[atom] = true;
        stack.extend(neighbours[atom].iter().copied());
    }
    for (atom, position) in positions.iter_mut().enumerate() {
        if moved[atom] {
            let d = (position.x - p.x) * normal[0]
                + (position.y - p.y) * normal[1]
                + (position.z - p.z) * normal[2];
            position.x -= 2.0 * d * normal[0];
            position.y -= 2.0 * d * normal[1];
            position.z -= 2.0 * d * normal[2];
        }
    }
    true
}

/// Correct the library coordinates of [`CORRECTED_CENTRES`] in every
/// carbohydrate template that has them; returns the corrected template names.
pub(crate) fn correct_library_stereochemistry(
    glycans: &mut HashMap<String, Template>,
) -> Vec<String> {
    let mut corrected = Vec::new();
    for (name, template) in glycans.iter_mut() {
        let Some(suffix) = name.get(1..) else {
            continue;
        };
        let mut neighbours = vec![Vec::new(); template.atoms.len()];
        for &[i, j] in &template.bonds {
            neighbours[i].push(j);
            neighbours[j].push(i);
        }
        let mut positions: Vec<Vec3> = template.atoms.iter().map(|a| a.position).collect();
        let mut changed = false;
        for (residue, centre, keep) in CORRECTED_CENTRES {
            if suffix != *residue {
                continue;
            }
            let index = |atom: &str| template.atoms.iter().position(|a| a.name == atom);
            if let (Some(c), Some(k0), Some(k1)) = (index(centre), index(keep[0]), index(keep[1])) {
                changed |= invert_centre(&mut positions, &neighbours, c, [k0, k1]);
            }
        }
        if changed {
            for (atom, position) in template.atoms.iter_mut().zip(positions) {
                atom.position = position;
            }
            corrected.push(name.clone());
        }
    }
    corrected.sort();
    corrected
}

/// Weighted least-squares rigid superposition (Horn's quaternion method):
/// the rotation matrix and translation that take `from` onto `to`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn superpose(
    from: &[Vec3],
    to: &[Vec3],
    weights: &[f64],
) -> Option<([[f64; 3]; 3], [f64; 3])> {
    let total: f64 = weights.iter().sum();
    if from.len() != to.len() || from.len() < 3 || total <= 0.0 {
        return None;
    }
    let centre = |points: &[Vec3]| {
        let mut c = [0.0; 3];
        for (p, w) in points.iter().zip(weights) {
            c[0] += w * p.x;
            c[1] += w * p.y;
            c[2] += w * p.z;
        }
        c.map(|v| v / total)
    };
    let (cf, ct) = (centre(from), centre(to));
    let mut s = [[0.0; 3]; 3];
    for ((p, q), w) in from.iter().zip(to).zip(weights) {
        let x = [p.x - cf[0], p.y - cf[1], p.z - cf[2]];
        let y = [q.x - ct[0], q.y - ct[1], q.z - ct[2]];
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] += w * x[a] * y[b];
            }
        }
    }
    let n = [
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
    let q = largest_eigenvector(n)?;
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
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
    let t = [0, 1, 2].map(|i| ct[i] - (r[i][0] * cf[0] + r[i][1] * cf[1] + r[i][2] * cf[2]));
    Some((r, t))
}

/// The unit eigenvector of the largest eigenvalue of a symmetric 4x4 matrix (Jacobi rotations).
#[allow(clippy::needless_range_loop)] // index form of the textbook rotation
fn largest_eigenvector(mut a: [[f64; 4]; 4]) -> Option<[f64; 4]> {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..100 {
        let mut off = 0.0;
        for i in 0..4 {
            for j in i + 1..4 {
                off += a[i][j] * a[i][j];
            }
        }
        if off < 1.0e-24 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1.0e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let best = (0..4).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))?;
    let q = [v[0][best], v[1][best], v[2][best], v[3][best]];
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    (norm > 1.0e-12).then(|| q.map(|x| x / norm))
}

fn apply_transform(r: &[[f64; 3]; 3], t: &[f64; 3], p: Vec3) -> Vec3 {
    Vec3 {
        x: r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z + t[0],
        y: r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z + t[1],
        z: r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z + t[2],
    }
}

/// Rebuild every residue that GLYCAM-Web built from its uncorrected library (a
/// GLYCAM `xLU`/`xLD`/`xYn` residue with the library's configuration at its
/// [`GLYCAM_WEB_MARKERS`] centre) from the corrected template: the template is
/// superposed on the residue's anomeric carbon and the atom it is bonded to
/// outside the residue (weight 10 each) and on its ring (weight 1), so the
/// glycosidic bond stays where it was; the residues bonded to it at its other
/// atoms (and everything beyond them) move rigidly with the atom they hang on.
/// `cross` holds the bonds between residues.  Returns the rebuilt residues'
/// indices.
pub(crate) fn rebuild_glycam_web_residues(
    residues: &mut [PdbResidue],
    cross: &BTreeSet<((usize, usize), (usize, usize))>,
    library: &CarbohydrateLibrary,
    warnings: &mut Vec<crate::BuildWarning>,
) -> Vec<usize> {
    let mut rebuilt = Vec::new();
    for r in 0..residues.len() {
        let name = residues[r].reference.name.clone();
        let Some(template) = library.corrected_templates.get(&name) else {
            continue;
        };
        let suffix = &name[1..];
        let Some(&(_, centre, marker, ring)) =
            GLYCAM_WEB_MARKERS.iter().find(|(s, ..)| *s == suffix)
        else {
            continue;
        };
        let meaning = CORRECTED_MEANING
            .iter()
            .find(|(s, _)| *s == suffix)
            .map(|(_, m)| *m)
            .unwrap_or("the configuration of GLYCAM's library coordinates");
        let at = |atoms: &[crate::pdb::PdbAtom], n: &str| atoms.iter().position(|a| a.name == n);
        let tpos = |n: &str| {
            template
                .atoms
                .iter()
                .find(|a| a.name == n)
                .map(|a| a.position)
        };
        let atoms = &residues[r].atoms;
        let (Some(i_c1), Some(i_centre), Some(i_a), Some(i_b), Some(i_c)) = (
            at(atoms, "C1"),
            at(atoms, centre),
            at(atoms, marker[0]),
            at(atoms, marker[1]),
            at(atoms, marker[2]),
        ) else {
            continue;
        };
        let (Some(t_centre), Some(t_a), Some(t_b), Some(t_c)) = (
            tpos(centre),
            tpos(marker[0]),
            tpos(marker[1]),
            tpos(marker[2]),
        ) else {
            continue;
        };
        let input_sign = chiral_volume(
            atoms[i_centre].position,
            atoms[i_a].position,
            atoms[i_b].position,
            atoms[i_c].position,
        )
        .signum();
        let template_sign = chiral_volume(t_centre, t_a, t_b, t_c).signum();
        if input_sign == template_sign {
            continue; // already in the configuration the residue names
        }
        // the atom bonded to C1 from outside, and the residues on the other atoms
        let mut parent = None;
        let mut children = Vec::new();
        for &((ra, aa), (rb, ab)) in cross {
            for (own, own_atom, other, other_atom) in [(ra, aa, rb, ab), (rb, ab, ra, aa)] {
                if own != r {
                    continue;
                }
                if own_atom == i_c1 {
                    parent = Some(residues[other].atoms[other_atom].position);
                } else {
                    children.push((own_atom, other));
                }
            }
        }
        // the template's direction for the bond out of C1
        let Some(t_c1) = tpos("C1") else { continue };
        let Some(c1_index) = template.atoms.iter().position(|a| a.name == "C1") else {
            continue;
        };
        let mut out = [0.0; 3];
        for &[i, j] in &template.bonds {
            let other = if i == c1_index {
                j
            } else if j == c1_index {
                i
            } else {
                continue;
            };
            let q = template.atoms[other].position;
            let d = [q.x - t_c1.x, q.y - t_c1.y, q.z - t_c1.z];
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for k in 0..3 {
                out[k] -= d[k] / n;
            }
        }
        let Some(out) = normalized(out) else { continue };
        let virtual_partner = Vec3 {
            x: t_c1.x + 1.43 * out[0],
            y: t_c1.y + 1.43 * out[1],
            z: t_c1.z + 1.43 * out[2],
        };
        let mut from = Vec::new();
        let mut to = Vec::new();
        let mut weights = Vec::new();
        if let Some(p) = parent {
            from.extend([t_c1, virtual_partner]);
            to.extend([atoms[i_c1].position, p]);
            weights.extend([10.0, 10.0]);
        }
        for &n in ring {
            if let (Some(t), Some(i)) = (tpos(n), at(atoms, n)) {
                from.push(t);
                to.push(atoms[i].position);
                weights.push(1.0);
            }
        }
        let Some((rot, tr)) = superpose(&from, &to, &weights) else {
            continue;
        };
        let old_names: Vec<String> = atoms.iter().map(|a| a.name.clone()).collect();
        let old_by_name: HashMap<String, Vec3> =
            atoms.iter().map(|a| (a.name.clone(), a.position)).collect();
        // the residue's atoms from the template, by name (GLYCAM-Web writes the
        // template's names; an atom without one keeps its position)
        let residue = &mut residues[r];
        for atom in &mut residue.atoms {
            if let Some(t) = template.atoms.iter().find(|t| t.name == atom.name) {
                atom.position = apply_transform(&rot, &tr, t.position);
            }
        }
        let new_by_name: HashMap<String, Vec3> = residue
            .atoms
            .iter()
            .map(|a| (a.name.clone(), a.position))
            .collect();
        // the residues hanging on the rebuilt one (and everything beyond them) move
        // rigidly with the atom they hang on and its two heavy neighbours
        let heavy_neighbour = |index: usize, not: usize| {
            template.bonds.iter().find_map(|&[i, j]| {
                let other = if i == index {
                    j
                } else if j == index {
                    i
                } else {
                    return None;
                };
                (other != not && template.atoms[other].element != 1).then_some(other)
            })
        };
        let mut adjacency: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        for &((ra, _), (rb, _)) in cross {
            adjacency.entry(ra).or_default().insert(rb);
            adjacency.entry(rb).or_default().insert(ra);
        }
        let mut moved = BTreeSet::new();
        let mut moved_children = 0;
        for (own_atom, child) in children {
            let attach = &old_names[own_atom];
            let Some(a_index) = template.atoms.iter().position(|t| &t.name == attach) else {
                continue;
            };
            let Some(b_index) = heavy_neighbour(a_index, usize::MAX) else {
                continue;
            };
            let Some(c_index) = heavy_neighbour(b_index, a_index) else {
                continue;
            };
            let frame = [a_index, b_index, c_index].map(|k| template.atoms[k].name.clone());
            let (Some(before), Some(after)) = (
                frame
                    .iter()
                    .map(|n| old_by_name.get(n).copied())
                    .collect::<Option<Vec<_>>>(),
                frame
                    .iter()
                    .map(|n| new_by_name.get(n).copied())
                    .collect::<Option<Vec<_>>>(),
            ) else {
                continue;
            };
            let Some((rot2, tr2)) = superpose(&before, &after, &[1.0, 1.0, 1.0]) else {
                continue;
            };
            let mut stack = vec![child];
            let mut subtree = BTreeSet::new();
            while let Some(next) = stack.pop() {
                if next == r || moved.contains(&next) || !subtree.insert(next) {
                    continue;
                }
                stack.extend(adjacency.get(&next).into_iter().flatten().copied());
            }
            for &k in &subtree {
                for atom in &mut residues[k].atoms {
                    atom.position = apply_transform(&rot2, &tr2, atom.position);
                }
            }
            // The rigid move keeps the torsion about the new bond, which can
            // swing the subtree into the residue when the centre it hangs
            // next to was inverted: turn it off any clash.
            turn_off_clashes(residues, &subtree, after[1], after[0]);
            moved.extend(subtree);
            moved_children += 1;
        }
        let carried = if moved_children > 0 {
            format!(" and the {} residue(s) on it moved with it", moved.len())
        } else {
            String::new()
        };
        warnings.push(crate::BuildWarning::GlycanStereochemistry(format!(
            "{} ({name}): was {meaning}; {REBUILT}, its glycosidic bond kept{carried}",
            residues[r].reference
        )));
        rebuilt.push(r);
    }
    rebuilt
}

/// Heavy atoms of a carried subtree closer than this (A) to a heavy atom
/// outside it (other than the two atoms of the bond it turns about) are a
/// clash; atoms four bonds apart stay above it at any staggered angle.
const CLASH: f64 = 2.75;

/// Turn the residues `subtree`, which hang on the atom at `to` (bonded to the
/// atom at `from`, both outside the subtree), about the bond `from`-`to` to the
/// angle nearest zero at which no heavy atom of theirs is within [`CLASH`] of a
/// heavy atom outside them other than the two on the bond.  Nothing
/// moves when the subtree is already clear; with no clear angle it takes the
/// clearest.
fn turn_off_clashes(residues: &mut [PdbResidue], subtree: &BTreeSet<usize>, from: Vec3, to: Vec3) {
    let Some(axis) = normalized([to.x - from.x, to.y - from.y, to.z - from.z]) else {
        return;
    };
    let heavy = |atom: &crate::pdb::PdbAtom| !atom.element.trim().eq_ignore_ascii_case("H");
    let checked = |p: Vec3| p.distance2(to) > 1.0e-4 && p.distance2(from) > 1.0e-4;
    let inside: Vec<Vec3> = subtree
        .iter()
        .flat_map(|&k| residues[k].atoms.iter())
        .filter(|a| heavy(a))
        .map(|a| a.position)
        .collect();
    let reach = inside
        .iter()
        .map(|p| p.distance2(to).sqrt())
        .fold(0.0, f64::max)
        + CLASH;
    let outside: Vec<Vec3> = residues
        .iter()
        .enumerate()
        .filter(|(k, _)| !subtree.contains(k))
        .flat_map(|(_, residue)| residue.atoms.iter())
        .filter(|a| heavy(a) && checked(a.position) && a.position.distance2(to) < reach * reach)
        .map(|a| a.position)
        .collect();
    let turned = |p: Vec3, angle: f64| {
        let v = [p.x - to.x, p.y - to.y, p.z - to.z];
        let (sin, cos) = angle.sin_cos();
        let along = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
        let across = cross(axis, v);
        let w = [0, 1, 2].map(|k| v[k] * cos + across[k] * sin + axis[k] * along * (1.0 - cos));
        Vec3 {
            x: to.x + w[0],
            y: to.y + w[1],
            z: to.z + w[2],
        }
    };
    let closest = |angle: f64| {
        inside
            .iter()
            .map(|&p| turned(p, angle))
            .flat_map(|p| outside.iter().map(move |q| p.distance2(*q)))
            .fold(f64::INFINITY, f64::min)
            .sqrt()
    };
    let mut best = (closest(0.0), 0.0);
    if best.0 >= CLASH {
        return;
    }
    for step in 1..=18 {
        for sign in [1.0, -1.0] {
            let angle = sign * f64::from(step) * 10.0_f64.to_radians();
            let clear = closest(angle);
            if clear >= CLASH {
                best = (clear, angle);
                break;
            }
            if clear > best.0 {
                best = (clear, angle);
            }
        }
        if best.0 >= CLASH {
            break;
        }
    }
    for &k in subtree {
        for atom in &mut residues[k].atoms {
            atom.position = turned(atom.position, best.1);
        }
    }
}

/// The residue a wwPDB chemical component names, as a GLYCAM residue code
/// without its linkage letter.  Only used when the coordinates cannot decide
/// (the anomeric oxygen is missing or a centre is too distorted to read).
const CCD_HINTS: &[(&str, &str)] = &[
    ("NAG", "YB"),
    ("NDG", "YA"),
    ("MAN", "MA"),
    ("BMA", "MB"),
    ("GLC", "GA"),
    ("BGC", "GB"),
    ("GAL", "LB"),
    ("GLA", "LA"),
    ("FUC", "fA"),
    ("FUL", "fB"),
    ("XYS", "XA"),
    ("XYP", "XB"),
    ("SIA", "SA"),
    ("SLB", "SB"),
    ("NGC", "GL"),
    ("A2G", "VA"),
    ("NGA", "VB"),
    ("RAM", "hA"),
    ("RM4", "hB"),
    ("FRU", "CU"),
    ("BDF", "CB"),
    ("GCU", "ZA"),
    ("BDP", "ZB"),
    ("IDR", "uA"),
    ("ADA", "OA"),
    ("GTR", "OB"),
    ("MMA", "MA"),
    ("MBG", "LB"),
    ("AMG", "LA"),
    ("GYP", "GA"),
    ("MFU", "fA"),
    ("MFB", "fB"),
    ("MAG", "YB"),
    ("MGC", "VA"),
    ("GZL", "LU"),
    ("ARA", "aA"),
    ("ARB", "aB"),
    ("AHR", "aD"),
    ("FUB", "aU"),
    ("KDN", "KN"),
    ("KDO", "KO"),
    ("Z9N", "MB"),
];

/// The GLYCAM residue code (without its linkage character) that a wwPDB
/// chemical component names, if it is one GLYCAM has.
pub(crate) fn ccd_hint(name: &str) -> Option<&'static str> {
    CCD_HINTS
        .iter()
        .find(|(code, _)| *code == name)
        .map(|(_, suffix)| *suffix)
}

/// Mappings examined per residue type (graph automorphisms are few).
const MAX_MAPPINGS: usize = 64;
/// A chiral volume below this (A^3) is too flat to read a configuration from.
const MIN_CHIRAL_VOLUME: f64 = 0.3;
/// Two heavy atoms of different residues closer than this (A) are one atom
/// modelled twice: no covalent bond between heavy atoms is shorter (C#O,
/// 1.13 A, is the shortest), and a steric clash this deep does not occur in a
/// refined model.
pub(crate) const COINCIDENT: f64 = 0.8;

/// The GLYCAM residue a sugar bonded through its anomeric carbon to Trp CD1
/// is built as: `ChA` (the C-mannosyl library) for alpha-D-mannose
/// read as `0MA`; otherwise why no residue exists for it.
pub(crate) fn c_glycosyl_form(form: &str) -> std::result::Result<&'static str, String> {
    match form {
        "0MA" => Ok(crate::forcefield::C_MANNOSYL),
        _ if form.get(1..) == Some("MA") => Err(format!(
            "the sugar bonded to Trp CD1 also has another residue bonded to it (read as GLYCAM {form}); only a single alpha-D-mannopyranosyl residue (ChA) is parameterized"
        )),
        _ if form.get(1..) == Some("MB") => Err(format!(
            "the sugar bonded to Trp CD1 is read from its atoms as beta-D-mannopyranose (GLYCAM {form}), not the alpha-D-mannopyranose (0MA) the C-mannosyl parameters are for"
        )),
        _ => Err(format!(
            "the sugar bonded to Trp CD1 is read from its atoms as GLYCAM {form}, not the alpha-D-mannopyranose (0MA) the C-mannosyl parameters are for"
        )),
    }
}

/// What the atom of another residue in a [`Contact`] belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Partner {
    /// An amino-acid atom that carries glycans: Asn ND2, Ser OG, Thr OG1,
    /// Hyp OD1 (and Trp CD1, C-mannosylation).
    GlycosylationSite,
    /// Any other atom of an amino acid or nucleotide.
    Polymer,
    /// An atom of a carbohydrate, ligand, cap or substituent residue.
    Other,
}

/// An atom of another residue bonded to a residue's atom: by a LINK or
/// CONECT record (`declared`), or by distance (within the sum of covalent
/// radii + 0.25 A).
///
/// Bond perception for carbohydrates: a declared contact is a bond (records
/// are authoritative; metal coordination records are removed before this).
/// A contact found from the distance alone is a bond only where the residue
/// type can bond to another residue:
/// - at the anomeric carbon, to an atom of a non-polymer residue or of a
///   glycosylation site (a glycosidic, N- or O-glycosidic bond), unless a
///   record already bonds the anomeric carbon;
/// - at an exocyclic oxygen that GLYCAM can link or substitute (a hydroxyl
///   or linkage oxygen), to a carbon, sulfur or phosphorus of a non-polymer
///   residue (the anomeric carbon of another sugar, an O-substituent);
/// - at an oxygen of an aglycone or substituent carried by the residue, to a
///   carbon, sulfur or phosphorus of a non-polymer residue.
///
/// Every other contact (a ring carbon, a methyl or an acetamide atom within
/// bonding distance of anything; an O...O or O...N contact; a protein atom
/// at a hydroxyl) is a steric clash: it is reported and never bonded.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Contact {
    pub position: Vec3,
    pub element: u8,
    pub declared: bool,
    pub partner: Partner,
}

/// What an atom of residue `residue` is as the partner of a contact.
pub(crate) fn partner_kind(residue: &str, atom: &str) -> Partner {
    match (residue, atom) {
        ("ASN" | "NLN", "ND2")
        | ("SER" | "OLS", "OG")
        | ("THR" | "OLT", "OG1")
        | ("HYP" | "OLP", "OD1")
        | ("TRP" | "TRC", "CD1") => Partner::GlycosylationSite,
        _ if crate::pdb::PROTEIN_RESIDUES.contains(&residue)
            || crate::pdb::NUCLEIC_RESIDUES.contains(&residue)
            || crate::fix::chemistry::DNA.contains(&residue)
            || crate::fix::chemistry::RNA.contains(&residue)
            || matches!(residue, "ACE" | "NME" | "NHE" | "NH2") =>
        {
            Partner::Polymer
        }
        _ => Partner::Other,
    }
}

impl Contact {
    /// A bond from distance alone at an oxygen that can carry a glycosidic
    /// bond or an O-substituent.
    fn bonds_oxygen(&self) -> bool {
        matches!(self.element, 6 | 15 | 16) && self.partner == Partner::Other
    }
}

/// The GLYCAM template for a residue and the residues split off from it.
#[derive(Debug, Clone)]
pub(crate) struct Identified {
    pub template: String,
    /// (index into the residue's atoms, GLYCAM atom name) for the heavy atoms
    /// of the GLYCAM residue.
    pub atoms: Vec<(usize, String)>,
    pub fragments: Vec<Fragment>,
    /// The anomeric configuration could not be read (no atom on the
    /// anomeric carbon) and the residue name decided it.
    pub anomer_from_name: bool,
    /// Stereocentres that follow a known error of the GLYCAM library.
    pub stereo_notes: Vec<String>,
    /// Nothing was bonded to the anomeric carbon, so the ROH oxygen was
    /// placed for the chosen anomer.
    pub rebuilt_anomeric_oxygen: bool,
    /// Contacts found from distances that are clashes, not bonds (see
    /// [`Contact`]): (index into the residue's atoms, the other atom's
    /// position).
    pub clashes: Vec<(usize, Vec3)>,
    /// Index into the residue's atoms of the anomeric carbon.
    pub anomeric: usize,
}

/// An aglycone or substituent carried by the same input residue.
#[derive(Debug, Clone)]
pub(crate) struct Fragment {
    /// GLYCAM residue name: ROH, OME, SO3, MEX or ACX.
    pub residue: &'static str,
    pub atoms: Vec<(usize, String)>,
    /// Atoms the input lacks, placed here: (GLYCAM name, position).
    pub built: Vec<(String, Vec3)>,
    /// GLYCAM names of the bonded pair: (carbohydrate atom, fragment atom).
    pub bond: (String, String),
}

#[derive(Debug)]
pub(crate) struct CarbohydrateLibrary {
    cores: Vec<Core>,
    /// The corrected templates, by name, for rebuilding what GLYCAM-Web
    /// built ([`rebuild_glycam_web_residues`]).
    corrected_templates: HashMap<String, Template>,
}

/// One GLYCAM residue type with all of its linkage forms.
#[derive(Debug)]
struct Core {
    /// (template name, indices of the linked oxygens)
    forms: Vec<(String, BTreeSet<usize>)>,
    form_info: HashMap<String, FormInfo>,
    atoms: Vec<CoreAtom>,
    neighbors: Vec<Vec<usize>>,
    anomeric: usize,
    /// The anomeric carbon bonds to an atom outside the residue (false when
    /// the residue holds its own glycosidic oxygen).
    open_anomeric: bool,
    centres: Vec<Centre>,
    elements: BTreeMap<u8, usize>,
    /// Atoms in matching order (breadth first from the anomeric carbon).
    order: Vec<usize>,
}

/// What separates forms with the same heavy atoms and configuration.
#[derive(Debug, Clone, Copy)]
struct FormInfo {
    /// Has an amine nitrogen (bonded to no sp2 carbon or sulfur).
    amine: bool,
    /// The amine is an ammonium (Amber type N3).
    ammonium: bool,
    /// A carboxyl group is protonated.
    carboxylic_acid: bool,
    /// Hydrogens on carbon typed against GLYCAM's own rule (Hc, H1, H2 for
    /// zero, one, two bonded O/N); a duplicate entry with fewer is preferred.
    typing_errors: usize,
    /// Taken from GLYCAM-Web's library rather than GLYCAM06j-1.
    glycam_web: bool,
}

#[derive(Debug)]
struct CoreAtom {
    name: String,
    element: u8,
    /// An exocyclic oxygen that is a hydroxyl or a linkage site.
    linkable: bool,
}

#[derive(Debug, Clone, Copy)]
enum Reference {
    Atom(usize),
    /// The atom bonded to the anomeric carbon from outside the residue.
    Outside,
}

#[derive(Debug)]
struct Centre {
    atom: usize,
    references: [Reference; 3],
    sign: f64,
    /// The library's sign here is wrong: what an input with it is.
    library_error: Option<&'static str>,
    /// The library's sign here was wrong and is corrected: what an input
    /// with the library's sign is.
    corrected: Option<&'static str>,
}

impl CarbohydrateLibrary {
    pub(crate) fn new(templates: &TemplateSet) -> Self {
        let mut grouped: BTreeMap<(String, Vec<(String, u8)>), Vec<&Template>> = BTreeMap::new();
        for template in templates.glycans() {
            // The C-glycosyl residue is read as the residue it is a variant of
            // (0MA) and named afterwards (`c_glycosyl_form`).
            if template.name == crate::forcefield::C_MANNOSYL {
                continue;
            }
            let Some(suffix) = template.name.get(1..) else {
                continue;
            };
            let mut heavy = template
                .atoms
                .iter()
                .filter(|atom| atom.element != 1)
                .map(|atom| (atom.name.clone(), atom.element))
                .collect::<Vec<_>>();
            heavy.sort();
            grouped
                .entry((suffix.to_string(), heavy))
                .or_default()
                .push(template);
        }
        let mut cores = Vec::new();
        for forms in grouped.into_values() {
            if let Some(core) = Core::from_forms(&forms, |name| templates.is_glycam_web(name)) {
                cores.push(core);
            }
        }
        let corrected_templates = templates
            .glycans()
            .filter(|t| {
                t.name
                    .get(1..)
                    .is_some_and(|suffix| CORRECTED_MEANING.iter().any(|(s, _)| *s == suffix))
            })
            .map(|t| (t.name.clone(), t.clone()))
            .collect();
        Self {
            cores,
            corrected_templates,
        }
    }

    /// Identify `residue`.  `outside[i]` holds the atoms of other residues
    /// bonded to `residue.atoms[i]` by records or within bonding distance.
    pub(crate) fn identify(
        &self,
        residue: &PdbResidue,
        outside: &[Vec<Contact>],
    ) -> std::result::Result<Identified, String> {
        let input = InputGraph::new(residue);
        if input.atoms.len() < 5 {
            return Err("too few heavy atoms for a carbohydrate residue".into());
        }
        let mut found: Vec<Candidate> = Vec::new();
        let mut reasons: BTreeSet<String> = BTreeSet::new();
        for (core_index, core) in self.cores.iter().enumerate() {
            if core
                .elements
                .iter()
                .any(|(element, count)| input.elements.get(element).copied().unwrap_or(0) < *count)
            {
                continue;
            }
            for mapping in core.mappings(&input) {
                match core.evaluate(&input, &mapping, residue, outside) {
                    Ok(mut candidate) => {
                        candidate.core = core_index;
                        candidate.index = found.len();
                        found.push(candidate);
                    }
                    Err(reason) => {
                        reasons.insert(reason);
                    }
                }
            }
        }
        if found.is_empty() {
            return Err(if reasons.is_empty() {
                "no GLYCAM residue has this heavy-atom graph (unknown monosaccharide or missing atoms)"
                    .into()
            } else {
                reasons.into_iter().take(3).collect::<Vec<_>>().join("; ")
            });
        }
        // Configurations read from the coordinates beat a name.  Forms that
        // remain (same atoms and configuration) differ in protonation or are
        // duplicate library entries: the residue name, hydrogens in the input
        // (else the ionization at pH 7), correct hydrogen typing, and
        // GLYCAM06j-1 over GLYCAM-Web decide, in that order.
        let name = residue.reference.name.as_str();
        let named_ccd = CCD_HINTS
            .iter()
            .find(|(code, _)| *code == name)
            .map(|(_, suffix)| *suffix);
        let named_glycam = self
            .cores
            .iter()
            .any(|core| core.forms.iter().any(|(form, _)| form == name));
        let hint = named_ccd.or_else(|| named_glycam.then(|| name.get(1..)).flatten());
        let protons = ProtonEvidence::read(residue, &input, &found, &self.cores);
        found.sort_by_key(|candidate| {
            let info = self.cores[candidate.core].form_info[&candidate.form];
            let hinted = candidate.form == name || Some(&candidate.form[1..]) == hint;
            (
                candidate.undetermined && !hinted,
                candidate.form != name,
                !hinted,
                candidate.stereo_notes.len(),
                protons.penalty(candidate, info),
                info.typing_errors,
                info.glycam_web,
                std::cmp::Reverse(candidate.name_agreement),
                candidate.form.len(),
                candidate.form.clone(),
            )
        });
        let best = &found[0];
        let readings = found
            .iter()
            .map(|other| other.form.as_str())
            .collect::<BTreeSet<_>>();
        let hinted = best.form == name || Some(&best.form[1..]) == hint;
        if best.undetermined && !hinted && hint.is_some() {
            return Err(format!(
                "nothing is bonded to the anomeric carbon or a centre is too distorted to read, and the only fitting GLYCAM residue ({}) is not the one the name {name} means",
                best.form
            ));
        }
        if best.undetermined && !hinted && readings.len() > 1 {
            let mut candidates = found
                .iter()
                .map(|other| other.form.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            candidates.truncate(6);
            return Err(format!(
                "nothing is bonded to the anomeric carbon (missing O1?), so the residue cannot be read from the coordinates alone (fits {}); name it with its GLYCAM code or repair it",
                candidates.join(", ")
            ));
        }
        let core = &self.cores[best.core];
        let mut fragments = best.fragments.clone();
        let rebuilt_anomeric_oxygen = core.open_anomeric && !best.anomeric_bonded;
        if rebuilt_anomeric_oxygen {
            let position = core
                .anomeric_oxygen(&best.mapping, &input)
                .ok_or("cannot place the missing anomeric oxygen")?;
            fragments.push(Fragment {
                residue: "ROH",
                atoms: Vec::new(),
                built: vec![("O1".into(), position)],
                bond: (core.atoms[core.anomeric].name.clone(), "O1".into()),
            });
        }
        Ok(Identified {
            template: best.form.clone(),
            atoms: best
                .mapping
                .iter()
                .enumerate()
                .map(|(core_atom, &local)| (input.atoms[local], core.atoms[core_atom].name.clone()))
                .collect(),
            fragments,
            anomer_from_name: best.undetermined,
            stereo_notes: best.stereo_notes.clone(),
            rebuilt_anomeric_oxygen,
            clashes: best.clashes.clone(),
            anomeric: input.atoms[best.mapping[core.anomeric]],
        })
    }
}

#[derive(Debug)]
struct Candidate {
    /// Position in the candidate list (for per-candidate evidence).
    index: usize,
    core: usize,
    form: String,
    mapping: Vec<usize>,
    fragments: Vec<Fragment>,
    undetermined: bool,
    /// Something (an aglycone in the residue, or another residue) is
    /// bonded to the anomeric carbon.
    anomeric_bonded: bool,
    name_agreement: usize,
    stereo_notes: Vec<String>,
    clashes: Vec<(usize, Vec3)>,
}

impl Core {
    fn from_forms(forms: &[&Template], glycam_web: impl Fn(&str) -> bool) -> Option<Self> {
        // The form with the fewest linkages carries hydroxyl hydrogens, so
        // its geometry and hydrogen counts describe the residue best.
        let linked = |template: &Template| {
            let heavy = heavy_graph(template);
            heavy.iter().filter(|atom| atom.linked).count()
        };
        let representative = forms.iter().min_by_key(|template| linked(template))?;
        let graph = heavy_graph(representative);
        let ring_oxygen = |index: usize| {
            graph[index]
                .neighbors
                .iter()
                .any(|&next| graph[next].element == 8 && graph[next].neighbors.len() == 2)
        };
        let open = graph
            .iter()
            .enumerate()
            .filter(|(_, atom)| atom.open_carbon)
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        // A residue that carries its own glycosidic oxygen (the fructose of
        // sucrose, 2CU) has no open carbon: its anomeric carbon is the ring
        // carbon next to the ring oxygen that holds a linked oxygen.
        let closed = graph
            .iter()
            .enumerate()
            .filter(|(index, atom)| {
                atom.element == 6
                    && ring_oxygen(*index)
                    && atom.neighbors.iter().any(|&next| graph[next].linked)
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let (anomeric, open_anomeric) = match (open.as_slice(), closed.as_slice()) {
            ([single], _) => (*single, true),
            ([], [single]) => (*single, false),
            _ => return None,
        };
        // A glycosyl residue: the anomeric carbon is in a ring through an oxygen.
        if !ring_oxygen(anomeric) {
            return None;
        }
        let index_of = graph
            .iter()
            .enumerate()
            .map(|(index, atom)| (atom.name.clone(), index))
            .collect::<HashMap<_, _>>();
        let mut all_forms = Vec::new();
        let mut form_info = HashMap::new();
        let mut linkable = vec![false; graph.len()];
        for template in forms {
            form_info.insert(
                template.name.clone(),
                form_info_of(template, glycam_web(&template.name)),
            );
            let form_graph = heavy_graph(template);
            let mut linked_set = BTreeSet::new();
            for atom in &form_graph {
                let &index = index_of.get(&atom.name)?;
                if atom.linked {
                    linked_set.insert(index);
                    linkable[index] = true;
                }
                if atom.hydroxyl {
                    linkable[index] = true;
                }
            }
            all_forms.push((template.name.clone(), linked_set));
        }
        all_forms.sort();
        let neighbors = graph
            .iter()
            .map(|atom| atom.neighbors.clone())
            .collect::<Vec<_>>();
        let mut centres = Vec::new();
        for (index, atom) in graph.iter().enumerate() {
            if atom.element != 6 || atom.sp2 || atom.hydrogens.len() > 1 {
                continue;
            }
            let open = index == anomeric && open_anomeric;
            if atom.neighbors.len() + atom.hydrogens.len() + usize::from(open) != 4 {
                continue;
            }
            let mut heavy = atom.neighbors.clone();
            heavy.sort_unstable();
            let (references, sign) = if heavy.len() >= 3 {
                let references = [
                    Reference::Atom(heavy[0]),
                    Reference::Atom(heavy[1]),
                    Reference::Atom(heavy[2]),
                ];
                let volume = chiral_volume(
                    atom.position,
                    graph[heavy[0]].position,
                    graph[heavy[1]].position,
                    graph[heavy[2]].position,
                );
                (references, volume)
            } else if heavy.len() == 2 && open && atom.hydrogens.len() == 1 {
                // Swapping the outside atom for the hydrogen inverts the
                // handedness of the reference triple.
                let volume = -chiral_volume(
                    atom.position,
                    graph[heavy[0]].position,
                    graph[heavy[1]].position,
                    atom.hydrogens[0],
                );
                (
                    [
                        Reference::Atom(heavy[0]),
                        Reference::Atom(heavy[1]),
                        Reference::Outside,
                    ],
                    volume,
                )
            } else {
                continue;
            };
            if sign.abs() < 1.0e-3 {
                continue;
            }
            let suffix = representative.name.get(1..).unwrap_or_default();
            let library_error = LIBRARY_STEREO_ERRORS
                .iter()
                .find(|(residue, centre, _)| *residue == suffix && *centre == atom.name)
                .map(|(_, _, meaning)| *meaning);
            let corrected = CORRECTED_CENTRES
                .iter()
                .any(|(residue, centre, _)| *residue == suffix && *centre == atom.name)
                .then(|| {
                    CORRECTED_MEANING
                        .iter()
                        .find(|(residue, _)| *residue == suffix)
                        .map(|(_, m)| *m)
                })
                .flatten();
            centres.push(Centre {
                atom: index,
                references,
                sign: sign.signum(),
                library_error,
                corrected,
            });
        }
        let mut elements = BTreeMap::new();
        for atom in &graph {
            *elements.entry(atom.element).or_insert(0) += 1;
        }
        let mut order = vec![anomeric];
        let mut seen = vec![false; graph.len()];
        seen[anomeric] = true;
        let mut cursor = 0;
        while cursor < order.len() {
            let current = order[cursor];
            cursor += 1;
            for &next in &neighbors[current] {
                if !seen[next] {
                    seen[next] = true;
                    order.push(next);
                }
            }
        }
        if order.len() != graph.len() {
            return None; // disconnected template
        }
        Some(Self {
            forms: all_forms,
            form_info,
            atoms: graph
                .iter()
                .enumerate()
                .map(|(index, atom)| CoreAtom {
                    name: atom.name.clone(),
                    element: atom.element,
                    linkable: linkable[index],
                })
                .collect(),
            neighbors,
            anomeric,
            open_anomeric,
            centres,
            elements,
            order,
        })
    }

    /// Where the anomeric oxygen of this form goes when the input lacks it:
    /// the free tetrahedral position on the anomeric carbon that gives the
    /// form's configuration.
    fn anomeric_oxygen(&self, mapping: &[usize], input: &InputGraph) -> Option<Vec3> {
        let centre = input.positions[mapping[self.anomeric]];
        let bonded = self.neighbors[self.anomeric]
            .iter()
            .map(|&core_atom| input.positions[mapping[core_atom]])
            .collect::<Vec<_>>();
        let units = bonded
            .iter()
            .map(|p| normalized([p.x - centre.x, p.y - centre.y, p.z - centre.z]))
            .collect::<Option<Vec<_>>>()?;
        let away = normalized([
            -units.iter().map(|u| u[0]).sum::<f64>(),
            -units.iter().map(|u| u[1]).sum::<f64>(),
            -units.iter().map(|u| u[2]).sum::<f64>(),
        ])?;
        let place = |direction: [f64; 3]| Vec3 {
            x: centre.x + 1.43 * direction[0],
            y: centre.y + 1.43 * direction[1],
            z: centre.z + 1.43 * direction[2],
        };
        if units.len() != 2 {
            return Some(place(away));
        }
        // Two free positions either side of the plane of the two bonds.
        let normal = normalized(cross(units[0], units[1]))?;
        let (cos, sin) = (54.75f64.to_radians().cos(), 54.75f64.to_radians().sin());
        let centre_ref = self
            .centres
            .iter()
            .find(|centre_item| centre_item.atom == self.anomeric)?;
        [1.0, -1.0].into_iter().find_map(|side| {
            let direction = normalized([
                cos * away[0] + side * sin * normal[0],
                cos * away[1] + side * sin * normal[1],
                cos * away[2] + side * sin * normal[2],
            ])?;
            let candidate = place(direction);
            let position = |reference: Reference| match reference {
                Reference::Atom(core_atom) => input.positions[mapping[core_atom]],
                Reference::Outside => candidate,
            };
            let volume = chiral_volume(
                centre,
                position(centre_ref.references[0]),
                position(centre_ref.references[1]),
                position(centre_ref.references[2]),
            );
            (volume.signum() == centre_ref.sign).then_some(candidate)
        })
    }

    /// Induced subgraph isomorphisms of this residue type into the input.
    fn mappings(&self, input: &InputGraph) -> Vec<Vec<usize>> {
        let mut found = Vec::new();
        let mut mapping = vec![usize::MAX; self.atoms.len()];
        let mut used = vec![false; input.atoms.len()];
        self.extend(input, 0, &mut mapping, &mut used, &mut found);
        found
    }

    fn extend(
        &self,
        input: &InputGraph,
        depth: usize,
        mapping: &mut Vec<usize>,
        used: &mut Vec<bool>,
        found: &mut Vec<Vec<usize>>,
    ) {
        if found.len() >= MAX_MAPPINGS {
            return;
        }
        if depth == self.order.len() {
            found.push(mapping.clone());
            return;
        }
        let atom = self.order[depth];
        let element = self.atoms[atom].element;
        let degree = self.neighbors[atom].len();
        'candidates: for local in 0..input.atoms.len() {
            if used[local]
                || input.elements_by_atom[local] != element
                || input.neighbors[local].len() < degree
            {
                continue;
            }
            // Every placed template atom must be bonded to `local` exactly
            // when it is bonded to `atom` (an induced match).
            for (other, &placed) in mapping.iter().enumerate() {
                if placed == usize::MAX {
                    continue;
                }
                let template_bond = self.neighbors[atom].contains(&other);
                let input_bond = input.neighbors[local].contains(&placed);
                if template_bond != input_bond {
                    continue 'candidates;
                }
            }
            mapping[atom] = local;
            used[local] = true;
            self.extend(input, depth + 1, mapping, used, found);
            mapping[atom] = usize::MAX;
            used[local] = false;
        }
    }

    fn evaluate(
        &self,
        input: &InputGraph,
        mapping: &[usize],
        residue: &PdbResidue,
        outside: &[Vec<Contact>],
    ) -> std::result::Result<Candidate, String> {
        let mut owner = vec![usize::MAX; input.atoms.len()];
        for (core_atom, &local) in mapping.iter().enumerate() {
            owner[local] = core_atom;
        }
        // Atoms outside the GLYCAM residue, grouped into connected fragments.
        let mut fragment_of = vec![usize::MAX; input.atoms.len()];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for start in 0..input.atoms.len() {
            if owner[start] != usize::MAX || fragment_of[start] != usize::MAX {
                continue;
            }
            let id = groups.len();
            let mut stack = vec![start];
            fragment_of[start] = id;
            let mut members = Vec::new();
            while let Some(local) = stack.pop() {
                members.push(local);
                for &next in &input.neighbors[local] {
                    if owner[next] == usize::MAX && fragment_of[next] == usize::MAX {
                        fragment_of[next] = id;
                        stack.push(next);
                    }
                }
            }
            groups.push(members);
        }
        // The contacts of each atom that are bonds here (see `Contact`).
        let mut clashes = Vec::new();
        let mut bonded = |local: usize, core_atom: Option<usize>| {
            let contacts = &outside[input.atoms[local]];
            let declared = contacts.iter().any(|contact| contact.declared);
            let mut kept = Vec::new();
            for contact in contacts {
                let bond = contact.declared
                    || match core_atom {
                        Some(atom) if atom == self.anomeric => {
                            !declared && contact.partner != Partner::Polymer
                        }
                        Some(atom) => self.atoms[atom].linkable && contact.bonds_oxygen(),
                        None => input.elements_by_atom[local] == 8 && contact.bonds_oxygen(),
                    };
                if bond {
                    kept.push(contact.position);
                } else {
                    clashes.push((input.atoms[local], contact.position));
                }
            }
            kept
        };
        let mut fragments = Vec::new();
        // The atom bonded to each core atom from outside the GLYCAM residue.
        let mut partner: Vec<Vec<Vec3>> = mapping
            .iter()
            .enumerate()
            .map(|(core_atom, &local)| bonded(local, Some(core_atom)))
            .collect();
        let fragment_bonded = (0..input.atoms.len())
            .map(|local| {
                if owner[local] == usize::MAX {
                    bonded(local, None)
                } else {
                    Vec::new()
                }
            })
            .collect::<Vec<_>>();
        for members in &groups {
            let mut attachments = Vec::new();
            for &local in members {
                for &next in &input.neighbors[local] {
                    if owner[next] != usize::MAX {
                        attachments.push((local, owner[next]));
                    }
                }
            }
            let &[(fragment_atom, core_atom)] = attachments.as_slice() else {
                return Err(format!(
                    "{} atoms not in any GLYCAM residue are bonded to it at {} points",
                    members.len(),
                    attachments.len()
                ));
            };
            if members
                .iter()
                .any(|local| !fragment_bonded[*local].is_empty())
            {
                return Err("an aglycone or substituent bonds to another residue".into());
            }
            let on_anomeric_oxygen = !self.open_anomeric
                && self.neighbors[self.anomeric].contains(&core_atom)
                && self.atoms[core_atom].linkable;
            let fragment = if core_atom == self.anomeric {
                classify_aglycone(input, members, fragment_atom)
            } else if on_anomeric_oxygen {
                // A group on the anomeric oxygen is an aglycone (OME, not
                // MEX on a 1-linked form): the open form reads it.
                None
            } else if self.atoms[core_atom].linkable {
                classify_substituent(input, members, fragment_atom)
            } else {
                None
            }
            .ok_or_else(|| {
                format!(
                    "a group of {} heavy atoms on {} has no GLYCAM residue",
                    members.len(),
                    self.atoms[core_atom].name
                )
            })?;
            partner[core_atom].push(input.positions[fragment_atom]);
            let (residue_name, named, fragment_bond_atom) = fragment;
            fragments.push(Fragment {
                residue: residue_name,
                built: Vec::new(),
                atoms: named
                    .into_iter()
                    .map(|(local, name)| (input.atoms[local], name.to_string()))
                    .collect(),
                bond: (
                    self.atoms[core_atom].name.clone(),
                    fragment_bond_atom.to_string(),
                ),
            });
        }
        let mut linked = BTreeSet::new();
        for (core_atom, partners) in partner.iter().enumerate() {
            if partners.is_empty() || core_atom == self.anomeric {
                continue;
            }
            if !self.atoms[core_atom].linkable {
                return Err(format!(
                    "{} is bonded to another residue, which no GLYCAM form allows",
                    self.atoms[core_atom].name
                ));
            }
            linked.insert(core_atom);
        }
        if partner[self.anomeric].len() > usize::from(self.open_anomeric) {
            return Err("the anomeric carbon has more than one outside bond".into());
        }
        let form = self
            .forms
            .iter()
            .find(|(_, set)| *set == linked)
            .map(|(name, _)| name.clone())
            .ok_or_else(|| {
                format!(
                    "GLYCAM has {} but no form linked at {}",
                    self.forms[0].0,
                    linked
                        .iter()
                        .map(|index| self.atoms[*index].name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        // Without an atom on the anomeric carbon the residue is not fully
        // read even when no centre needs it: an aldose that lost O1 has the
        // atom graph of a ketose, so neither reading may win on its own.
        let mut undetermined = self.open_anomeric && partner[self.anomeric].is_empty();
        let mut stereo_notes = Vec::new();
        for centre in &self.centres {
            let position = |reference: Reference| match reference {
                Reference::Atom(core_atom) => Some(input.positions[mapping[core_atom]]),
                Reference::Outside => partner[centre.atom].first().copied(),
            };
            let (Some(a), Some(b), Some(c)) = (
                position(centre.references[0]),
                position(centre.references[1]),
                position(centre.references[2]),
            ) else {
                undetermined = true;
                continue;
            };
            let at = input.positions[mapping[centre.atom]];
            let mut volume = chiral_volume(at, a, b, c);
            // A centre read from three atoms of the residue that also bonds
            // an atom of another residue (a ketose's anomeric carbon: C2 of
            // a sialic acid bonds C1, C3 and O6 in the residue) has four
            // substituents: read it from all four triples (the three with
            // the outside atom D have the opposite sign), so one triple left
            // nearly flat by a distorted model does not decide (3GVJ: the
            // (C1, C3, O6) volume is -0.46 A^3 where the other triples give
            // +-2.8 A^3 for beta).
            if centre
                .references
                .iter()
                .all(|reference| matches!(reference, Reference::Atom(_)))
                && let Some(&d) = partner[centre.atom].first()
            {
                volume = (volume
                    - chiral_volume(at, a, b, d)
                    - chiral_volume(at, a, d, c)
                    - chiral_volume(at, d, b, c))
                    / 4.0;
            }
            if volume.abs() < MIN_CHIRAL_VOLUME {
                undetermined = true; // too distorted to read
                continue;
            }
            if let Some(meaning) = centre.corrected {
                if volume.signum() != centre.sign {
                    return Err(format!(
                        "{} configuration differs: the coordinates are {meaning}, {LIBRARY_REFUSAL}; rebuild the glycan with corrected templates",
                        self.atoms[centre.atom].name
                    ));
                }
                continue;
            }
            match centre.library_error {
                Some(meaning) if volume.signum() == centre.sign => stereo_notes.push(format!(
                    "{} is in the configuration of GLYCAM's library coordinates, which are inverted there: the coordinates are {meaning}",
                    self.atoms[centre.atom].name
                )),
                Some(_) => {}
                None if volume.signum() != centre.sign => {
                    return Err(format!("{} configuration differs", self.forms[0].0));
                }
                None => {}
            }
        }
        let name_agreement = mapping
            .iter()
            .enumerate()
            .filter(|(core_atom, local)| {
                residue.atoms[input.atoms[**local]].name == self.atoms[*core_atom].name
            })
            .count();
        Ok(Candidate {
            index: usize::MAX,
            core: usize::MAX,
            form,
            mapping: mapping.to_vec(),
            fragments,
            undetermined,
            anomeric_bonded: !partner[self.anomeric].is_empty(),
            name_agreement,
            stereo_notes,
            clashes,
        })
    }
}

fn form_info_of(template: &Template, glycam_web: bool) -> FormInfo {
    let mut neighbors = vec![Vec::new(); template.atoms.len()];
    for &[first, second] in &template.bonds {
        neighbors[first].push(second);
        neighbors[second].push(first);
    }
    let atom = |index: usize| &template.atoms[index];
    let mut info = FormInfo {
        amine: false,
        ammonium: false,
        carboxylic_acid: false,
        typing_errors: 0,
        glycam_web,
    };
    for (index, item) in template.atoms.iter().enumerate() {
        match item.element {
            7 => {
                let conjugated = neighbors[index].iter().any(|&next| {
                    (atom(next).element == 6 && atom(next).atom_type == "C")
                        || atom(next).element == 16
                });
                if !conjugated {
                    info.amine = true;
                    info.ammonium |= item.atom_type == "N3";
                }
            }
            8 => {
                let on_carboxyl = neighbors[index]
                    .iter()
                    .any(|&next| atom(next).element == 6 && atom(next).atom_type == "C");
                let protonated = neighbors[index].iter().any(|&next| atom(next).element == 1);
                info.carboxylic_acid |= on_carboxyl && protonated;
            }
            1 => {
                let Some(&carbon) = neighbors[index]
                    .iter()
                    .find(|&&next| atom(next).element == 6)
                else {
                    continue;
                };
                let polar = neighbors[carbon]
                    .iter()
                    .filter(|&&next| matches!(atom(next).element, 7 | 8))
                    .count();
                let expected = match polar {
                    0 => "Hc",
                    1 => "H1",
                    _ => "H2",
                };
                if atom(carbon).atom_type != "C" && item.atom_type != expected {
                    info.typing_errors += 1;
                }
            }
            _ => {}
        }
    }
    info
}

/// Hydrogens the input itself puts on amine nitrogens and carboxyl oxygens.
struct ProtonEvidence {
    any_hydrogens: bool,
    /// Per candidate: most hydrogens on one amine N, and whether a carboxyl
    /// oxygen carries one.
    per_candidate: Vec<(usize, bool)>,
}

impl ProtonEvidence {
    fn read(
        residue: &PdbResidue,
        input: &InputGraph,
        candidates: &[Candidate],
        cores: &[Core],
    ) -> Self {
        let hydrogens = residue
            .atoms
            .iter()
            .filter(|atom| atomic_number(&atom.element) == 1)
            .map(|atom| atom.position)
            .collect::<Vec<_>>();
        let count_near = |position: Vec3| {
            hydrogens
                .iter()
                .filter(|hydrogen| hydrogen.distance2(position) < 1.25 * 1.25)
                .count()
        };
        let per_candidate = candidates
            .iter()
            .map(|candidate| {
                let core = &cores[candidate.core];
                let mut amine_h = 0;
                let mut acid = false;
                for (core_atom, &local) in candidate.mapping.iter().enumerate() {
                    let position = input.positions[local];
                    match core.atoms[core_atom].element {
                        7 => amine_h = amine_h.max(count_near(position)),
                        8 if core.neighbors[core_atom].len() == 1 => {
                            let carbon = core.neighbors[core_atom][0];
                            let carboxyl = core.atoms[carbon].element == 6
                                && core.neighbors[carbon]
                                    .iter()
                                    .filter(|next| core.atoms[**next].element == 8)
                                    .count()
                                    == 2
                                && core.neighbors[carbon].len() == 3;
                            acid |= carboxyl && count_near(position) > 0;
                        }
                        _ => {}
                    }
                }
                (amine_h, acid)
            })
            .collect();
        Self {
            any_hydrogens: !hydrogens.is_empty(),
            per_candidate,
        }
    }

    fn penalty(&self, candidate: &Candidate, info: FormInfo) -> usize {
        let index = candidate.index;
        let (amine_h, acid) = self.per_candidate[index];
        let (want_ammonium, want_acid) = if self.any_hydrogens {
            (amine_h >= 3, acid)
        } else {
            (true, false) // pH 7: amines protonated, carboxyl groups not
        };
        usize::from(info.amine && info.ammonium != want_ammonium)
            + usize::from(info.carboxylic_acid != want_acid)
    }
}

type Classified = (&'static str, Vec<(usize, &'static str)>, &'static str);

/// O1 (ROH) or O-methyl (OME) on the anomeric carbon.
fn classify_aglycone(input: &InputGraph, members: &[usize], attached: usize) -> Option<Classified> {
    let element = |local: usize| input.elements_by_atom[local];
    match members.len() {
        1 if element(attached) == 8 => Some(("ROH", vec![(attached, "O1")], "O1")),
        2 if element(attached) == 8 => {
            let carbon = *members.iter().find(|local| **local != attached)?;
            (element(carbon) == 6).then(|| ("OME", vec![(attached, "O"), (carbon, "CH3")], "O"))
        }
        _ => None,
    }
}

/// O-sulfate (SO3), O-methyl (MEX) or O-acetyl (ACX) on a hydroxyl oxygen.
fn classify_substituent(
    input: &InputGraph,
    members: &[usize],
    attached: usize,
) -> Option<Classified> {
    let element = |local: usize| input.elements_by_atom[local];
    let degree = |local: usize| input.neighbors[local].len();
    match members.len() {
        1 if element(attached) == 6 => Some(("MEX", vec![(attached, "CH3")], "CH3")),
        4 if element(attached) == 16 => {
            let oxygens = members
                .iter()
                .copied()
                .filter(|local| *local != attached)
                .collect::<Vec<_>>();
            oxygens
                .iter()
                .all(|local| element(*local) == 8 && degree(*local) == 1)
                .then(|| {
                    (
                        "SO3",
                        vec![
                            (attached, "S1"),
                            (oxygens[0], "O1"),
                            (oxygens[1], "O2"),
                            (oxygens[2], "O3"),
                        ],
                        "S1",
                    )
                })
        }
        3 if element(attached) == 6 => {
            let others = members
                .iter()
                .copied()
                .filter(|local| *local != attached)
                .collect::<Vec<_>>();
            let oxygen = *others.iter().find(|local| element(**local) == 8)?;
            let methyl = *others.iter().find(|local| element(**local) == 6)?;
            (degree(oxygen) == 1 && degree(methyl) == 1).then(|| {
                (
                    "ACX",
                    vec![(attached, "C1A"), (oxygen, "O1A"), (methyl, "C2A")],
                    "C1A",
                )
            })
        }
        _ => None,
    }
}

/// Heavy atoms of a template with their bonding.
struct GraphAtom {
    name: String,
    element: u8,
    position: Vec3,
    neighbors: Vec<usize>,
    hydrogens: Vec<Vec3>,
    sp2: bool,
    /// The one carbon with a free valence: the anomeric carbon.
    open_carbon: bool,
    /// An exocyclic oxygen without hydrogen typed as an ether: a linkage.
    linked: bool,
    hydroxyl: bool,
}

fn heavy_graph(template: &Template) -> Vec<GraphAtom> {
    let heavy = template
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, atom)| atom.element != 1)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let local = heavy
        .iter()
        .enumerate()
        .map(|(position, &index)| (index, position))
        .collect::<HashMap<_, _>>();
    let mut atoms = heavy
        .iter()
        .map(|&index| {
            let atom = &template.atoms[index];
            GraphAtom {
                name: atom.name.clone(),
                element: atom.element,
                position: atom.position,
                neighbors: Vec::new(),
                hydrogens: Vec::new(),
                // GLYCAM types sp2 carbons (carbonyl, carboxylate) "C".
                sp2: atom.atom_type == "C",
                open_carbon: false,
                linked: false,
                hydroxyl: false,
            }
        })
        .collect::<Vec<_>>();
    for &[first, second] in &template.bonds {
        match (local.get(&first), local.get(&second)) {
            (Some(&a), Some(&b)) => {
                atoms[a].neighbors.push(b);
                atoms[b].neighbors.push(a);
            }
            (Some(&a), None) => atoms[a].hydrogens.push(template.atoms[second].position),
            (None, Some(&b)) => atoms[b].hydrogens.push(template.atoms[first].position),
            (None, None) => {}
        }
    }
    for (position, &index) in heavy.iter().enumerate() {
        let atom_type = template.atoms[index].atom_type.as_str();
        let atom = &mut atoms[position];
        let valence = atom.neighbors.len() + atom.hydrogens.len();
        atom.open_carbon = atom.element == 6 && !atom.sp2 && valence == 3;
        atom.linked = atom.element == 8
            && atom_type == "Os"
            && atom.neighbors.len() == 1
            && atom.hydrogens.is_empty();
        atom.hydroxyl = atom.element == 8 && atom.neighbors.len() == 1 && atom.hydrogens.len() == 1;
    }
    atoms
}

/// Heavy atoms of an input residue bonded by distance.
struct InputGraph {
    /// Indices into the residue's atoms.
    atoms: Vec<usize>,
    positions: Vec<Vec3>,
    elements_by_atom: Vec<u8>,
    neighbors: Vec<Vec<usize>>,
    elements: BTreeMap<u8, usize>,
}

impl InputGraph {
    fn new(residue: &PdbResidue) -> Self {
        let mut atoms = Vec::new();
        let mut positions = Vec::new();
        let mut elements_by_atom = Vec::new();
        for (index, atom) in residue.atoms.iter().enumerate() {
            let element = atomic_number(&atom.element);
            if element == 1 || element == 0 {
                continue;
            }
            atoms.push(index);
            positions.push(atom.position);
            elements_by_atom.push(element);
        }
        let mut neighbors = vec![Vec::new(); atoms.len()];
        for first in 0..atoms.len() {
            for second in first + 1..atoms.len() {
                let limit =
                    inter_residue_bond_limit(elements_by_atom[first], elements_by_atom[second]);
                if positions[first].distance2(positions[second]) < limit * limit {
                    neighbors[first].push(second);
                    neighbors[second].push(first);
                }
            }
        }
        // A distorted deposited model can bring a 1-3 pair within bonding
        // distance (an acetamide O near N); no monosaccharide has a
        // three-membered ring, so drop the longest edge of any triangle.
        loop {
            let mut longest: Option<(f64, usize, usize)> = None;
            for a in 0..atoms.len() {
                for &b in &neighbors[a] {
                    for &c in &neighbors[b] {
                        if b > a && c > b && neighbors[c].contains(&a) {
                            for (x, y) in [(a, b), (b, c), (a, c)] {
                                let d = positions[x].distance2(positions[y]);
                                if longest.is_none_or(|(best, _, _)| d > best) {
                                    longest = Some((d, x, y));
                                }
                            }
                        }
                    }
                }
            }
            let Some((_, x, y)) = longest else {
                break;
            };
            neighbors[x].retain(|other| *other != y);
            neighbors[y].retain(|other| *other != x);
        }
        let mut elements = BTreeMap::new();
        for element in &elements_by_atom {
            *elements.entry(*element).or_insert(0) += 1;
        }
        Self {
            atoms,
            positions,
            elements_by_atom,
            neighbors,
            elements,
        }
    }
}

/// A heavy atom deposited twice: `atom` of `residue` duplicates `kept_atom`
/// of `kept_residue` (indices into the residues and their atoms).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Duplicate {
    pub residue: usize,
    pub atom: usize,
    pub kept_residue: usize,
    pub kept_atom: usize,
    pub distance: f64,
}

/// Glycosidic atoms deposited twice.  Some entries keep the leaving O1 of a
/// linked sugar at the place of the atom it is linked through (6ZP5: every
/// NAG O1 lies 0.06-0.16 A from the parent's O4 or the Asn ND2).  Two heavy
/// atoms of different residues closer than [`COINCIDENT`] are one atom; the
/// copy on the anomeric side is removed (the wwPDB and GLYCAM conventions
/// give the glycosidic atom to the aglycone side), so the anomeric carbon
/// bonds the kept copy.  A copy is on the anomeric side when it is an O, N or
/// S bonded to nothing else in its residue but a carbon that also bonds an
/// ether oxygen of the residue (a ring oxygen: two carbon neighbours).  When
/// both copies or neither are on an anomeric side, nothing is removed: the
/// pair is an overlap, never a bond, and preparation rejects it.
/// `considered(index)` selects the residues that take part (not water or
/// ions).
pub(crate) fn duplicated_anomeric_atoms(
    residues: &[PdbResidue],
    considered: impl Fn(usize) -> bool,
) -> Vec<Duplicate> {
    let cell = |p: Vec3| {
        (
            (p.x / COINCIDENT).floor() as i64,
            (p.y / COINCIDENT).floor() as i64,
            (p.z / COINCIDENT).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<(usize, usize)>> = HashMap::new();
    for (r, residue) in residues.iter().enumerate() {
        if !considered(r) {
            continue;
        }
        for (a, atom) in residue.atoms.iter().enumerate() {
            if atomic_number(&atom.element) > 1 {
                grid.entry(cell(atom.position)).or_default().push((r, a));
            }
        }
    }
    let heavy_neighbours = |r: usize, a: usize| {
        let atoms = &residues[r].atoms;
        let element = atomic_number(&atoms[a].element);
        (0..atoms.len())
            .filter(|&b| {
                let other = atomic_number(&atoms[b].element);
                b != a && other > 1 && {
                    let limit = inter_residue_bond_limit(element, other);
                    let d2 = atoms[a].position.distance2(atoms[b].position);
                    d2 < limit * limit && d2 > COINCIDENT * COINCIDENT
                }
            })
            .collect::<Vec<_>>()
    };
    let anomeric_side = |r: usize, a: usize| {
        let atoms = &residues[r].atoms;
        if !matches!(atomic_number(&atoms[a].element), 7 | 8 | 16) {
            return false;
        }
        let [carbon] = heavy_neighbours(r, a)[..] else {
            return false;
        };
        atomic_number(&atoms[carbon].element) == 6
            && heavy_neighbours(r, carbon).into_iter().any(|o| {
                o != a
                    && atomic_number(&atoms[o].element) == 8
                    && heavy_neighbours(r, o)
                        .iter()
                        .filter(|&&c| atomic_number(&atoms[c].element) == 6)
                        .count()
                        == 2
            })
    };
    let mut found = Vec::new();
    for (&key, members) in &grid {
        for &(r, a) in members {
            let p = residues[r].atoms[a].position;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let near = (key.0 + dx, key.1 + dy, key.2 + dz);
                        for &(s, b) in grid.get(&near).into_iter().flatten() {
                            if s <= r {
                                continue;
                            }
                            let d2 = p.distance2(residues[s].atoms[b].position);
                            if d2 >= COINCIDENT * COINCIDENT {
                                continue;
                            }
                            let distance = d2.sqrt();
                            match (anomeric_side(r, a), anomeric_side(s, b)) {
                                (true, false) => found.push(Duplicate {
                                    residue: r,
                                    atom: a,
                                    kept_residue: s,
                                    kept_atom: b,
                                    distance,
                                }),
                                (false, true) => found.push(Duplicate {
                                    residue: s,
                                    atom: b,
                                    kept_residue: r,
                                    kept_atom: a,
                                    distance,
                                }),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    found.sort_by_key(|x| (x.residue, x.atom));
    found.dedup_by(|x, y| (x.residue, x.atom) == (y.residue, y.atom));
    found
}

/// Alternate copies of one group deposited as two residues (1OKO: GLA B901
/// altloc A, occupancy 0.40, and GAL B902 altloc B, 0.60, at one place;
/// 9SD8: GLC A703 and BGC A708 at 0.50 without labels).  Two residues are
/// copies when at least three heavy atoms, and at least half of those of the
/// smaller, lie within 1.0 A of heavy atoms of the other, and neither has a
/// heavy atom at full occupancy.  As for alternate locations within one
/// residue, one copy is kept: the higher mean occupancy, else the first.
/// Returns (removed, kept, alternates) residue indices; `alternates` is false
/// for two copies at full occupancy, which are not alternates but an overlap
/// (nothing is to be removed then).  `considered(index)` selects the
/// residues that take part (heterogens: not polymer, water or ions).
pub(crate) fn alternate_copies(
    residues: &[PdbResidue],
    considered: impl Fn(usize) -> bool,
) -> Vec<(usize, usize, bool)> {
    const NEAR: f64 = 1.0;
    let heavy = |r: usize| {
        residues[r]
            .atoms
            .iter()
            .filter(|atom| atomic_number(&atom.element) > 1)
            .collect::<Vec<_>>()
    };
    let partial = |r: usize| heavy(r).iter().all(|atom| atom.occupancy < 0.999);
    let mean_occupancy = |r: usize| {
        let atoms = heavy(r);
        atoms.iter().map(|atom| atom.occupancy).sum::<f64>() / atoms.len().max(1) as f64
    };
    let cell = |p: Vec3| {
        (
            (p.x / NEAR).floor() as i64,
            (p.y / NEAR).floor() as i64,
            (p.z / NEAR).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<(usize, Vec3)>> = HashMap::new();
    let candidates = (0..residues.len())
        .filter(|&r| considered(r) && heavy(r).len() >= 3)
        .collect::<Vec<_>>();
    for &r in &candidates {
        for atom in heavy(r) {
            grid.entry(cell(atom.position))
                .or_default()
                .push((r, atom.position));
        }
    }
    let mut removed = BTreeMap::<usize, (usize, bool)>::new();
    for &r in &candidates {
        // Heavy atoms of `r` near each other residue.
        let mut near: BTreeMap<usize, usize> = BTreeMap::new();
        for atom in heavy(r) {
            let (cx, cy, cz) = cell(atom.position);
            let mut seen = BTreeSet::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for &(s, position) in
                            grid.get(&(cx + dx, cy + dy, cz + dz)).into_iter().flatten()
                        {
                            if s != r
                                && position.distance2(atom.position) < NEAR * NEAR
                                && seen.insert(s)
                            {
                                *near.entry(s).or_default() += 1;
                            }
                        }
                    }
                }
            }
        }
        for (s, count) in near {
            let smaller = heavy(r).len().min(heavy(s).len());
            if s < r || count < 3 || 2 * count < smaller {
                continue;
            }
            let (keep, drop) = if mean_occupancy(s) > mean_occupancy(r) + 1.0e-6 {
                (s, r)
            } else {
                (r, s)
            };
            if !removed.contains_key(&keep) {
                removed
                    .entry(drop)
                    .or_insert((keep, partial(r) && partial(s)));
            }
        }
    }
    removed
        .into_iter()
        .map(|(drop, (keep, alternates))| (drop, keep, alternates))
        .collect()
}

/// Bond-length cutoff between atoms of different residues.
pub(crate) fn inter_residue_bond_limit(first: u8, second: u8) -> f64 {
    covalent_radius(first) + covalent_radius(second) + 0.25
}

pub(crate) fn covalent_radius(element: u8) -> f64 {
    match element {
        1 => 0.31,
        5 => 0.84,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        34 => 1.20,
        35 => 1.20,
        53 => 1.39,
        _ => 1.2,
    }
}

pub(crate) fn atomic_number(element: &str) -> u8 {
    match element.trim().to_ascii_uppercase().as_str() {
        "H" | "D" => 1,
        "B" => 5,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "NA" => 11,
        "MG" => 12,
        "SI" => 14,
        "P" => 15,
        "S" => 16,
        "CL" => 17,
        "K" => 19,
        "CA" => 20,
        "MN" => 25,
        "FE" => 26,
        "CO" => 27,
        "NI" => 28,
        "CU" => 29,
        "ZN" => 30,
        "SE" => 34,
        "BR" => 35,
        "CD" => 48,
        "I" => 53,
        "HG" => 80,
        _ => 0,
    }
}

fn normalized(v: [f64; 3]) -> Option<[f64; 3]> {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (length > 1.0e-9).then(|| [v[0] / length, v[1] / length, v[2] / length])
}

fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn chiral_volume(centre: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let u = [a.x - centre.x, a.y - centre.y, a.z - centre.z];
    let v = [b.x - centre.x, b.y - centre.y, b.z - centre.z];
    let w = [c.x - centre.x, c.y - centre.y, c.z - centre.z];
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_alpha_d_mannose_has_a_c_glycosyl_residue() {
        assert_eq!(c_glycosyl_form("0MA"), Ok(crate::forcefield::C_MANNOSYL));
        for (form, mentions) in [
            ("0MB", "beta-D-mannopyranose"),
            ("2MA", "another residue"),
            ("0GA", "GLYCAM 0GA"),
        ] {
            let reason = c_glycosyl_form(form).unwrap_err();
            assert!(reason.contains(mentions), "{form}: {reason}");
        }
    }

    use super::*;
    use crate::pdb::PdbAtom;
    use crate::report::ResidueRef;

    fn element_symbol(element: u8) -> &'static str {
        match element {
            6 => "C",
            7 => "N",
            8 => "O",
            15 => "P",
            16 => "S",
            _ => "X",
        }
    }

    /// A template's heavy atoms as a PDB residue, with an outside atom on the
    /// anomeric carbon and on every linked oxygen.
    fn residue_from_template(
        template: &Template,
        rename: impl Fn(&str) -> String,
    ) -> (PdbResidue, Vec<Vec<Contact>>) {
        let graph = heavy_graph(template);
        let mut atoms = Vec::new();
        let mut outside = Vec::new();
        for atom in &graph {
            atoms.push(PdbAtom {
                serial: atoms.len() as u32 + 1,
                name: rename(&atom.name),
                residue_name: "UNK".into(),
                chain: "A".into(),
                residue_number: 1,
                insertion_code: None,
                element: element_symbol(atom.element).into(),
                occupancy: 1.0,
                b_factor: 0.0,
                position: atom.position,
            });
            let mut partners = Vec::new();
            if atom.open_carbon || atom.linked {
                // Continue away from the bonded heavy atoms and hydrogens.
                let mut direction = [0.0; 3];
                for other in atom
                    .neighbors
                    .iter()
                    .map(|index| graph[*index].position)
                    .chain(atom.hydrogens.iter().copied())
                {
                    let d = [
                        other.x - atom.position.x,
                        other.y - atom.position.y,
                        other.z - atom.position.z,
                    ];
                    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    for k in 0..3 {
                        direction[k] -= d[k] / n;
                    }
                }
                let n = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
                partners.push(Contact {
                    position: Vec3 {
                        x: atom.position.x + 1.43 * direction[0] / n,
                        y: atom.position.y + 1.43 * direction[1] / n,
                        z: atom.position.z + 1.43 * direction[2] / n,
                    },
                    element: if atom.open_carbon { 8 } else { 6 },
                    declared: true,
                    partner: Partner::Other,
                });
            }
            outside.push(partners);
        }
        let residue = PdbResidue {
            reference: ResidueRef {
                chain: "A".into(),
                name: "UNK".into(),
                number: 1,
                insertion_code: None,
            },
            atoms,
        };
        (residue, outside)
    }

    /// PDB text of a carbohydrate template with an ROH oxygen on its open
    /// anomeric carbon (placed opposite the carbon's other bonds).
    fn template_with_roh(template: &Template) -> String {
        let index = |name: &str| template.atoms.iter().position(|a| a.name == name).unwrap();
        let c1 = index("C1");
        let p = template.atoms[c1].position;
        let mut direction = [0.0; 3];
        for &[i, j] in &template.bonds {
            let other = if i == c1 {
                j
            } else if j == c1 {
                i
            } else {
                continue;
            };
            let q = template.atoms[other].position;
            let d = [q.x - p.x, q.y - p.y, q.z - p.z];
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for k in 0..3 {
                direction[k] -= d[k] / n;
            }
        }
        let n = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
        let o1 = [0, 1, 2].map(|k| [p.x, p.y, p.z][k] + 1.42 * direction[k] / n);
        let symbol = |element: u8| match element {
            1 => "H",
            6 => "C",
            7 => "N",
            8 => "O",
            16 => "S",
            _ => "X",
        };
        let mut lines = vec![format!(
            "HETATM{:5} {:<4} ROH A   1    {:8.3}{:8.3}{:8.3}  1.00  0.00           O",
            1, " O1", o1[0], o1[1], o1[2]
        )];
        for (k, atom) in template.atoms.iter().enumerate() {
            lines.push(format!(
                "HETATM{:5} {:<4} {:>3} A   2    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}",
                k + 2,
                if atom.name.len() < 4 {
                    format!(" {}", atom.name)
                } else {
                    atom.name.clone()
                },
                template.name,
                atom.position.x,
                atom.position.y,
                atom.position.z,
                symbol(atom.element)
            ));
        }
        lines.join("\n") + "\nEND\n"
    }

    #[test]
    fn superposition_recovers_a_rotation_and_a_translation() {
        let points = [
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.5,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 2.0,
                z: 0.3,
            },
            Vec3 {
                x: 0.4,
                y: 0.7,
                z: 1.9,
            },
        ];
        let (angle, axis) = (0.9_f64, normalized([1.0, -2.0, 0.5]).unwrap());
        let (c, s) = (angle.cos(), angle.sin());
        let [x, y, z] = axis;
        let r = [
            [
                c + x * x * (1.0 - c),
                x * y * (1.0 - c) - z * s,
                x * z * (1.0 - c) + y * s,
            ],
            [
                y * x * (1.0 - c) + z * s,
                c + y * y * (1.0 - c),
                y * z * (1.0 - c) - x * s,
            ],
            [
                z * x * (1.0 - c) - y * s,
                z * y * (1.0 - c) + x * s,
                c + z * z * (1.0 - c),
            ],
        ];
        let t = [3.0, -1.0, 2.5];
        let moved: Vec<Vec3> = points.iter().map(|&p| apply_transform(&r, &t, p)).collect();
        let (found_r, found_t) = superpose(&points, &moved, &[1.0, 2.0, 1.0, 0.5]).unwrap();
        for i in 0..3 {
            assert!((found_t[i] - t[i]).abs() < 1e-9);
            for j in 0..3 {
                assert!((found_r[i][j] - r[i][j]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn corrected_galactofuranose_templates_read_as_d_galactofuranose() {
        // GLYCAM-Web's 0LU/0LD are beta/alpha-L-altrofuranose as shipped;
        // after the load-time correction crabWURCS, which reads the
        // configuration from the coordinates alone, must name them D-Galf
        // with the anomer the residue code gives.
        let templates = TemplateSet::load().unwrap();
        for (name, expected) in [("0LU", "DGalfb1-OH"), ("0LD", "DGalfa1-OH")] {
            let pdb = template_with_roh(templates.glycan(name).unwrap());
            let glycans = crabwurcs::pdb::extract_glycans_from_str(&pdb, false).unwrap();
            let read = glycans
                .iter()
                .filter_map(|g| crabwurcs::write_notation(&g.graph, crabwurcs::Format::Glycam).ok())
                .collect::<Vec<_>>();
            assert_eq!(read, vec![expected.to_string()], "{name}");
        }
    }

    #[test]
    fn every_glycam_residue_is_read_back_from_its_own_coordinates() {
        let mut templates = TemplateSet::load().unwrap();
        let parameters = crate::forcefield::ParameterSet::load().unwrap();
        templates.retain_parameterized_glycans(|template| parameters.covers(template));
        let library = CarbohydrateLibrary::new(&templates);
        let known = library
            .cores
            .iter()
            .flat_map(|core| core.forms.iter().map(|(name, _)| name.clone()))
            .collect::<BTreeSet<_>>();
        let mut failures = Vec::new();
        let mut checked = 0;
        for name in &known {
            let name = name.as_str();
            let template = templates.glycan(name).unwrap();
            checked += 1;
            // Unnamed, the coordinates alone must resolve to a residue; named,
            // the name must pick this form among chemically identical ones.
            let (mut residue, outside) = residue_from_template(template, |name| format!("X{name}"));
            if let Err(reason) = library.identify(&residue, &outside) {
                failures.push(format!("{name} unnamed: {reason}"));
            }
            residue.reference.name = name.to_string();
            match library.identify(&residue, &outside) {
                Ok(found) if found.template == name => {}
                Ok(found) => failures.push(format!("{name} -> {}", found.template)),
                Err(reason) => failures.push(format!("{name}: {reason}")),
            }
        }
        eprintln!("checked {checked}, failures {}", failures.len());
        for failure in &failures {
            eprintln!("  {failure}");
        }
        assert!(failures.is_empty());
    }
}
