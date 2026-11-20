//! Residue-specific CMAP corrections (ff19SB), assigned as tleap assigns them.

use crate::forcefield::ParameterSet;
use crate::model::{Atom, Bond, Cmap, CmapGrid, Residue};

/// The CMAP terms of a parameterized solute and the grids they read.
///
/// tleap gives a residue whose name is in a grid's residue list
/// (`%FLAG CMAP_RESLIST` of `frcmod.ff19SB`) the correction on its backbone
/// torsions: atoms C of the previous residue, N, CA and C of the residue and N
/// of the next residue, each bonded to the next. A residue without both
/// neighbours (a terminus, or a residue next to a chain break) gets none, nor
/// does a residue in no list (the glycosylated NLN, OLS, OLT and OLP of
/// GLYCAM). The grids are numbered in the order the parameter files define
/// them, counting only those the system uses, as in tleap's topology.
pub(crate) fn assign(
    atoms: &[Atom],
    residues: &[Residue],
    bonds: &[Bond],
    parameters: &ParameterSet,
) -> (Vec<Cmap>, Vec<CmapGrid>) {
    if parameters.cmaps().is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut neighbors = vec![Vec::new(); atoms.len()];
    for bond in bonds {
        neighbors[bond.atoms[0]].push(bond.atoms[1]);
        neighbors[bond.atoms[1]].push(bond.atoms[0]);
    }
    let named =
        |residue: &Residue, name: &str| residue.atom_range().find(|&atom| atoms[atom].name == name);
    // the atom named `name` bonded to `atom` in another residue
    let across = |atom: usize, name: &str| {
        neighbors[atom]
            .iter()
            .copied()
            .find(|&other| atoms[other].residue != atoms[atom].residue && atoms[other].name == name)
    };
    let mut terms = Vec::new();
    for residue in residues {
        let Some(grid) = parameters.cmap_for_residue(&residue.name) else {
            continue;
        };
        let (Some(n), Some(ca), Some(c)) = (
            named(residue, "N"),
            named(residue, "CA"),
            named(residue, "C"),
        ) else {
            continue;
        };
        if !neighbors[n].contains(&ca) || !neighbors[ca].contains(&c) {
            continue;
        }
        if let (Some(previous), Some(next)) = (across(n, "C"), across(c, "N")) {
            terms.push(([previous, n, ca, c, next], grid));
        }
    }
    let mut used = terms.iter().map(|(_, grid)| *grid).collect::<Vec<_>>();
    used.sort_unstable();
    used.dedup();
    let grids = used
        .iter()
        .map(|&index| {
            let parameter = &parameters.cmaps()[index];
            CmapGrid {
                title: parameter.title.clone(),
                resolution: parameter.resolution,
                values: parameter.values.clone(),
            }
        })
        .collect();
    let cmaps = terms
        .into_iter()
        .map(|(atoms, grid)| Cmap {
            atoms,
            grid: used.binary_search(&grid).expect("grid is used"),
        })
        .collect();
    (cmaps, grids)
}
