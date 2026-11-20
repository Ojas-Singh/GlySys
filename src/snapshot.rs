//! Lossless preparation handoff. PDB is a visualization format, not a topology.
use crate::{BuildError, BuildReport, ParameterizedSystem, Result, SystemMetadata, model::System};

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u32,
    system: System,
    report: BuildReport,
    metadata: SystemMetadata,
}

impl ParameterizedSystem {
    /// Preserve exact parameters, atom order, solvent and box across workers.
    pub fn snapshot_json(&self) -> Result<String> {
        serde_json::to_string(&Snapshot {
            version: snapshot_version(&self.system),
            system: self.system.clone(),
            report: self.report.clone(),
            metadata: self.metadata.clone(),
        })
        .map_err(|e| BuildError::Serialization(e.to_string()))
    }

    /// Import only a structurally valid parameterized snapshot. This does not
    /// perceive chemistry or supply missing parameters from coordinates.
    pub fn from_snapshot_json(json: &str) -> Result<Self> {
        let invalid = || BuildError::InvalidOption("invalid prepared-system snapshot".into());
        if json.len() > 256 * 1024 * 1024 {
            return Err(invalid());
        }
        let snapshot: Snapshot =
            serde_json::from_str(json).map_err(|e| BuildError::Serialization(e.to_string()))?;
        let s = &snapshot.system;
        let n = s.atoms.len();
        if snapshot.version != snapshot_version(s)
            || n == 0
            || s.exclusions.len() != n
            || s.solute_atom_count > n
            || s.component_count == 0
            || s.box_angstrom.iter().any(|x| !x.is_finite() || *x < 0.)
            || snapshot.report.total_atoms != n
            || snapshot.report.residues != s.residues.len()
            || snapshot.report.solute_atoms != s.solute_atom_count
            || snapshot.report.box_angstrom != s.box_angstrom
            || snapshot.report.waters != s.water_residue_count
            || snapshot.report.sodium_ions != s.sodium_count
            || snapshot.report.chloride_ions != s.chloride_count
        {
            return Err(invalid());
        }
        let mut end = 0usize;
        let mut components = std::collections::BTreeSet::new();
        for (index, r) in s.residues.iter().enumerate() {
            if r.first_atom != end || r.atom_count == 0 || r.component >= s.component_count {
                return Err(invalid());
            }
            end = end.checked_add(r.atom_count).ok_or_else(invalid)?;
            if end > n
                || s.atoms[r.first_atom..end]
                    .iter()
                    .any(|a| a.residue != index)
            {
                return Err(invalid());
            }
            components.insert(r.component);
        }
        if end != n || components.len() != s.component_count {
            return Err(invalid());
        }
        // Extra points (four-site water) are massless and of no element.
        let mut sites = vec![false; n];
        for site in &s.virtual_sites {
            let [a, b, c] = site.atoms;
            if site.site >= n
                || [a, b, c].iter().any(|&atom| atom >= n || atom == site.site)
                || a == b
                || b == c
                || a == c
                || sites[site.site]
                || !site.weights.iter().all(|w| w.is_finite())
                || (site.weights.iter().sum::<f64>() - 1.0).abs() > 1e-9
            {
                return Err(invalid());
            }
            sites[site.site] = true;
        }
        for cmap in &s.cmaps {
            let grid = s.cmap_grids.get(cmap.grid);
            if cmap.atoms.iter().any(|&atom| atom >= n)
                || cmap
                    .atoms
                    .iter()
                    .enumerate()
                    .any(|(i, atom)| cmap.atoms[..i].contains(atom))
                || grid.is_none_or(|grid| {
                    grid.resolution == 0
                        || grid.values.len() != grid.resolution * grid.resolution
                        || !grid.values.iter().all(|v| v.is_finite())
                })
            {
                return Err(invalid());
            }
        }
        for (i, a) in s.atoms.iter().enumerate() {
            if a.name.is_empty()
                || a.atom_type.is_empty()
                || (a.element == 0) != sites[i]
                || ![
                    a.charge,
                    a.mass,
                    a.radius,
                    a.epsilon,
                    a.position.x,
                    a.position.y,
                    a.position.z,
                ]
                .iter()
                .all(|x| x.is_finite())
                || (if sites[i] { a.mass != 0. } else { a.mass <= 0. })
                || a.radius < 0.
                || a.epsilon < 0.
                || s.exclusions[i]
                    .iter()
                    .any(|&j| j >= n || j == i || !s.exclusions[j].contains(&i))
            {
                return Err(invalid());
            }
        }
        let indices = |atoms: &[usize]| {
            atoms.iter().all(|&i| i < n)
                && atoms
                    .iter()
                    .enumerate()
                    .all(|(i, a)| !atoms[..i].contains(a))
        };
        if s.bonds.iter().any(|b| {
            !indices(&b.atoms)
                || !b.force.is_finite()
                || b.force < 0.
                || !b.length.is_finite()
                || b.length <= 0.
        }) || s.angles.iter().any(|a| {
            !indices(&a.atoms)
                || !a.force.is_finite()
                || a.force < 0.
                || !a.radians.is_finite()
                || a.radians <= 0.
                || a.radians > std::f64::consts::PI
        }) || s.dihedrals.iter().any(|d| {
            !indices(&d.atoms)
                || ![d.force, d.phase, d.scee, d.scnb]
                    .iter()
                    .all(|x| x.is_finite())
                || d.scee <= 0.
                || d.scnb <= 0.
                || d.periodicity == 0
        }) {
            return Err(invalid());
        }
        Ok(Self {
            system: snapshot.system,
            report: snapshot.report,
            metadata: snapshot.metadata,
        })
    }
}

/// Version 1 is every snapshot GlySys has written; a system with CMAP terms
/// or virtual sites is written as version 2, which earlier builds refuse
/// rather than read without those terms.
fn snapshot_version(system: &System) -> u32 {
    if system.cmaps.is_empty() && system.virtual_sites.is_empty() {
        1
    } else {
        2
    }
}
