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
    ///
    /// Native builds read a snapshot of any size (a solvated system of two
    /// million atoms is about 750 MB of text). WebAssembly builds refuse a
    /// text longer than [`WASM_SNAPSHOT_LIMIT_BYTES`], which keeps a browser
    /// page within its memory; [`Self::from_snapshot_json_limited`] takes
    /// another bound.
    pub fn from_snapshot_json(json: &str) -> Result<Self> {
        Self::from_snapshot_json_limited(json, default_snapshot_limit())
    }

    /// [`Self::from_snapshot_json`] with an explicit bound on the length of
    /// the text (`None`: no bound), for callers that read untrusted input.
    pub fn from_snapshot_json_limited(json: &str, max_bytes: Option<usize>) -> Result<Self> {
        if let Some(limit) = max_bytes
            && json.len() > limit
        {
            let reader = if max_bytes == default_snapshot_limit() && cfg!(target_arch = "wasm32") {
                " (the WebAssembly default, which keeps a browser page within its memory; \
                 native builds read snapshots of any size)"
            } else {
                ""
            };
            return Err(BuildError::InvalidOption(format!(
                "prepared-system snapshot is {} bytes ({:.1} MiB), above the {limit}-byte \
                 ({:.1} MiB) limit of this reader{reader}",
                json.len(),
                json.len() as f64 / MIB,
                limit as f64 / MIB,
            )));
        }
        let snapshot: Snapshot =
            serde_json::from_str(json).map_err(|e| BuildError::Serialization(e.to_string()))?;
        check(&snapshot).map_err(|reason| {
            BuildError::InvalidOption(format!("invalid prepared-system snapshot: {reason}"))
        })?;
        Ok(Self {
            system: snapshot.system,
            report: snapshot.report,
            metadata: snapshot.metadata,
        })
    }
}

/// Bound on the snapshot text that WebAssembly builds read by default.
pub const WASM_SNAPSHOT_LIMIT_BYTES: usize = 256 * 1024 * 1024;

const MIB: f64 = 1024.0 * 1024.0;

fn default_snapshot_limit() -> Option<usize> {
    cfg!(target_arch = "wasm32").then_some(WASM_SNAPSHOT_LIMIT_BYTES)
}

/// The structural checks of an imported snapshot; the error names the first
/// one that fails.
fn check(snapshot: &Snapshot) -> std::result::Result<(), String> {
    let s = &snapshot.system;
    let report = &snapshot.report;
    let n = s.atoms.len();
    let version = snapshot_version(s);
    if snapshot.version != version {
        return Err(format!(
            "version {} does not match its contents (version {version}; version 2 holds CMAP \
             terms or virtual sites)",
            snapshot.version
        ));
    }
    if n == 0 {
        return Err("it holds no atoms".into());
    }
    if s.exclusions.len() != n {
        return Err(format!(
            "{} exclusion lists for {n} atoms",
            s.exclusions.len()
        ));
    }
    if s.solute_atom_count > n {
        return Err(format!(
            "{} solute atoms in a system of {n} atoms",
            s.solute_atom_count
        ));
    }
    if s.component_count == 0 {
        return Err("it declares no components".into());
    }
    if s.box_angstrom.iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err(format!(
            "box {:?} has a negative or non-finite length",
            s.box_angstrom
        ));
    }
    for (field, reported, actual) in [
        ("total_atoms", report.total_atoms, n),
        ("residues", report.residues, s.residues.len()),
        ("solute_atoms", report.solute_atoms, s.solute_atom_count),
        ("waters", report.waters, s.water_residue_count),
        ("sodium_ions", report.sodium_ions, s.sodium_count),
        ("chloride_ions", report.chloride_ions, s.chloride_count),
    ] {
        if reported != actual {
            return Err(format!(
                "its report gives {field} {reported}, the system has {actual}"
            ));
        }
    }
    if report.box_angstrom != s.box_angstrom {
        return Err(format!(
            "its report gives the box {:?}, the system has {:?}",
            report.box_angstrom, s.box_angstrom
        ));
    }
    let mut end = 0usize;
    let mut components = std::collections::BTreeSet::new();
    for (index, r) in s.residues.iter().enumerate() {
        if r.first_atom != end || r.atom_count == 0 || r.component >= s.component_count {
            return Err(format!(
                "residue {index} (first atom {}, {} atoms, component {}) does not follow the \
                 previous residue at atom {end}, is empty or names a component beyond {}",
                r.first_atom, r.atom_count, r.component, s.component_count
            ));
        }
        end = end
            .checked_add(r.atom_count)
            .filter(|&end| end <= n)
            .ok_or_else(|| format!("residue {index} ends beyond the {n} atoms"))?;
        if let Some(atom) = (r.first_atom..end).find(|&atom| s.atoms[atom].residue != index) {
            return Err(format!(
                "atom {atom} lies in residue {index} but names residue {}",
                s.atoms[atom].residue
            ));
        }
        components.insert(r.component);
    }
    if end != n {
        return Err(format!("its residues hold {end} of the {n} atoms"));
    }
    if components.len() != s.component_count {
        return Err(format!(
            "its residues use {} components, the system declares {}",
            components.len(),
            s.component_count
        ));
    }
    // Extra points (four-site water) are massless and of no element.
    let mut sites = vec![false; n];
    for (index, site) in s.virtual_sites.iter().enumerate() {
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
            return Err(format!(
                "virtual site {index} (atom {}, frame {:?}, weights {:?}) has an atom out of \
                 range or repeated, is a site twice, or its weights do not sum to 1",
                site.site, site.atoms, site.weights
            ));
        }
        sites[site.site] = true;
    }
    for (index, cmap) in s.cmaps.iter().enumerate() {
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
            return Err(format!(
                "CMAP term {index} (atoms {:?}, grid {}) has an atom out of range or repeated, or \
                 an invalid grid",
                cmap.atoms, cmap.grid
            ));
        }
    }
    for (i, a) in s.atoms.iter().enumerate() {
        let problem = if a.name.is_empty() || a.atom_type.is_empty() {
            Some("has no name or no atom type")
        } else if (a.element == 0) != sites[i] {
            Some("is of element 0 but not a virtual site, or a virtual site with an element")
        } else if ![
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
        {
            Some("has a non-finite charge, mass, Lennard-Jones parameter or coordinate")
        } else if if sites[i] { a.mass != 0. } else { a.mass <= 0. } {
            Some("has a mass that is not positive (or, for a virtual site, not zero)")
        } else if a.radius < 0. || a.epsilon < 0. {
            Some("has a negative Lennard-Jones parameter")
        } else if s.exclusions[i]
            .iter()
            .any(|&j| j >= n || j == i || !s.exclusions[j].contains(&i))
        {
            Some("has an exclusion out of range, of itself, or not excluded back")
        } else {
            None
        };
        if let Some(problem) = problem {
            return Err(format!(
                "atom {i} ({} {}) {problem}",
                s.residues
                    .get(a.residue)
                    .map_or("?", |residue| residue.name.as_str()),
                a.name
            ));
        }
    }
    let indices = |atoms: &[usize]| {
        atoms.iter().all(|&i| i < n)
            && atoms
                .iter()
                .enumerate()
                .all(|(i, a)| !atoms[..i].contains(a))
    };
    if let Some((index, b)) = s.bonds.iter().enumerate().find(|(_, b)| {
        !indices(&b.atoms)
            || !b.force.is_finite()
            || b.force < 0.
            || !b.length.is_finite()
            || b.length <= 0.
    }) {
        return Err(format!(
            "bond {index} (atoms {:?}) has an atom out of range or repeated, or an invalid \
             force constant or length",
            b.atoms
        ));
    }
    if let Some((index, a)) = s.angles.iter().enumerate().find(|(_, a)| {
        !indices(&a.atoms)
            || !a.force.is_finite()
            || a.force < 0.
            || !a.radians.is_finite()
            || a.radians <= 0.
            || a.radians > std::f64::consts::PI
    }) {
        return Err(format!(
            "angle {index} (atoms {:?}) has an atom out of range or repeated, or an invalid \
             force constant or angle",
            a.atoms
        ));
    }
    if let Some((index, d)) = s.dihedrals.iter().enumerate().find(|(_, d)| {
        !indices(&d.atoms)
            || ![d.force, d.phase, d.scee, d.scnb]
                .iter()
                .all(|x| x.is_finite())
            || d.scee <= 0.
            || d.scnb <= 0.
            || d.periodicity == 0
    }) {
        return Err(format!(
            "dihedral {index} (atoms {:?}) has an atom out of range or repeated, or an invalid \
             parameter",
            d.atoms
        ));
    }
    Ok(())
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
