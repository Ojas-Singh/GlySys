use std::collections::BTreeSet;

use crate::forcefield::{ParameterSet, TemplateSet};
use crate::model::{Angle, Atom, Bond, Residue, System, Vec3, VirtualSite};
use crate::{BuildError, BuildOptions, Counterion, Result, WaterModel};

/// Molarity of pure water at 25 °C (997.05 g/L, 18.015 g/mol).
const WATER_MOLAR: f64 = 55.34;
/// An ion replaces a water at least this far from every solute atom and, by
/// the minimum image, from every other ion, while such waters are left.
const ION_SEPARATION_ANGSTROM: f64 = 5.0;
/// A water's oxygen keeps at least this far from every solute atom.
const SOLUTE_OXYGEN_ANGSTROM: f64 = 2.4;
/// Two water oxygens keep at least this far apart (the closest pair in
/// Amber's equilibrated TIP3P box is 2.57 Å).
const WATER_OXYGEN_ANGSTROM: f64 = 2.5;
/// A water added to a seam keeps this far from every other water oxygen.
const SEAM_OXYGEN_ANGSTROM: f64 = 2.6;
/// A water's hydrogens keep at least this far from every atom of another
/// molecule, and its oxygen from every hydrogen of another water (the closest
/// such pair in the template box is 1.61 Å).
const HYDROGEN_ANGSTROM: f64 = 1.6;

/// The closest two waters may come, by the minimum image, before one of them
/// is removed: oxygen pairs and pairs with a hydrogen. Each limit lies under
/// the closest such pair inside the model's own box, so the template is never
/// thinned out, only its meetings with its periodic images and with shifted
/// copies.
#[derive(Clone, Copy)]
struct ClashLimits {
    oxygen: f64,
    hydrogen: f64,
}

impl ClashLimits {
    /// Closest pairs inside one cell, by the minimum image (oxygen-oxygen,
    /// pairs with a hydrogen): TIP3PBOX (and SPCBOX, the same coordinates)
    /// 2.568 and 1.611 Å, OPCBOX 2.586 and 1.715 Å, OPC3BOX 2.530 and
    /// 1.588 Å. TIP4PEWBOX overlaps its own image once (2.193 and 1.272 Å;
    /// next 2.472 and 1.581 Å), and that pair is removed.
    fn of(model: WaterModel) -> Self {
        match model {
            WaterModel::Tip3p | WaterModel::Spce | WaterModel::Opc => Self {
                oxygen: WATER_OXYGEN_ANGSTROM,
                hydrogen: HYDROGEN_ANGSTROM,
            },
            WaterModel::Opc3 => Self {
                oxygen: WATER_OXYGEN_ANGSTROM,
                hydrogen: 1.55,
            },
            WaterModel::Tip4pew => Self {
                oxygen: 2.45,
                hydrogen: 1.55,
            },
        }
    }
}
/// Waters whose oxygen lies this close to a face of the box are next to a
/// seam, where the tiling meets its own periodic image.
const SEAM_ANGSTROM: f64 = 4.0;
/// Shifted copies of the template tried, at most, to refill the seams.
const SEAM_OFFSETS: usize = 48;
/// A prepared box is refused if two heavy atoms of different molecules, or of
/// a molecule and its periodic image, are closer than this.
pub(crate) const HEAVY_ATOM_CONTACT_ANGSTROM: f64 = 2.2;
/// g/mL per amu/Å³.
const GRAMS_PER_ML_PER_AMU_PER_A3: f64 = 1.660_539_066_60;

#[derive(Clone)]
struct Water {
    positions: [Vec3; 3],
    /// Squared minimum-image distance from the oxygen to the nearest solute
    /// atom (infinite beyond [`ION_SEPARATION_ANGSTROM`] when no solute atom
    /// is that close).
    solute_distance2: f64,
    /// Seeded hash of the water's place in the tiling: the order in which
    /// waters are offered to the ions.
    tie: u64,
}

pub(crate) fn solvate_and_ionize(
    system: &mut System,
    templates: &TemplateSet,
    parameters: &ParameterSet,
    options: &BuildOptions,
) -> Result<()> {
    let mut minimum = Vec3 {
        x: f64::INFINITY,
        y: f64::INFINITY,
        z: f64::INFINITY,
    };
    let mut maximum = Vec3 {
        x: f64::NEG_INFINITY,
        y: f64::NEG_INFINITY,
        z: f64::NEG_INFINITY,
    };
    for atom in &system.atoms {
        minimum.x = minimum.x.min(atom.position.x);
        minimum.y = minimum.y.min(atom.position.y);
        minimum.z = minimum.z.min(atom.position.z);
        maximum.x = maximum.x.max(atom.position.x);
        maximum.y = maximum.y.max(atom.position.y);
        maximum.z = maximum.z.max(atom.position.z);
    }
    let box_lengths = [
        maximum.x - minimum.x + 2.0 * options.padding_angstrom,
        maximum.y - minimum.y + 2.0 * options.padding_angstrom,
        maximum.z - minimum.z + 2.0 * options.padding_angstrom,
    ];
    let solute_center = Vec3 {
        x: (minimum.x + maximum.x) * 0.5,
        y: (minimum.y + maximum.y) * 0.5,
        z: (minimum.z + maximum.z) * 0.5,
    };
    let shift = Vec3 {
        x: box_lengths[0] * 0.5 - solute_center.x,
        y: box_lengths[1] * 0.5 - solute_center.y,
        z: box_lengths[2] * 0.5 - solute_center.z,
    };
    for atom in &mut system.atoms {
        atom.position.x += shift.x;
        atom.position.y += shift.y;
        atom.position.z += shift.z;
    }
    system.box_angstrom = box_lengths;

    let model = options.water_model;
    let (box_template, cell) = templates.water_box();
    let sites = if model.has_extra_point() { 4 } else { 3 };
    let box_waters = box_template.atoms.chunks(sites).collect::<Vec<_>>();
    if box_template.atoms.len() % sites != 0
        || box_waters.iter().any(|water| {
            water[0].element != 8
                || water[1].element != 1
                || water[2].element != 1
                || water.get(3).is_some_and(|site| site.element != 0)
        })
    {
        return Err(BuildError::ForceField(format!(
            "{} box is not a list of O, H, H{} waters",
            model.label(),
            if sites == 4 { ", EP" } else { "" }
        )));
    }
    let template = periodic_template(
        box_waters
            .iter()
            .map(|water| [water[0].position, water[1].position, water[2].position]),
        cell,
    );
    let mut solute = PeriodicGrid::new(box_lengths, ION_SEPARATION_ANGSTROM);
    for (index, atom) in system.atoms[..system.solute_atom_count].iter().enumerate() {
        solute.insert(atom.position, index);
    }
    let waters = fill_box(
        &template,
        &solute,
        box_lengths,
        options.seed,
        cell,
        ClashLimits::of(model),
    );

    let solute_charge = system.atoms[..system.solute_atom_count]
        .iter()
        .map(|atom| atom.charge)
        .sum::<f64>()
        .round() as i64;
    let (counter_cation, divalent_counterions) = if options.add_ions {
        divalent_neutralization(solute_charge, options.counterion)
    } else {
        (Ion::Sodium, 0)
    };
    let residual_charge = solute_charge + 2 * divalent_counterions as i64;
    let (sodium, chloride, calcium, magnesium) = if options.add_ions {
        bath_ions(
            waters.len(),
            divalent_counterions,
            residual_charge,
            options.salt_molar,
            options.cacl2_molar,
            options.mgcl2_molar,
        )
    } else {
        (0, 0, 0, 0)
    };
    let requested = divalent_counterions + sodium + chloride + 3 * (calcium + magnesium);
    if requested > waters.len() {
        return Err(BuildError::InsufficientSolvent {
            requested,
            available: waters.len(),
        });
    }
    let selected = place_ions(
        &waters,
        box_lengths,
        &std::iter::repeat_n(counter_cation, divalent_counterions)
            .chain(ion_schedule(
                sodium,
                chloride,
                residual_charge,
                calcium,
                magnesium,
            ))
            .collect::<Vec<_>>(),
    );
    let replaced = selected
        .iter()
        .map(|(water, _)| *water)
        .collect::<BTreeSet<_>>();

    let model_water = (model != WaterModel::Tip3p)
        .then(|| ModelWater::new(box_waters[0], parameters))
        .transpose()?;
    let (ow_radius, ow_epsilon) = parameters.nonbonded("OW")?;
    let (hw_radius, hw_epsilon) = parameters.nonbonded("HW")?;
    let oh = parameters.bond("OW", "HW")?;
    let hoh = parameters.angle("HW", "OW", "HW")?;
    for (water_index, water) in waters.iter().enumerate() {
        if replaced.contains(&water_index) {
            continue;
        }
        if let Some(model_water) = &model_water {
            model_water.add(system, water.positions);
            continue;
        }
        let residue_index = system.residues.len();
        let first_atom = system.atoms.len();
        let component = system.component_count;
        for (name, atom_type, element, charge, mass, radius, epsilon, position) in [
            (
                "O",
                "OW",
                8,
                -0.834,
                16.0,
                ow_radius,
                ow_epsilon,
                water.positions[0],
            ),
            (
                "H1",
                "HW",
                1,
                0.417,
                1.008,
                hw_radius,
                hw_epsilon,
                water.positions[1],
            ),
            (
                "H2",
                "HW",
                1,
                0.417,
                1.008,
                hw_radius,
                hw_epsilon,
                water.positions[2],
            ),
        ] {
            system.atoms.push(Atom {
                name: name.into(),
                atom_type: atom_type.into(),
                element,
                residue: residue_index,
                charge,
                mass,
                radius,
                epsilon,
                position,
            });
        }
        system.bonds.push(Bond {
            atoms: [first_atom, first_atom + 1],
            force: oh.force,
            length: oh.length,
        });
        system.bonds.push(Bond {
            atoms: [first_atom, first_atom + 2],
            force: oh.force,
            length: oh.length,
        });
        system.angles.push(Angle {
            atoms: [first_atom + 1, first_atom, first_atom + 2],
            force: hoh.force,
            radians: hoh.degrees.to_radians(),
        });
        system.exclusions.extend([
            BTreeSet::from([first_atom + 1, first_atom + 2]),
            BTreeSet::from([first_atom, first_atom + 2]),
            BTreeSet::from([first_atom, first_atom + 1]),
        ]);
        system.residues.push(Residue {
            name: "WAT".into(),
            number: residue_index as i32 + 1,
            insertion_code: None,
            chain: "W".into(),
            first_atom,
            atom_count: 3,
            component,
        });
        system.component_count += 1;
        system.water_residue_count += 1;
    }
    for (water_index, ion) in selected {
        add_ion(
            system,
            templates,
            parameters,
            ion.template(),
            ion.residue(),
            waters[water_index].positions[0],
        )?;
        match ion {
            Ion::Sodium => system.sodium_count += 1,
            Ion::Chloride => system.chloride_count += 1,
            Ion::Calcium => system.calcium_count += 1,
            Ion::Magnesium => system.magnesium_count += 1,
        }
    }
    Ok(())
}

/// A water of a model other than TIP3P, as tleap writes it: the atoms,
/// charges and types of the model's box, O-H, O-H and H-H bonds and no
/// H-O-H angle, and for a four-site model the extra point, bonded to the
/// oxygen and placed as a virtual site from O, H1 and H2.
struct ModelWater {
    atoms: Vec<Atom>,
    oh: crate::forcefield::BondParameter,
    hh: crate::forcefield::BondParameter,
    /// O-EP bond and the weights of O, H1, H2 that place the extra point.
    extra_point: Option<(crate::forcefield::BondParameter, [f64; 3])>,
}

impl ModelWater {
    fn new(
        template: &[crate::forcefield::TemplateAtom],
        parameters: &ParameterSet,
    ) -> Result<Self> {
        let atoms = template
            .iter()
            .map(|atom| {
                let (radius, epsilon) = parameters.nonbonded(&atom.atom_type)?;
                Ok(Atom {
                    name: atom.name.clone(),
                    atom_type: atom.atom_type.clone(),
                    element: atom.element,
                    residue: 0,
                    charge: atom.charge,
                    mass: parameters.mass(&atom.atom_type, atom.element),
                    radius,
                    epsilon,
                    position: atom.position,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let oh = parameters.bond(&atoms[0].atom_type, &atoms[1].atom_type)?;
        let hh = parameters.bond(&atoms[1].atom_type, &atoms[2].atom_type)?;
        let extra_point = atoms
            .get(3)
            .map(|site| -> Result<_> {
                let oe = parameters.bond(&atoms[0].atom_type, &site.atom_type)?;
                // The site lies on the bisector, d(O-EP) from the oxygen:
                // OpenMM's reading of an Amber four-site water.
                let height = (oh.length * oh.length - 0.25 * hh.length * hh.length).sqrt();
                let weight = oe.length / height;
                Ok((oe, [1.0 - weight, 0.5 * weight, 0.5 * weight]))
            })
            .transpose()?;
        Ok(Self {
            atoms,
            oh,
            hh,
            extra_point,
        })
    }

    fn add(&self, system: &mut System, positions: [Vec3; 3]) {
        let residue_index = system.residues.len();
        let first = system.atoms.len();
        let count = self.atoms.len();
        for (index, atom) in self.atoms.iter().enumerate() {
            let mut atom = atom.clone();
            atom.residue = residue_index;
            if let Some(position) = positions.get(index) {
                atom.position = *position;
            }
            system.atoms.push(atom);
        }
        for (pair, parameter) in [
            ([first, first + 1], self.oh),
            ([first, first + 2], self.oh),
            ([first + 1, first + 2], self.hh),
        ] {
            system.bonds.push(Bond {
                atoms: pair,
                force: parameter.force,
                length: parameter.length,
            });
        }
        if let Some((oe, weights)) = self.extra_point {
            system.bonds.push(Bond {
                atoms: [first, first + 3],
                force: oe.force,
                length: oe.length,
            });
            let [o, h1, h2] = positions;
            system.atoms[first + 3].position = Vec3 {
                x: weights[0] * o.x + weights[1] * h1.x + weights[2] * h2.x,
                y: weights[0] * o.y + weights[1] * h1.y + weights[2] * h2.y,
                z: weights[0] * o.z + weights[1] * h1.z + weights[2] * h2.z,
            };
            system.virtual_sites.push(VirtualSite {
                site: first + 3,
                atoms: [first, first + 1, first + 2],
                weights,
            });
        }
        for atom in first..first + count {
            system.exclusions.push(
                (first..first + count)
                    .filter(|other| *other != atom)
                    .collect(),
            );
        }
        system.residues.push(Residue {
            name: "WAT".into(),
            number: residue_index as i32 + 1,
            insertion_code: None,
            chain: "W".into(),
            first_atom: first,
            atom_count: count,
            component: system.component_count,
        });
        system.component_count += 1;
        system.water_residue_count += 1;
    }
}

/// The template's waters, each moved by whole template lengths so that its
/// oxygen lies in [0, length) on every axis: one period of the tiling.
fn periodic_template(waters: impl Iterator<Item = [Vec3; 3]>, cell: [f64; 3]) -> Vec<[Vec3; 3]> {
    waters
        .map(|positions| {
            let oxygen = positions[0];
            let shift = Vec3 {
                x: -cell[0] * (oxygen.x / cell[0]).floor(),
                y: -cell[1] * (oxygen.y / cell[1]).floor(),
                z: -cell[2] * (oxygen.z / cell[2]).floor(),
            };
            positions.map(|position| translate(position, shift))
        })
        .collect()
}

fn translate(position: Vec3, shift: Vec3) -> Vec3 {
    Vec3 {
        x: position.x + shift.x,
        y: position.y + shift.y,
        z: position.z + shift.z,
    }
}

/// Visit, in tiling order, every water of the template tiled from `origin`
/// whose oxygen lies in the box, with a key unique within one tiling.
fn tile(
    template: &[[Vec3; 3]],
    box_lengths: [f64; 3],
    origin: [f64; 3],
    cell: [f64; 3],
    mut visit: impl FnMut(u64, [Vec3; 3]),
) {
    let tiles = |axis: usize| {
        let first = (-origin[axis] / cell[axis]).floor() as i64;
        let last = ((box_lengths[axis] - origin[axis]) / cell[axis]).ceil() as i64;
        first..last
    };
    for ix in tiles(0) {
        for iy in tiles(1) {
            for iz in tiles(2) {
                let shift = Vec3 {
                    x: origin[0] + ix as f64 * cell[0],
                    y: origin[1] + iy as f64 * cell[1],
                    z: origin[2] + iz as f64 * cell[2],
                };
                for (index, water) in template.iter().enumerate() {
                    let positions = water.map(|position| translate(position, shift));
                    let oxygen = positions[0];
                    let inside = [oxygen.x, oxygen.y, oxygen.z]
                        .iter()
                        .zip(box_lengths)
                        .all(|(&coordinate, length)| (0.0..length).contains(&coordinate));
                    if inside {
                        let key = ((ix + 1) as u64) << 40
                            ^ ((iy + 1) as u64) << 24
                            ^ ((iz + 1) as u64) << 8
                            ^ index as u64;
                        visit(key, positions);
                    }
                }
            }
        }
    }
}

/// How a water stands to the solute, by the minimum image.
enum SoluteContact {
    /// Its oxygen is within [`SOLUTE_OXYGEN_ANGSTROM`] of a solute atom.
    Oxygen,
    /// Its oxygen is clear, a hydrogen within [`HYDROGEN_ANGSTROM`].
    Hydrogen,
    /// Clear; the squared distance from the oxygen to the nearest solute atom.
    Clear(f64),
}

fn solute_contact(solute: &PeriodicGrid, positions: &[Vec3; 3]) -> SoluteContact {
    let mut nearest = f64::INFINITY;
    solute.visit(positions[0], |_, distance2| {
        nearest = nearest.min(distance2)
    });
    if nearest < SOLUTE_OXYGEN_ANGSTROM.powi(2) {
        return SoluteContact::Oxygen;
    }
    let mut hydrogen = f64::INFINITY;
    for position in &positions[1..] {
        solute.visit(*position, |_, distance2| hydrogen = hydrogen.min(distance2));
    }
    if hydrogen < HYDROGEN_ANGSTROM.powi(2) {
        SoluteContact::Hydrogen
    } else {
        SoluteContact::Clear(nearest)
    }
}

/// Whether atom `atom` of a water at `position` clashes with any atom in
/// `waters` (tagged `3 × water + atom`, oxygen first), other than those of
/// water `own`: oxygens closer than `oxygen_limit`, any pair with a hydrogen
/// closer than [`HYDROGEN_ANGSTROM`].
fn water_clashes(
    waters: &PeriodicGrid,
    position: Vec3,
    atom: usize,
    own: Option<usize>,
    oxygen_limit: f64,
    hydrogen_limit: f64,
    mut clash: impl FnMut(usize),
) {
    waters.visit(position, |tag, distance2| {
        if Some(tag / 3) == own {
            return;
        }
        let limit = if atom == 0 && tag % 3 == 0 {
            oxygen_limit
        } else {
            hydrogen_limit
        };
        if distance2 < limit * limit {
            clash(tag / 3);
        }
    });
}

/// Fill the box with the template's waters, clear of the solute and of each
/// other by the minimum image.
///
/// The template is an equilibrated periodic box (Amber's TIP3PBOX, 216
/// waters in 18.77 Å), tiled from one corner of the box. The tiling is
/// periodic in the template's length, not in the box's, so at each pair of
/// opposite faces it meets its own periodic image out of register: some waters
/// there overlap and others leave gaps. Waters that clash with the solute are
/// left out; of the waters that clash with each other, the one in the most
/// clashes is removed until none is left. The seams are then refilled with
/// waters from shifted copies of the template that clash with nothing, until
/// the box holds as many waters as the tiling put clear of the solute's atoms
/// (the template's density), or [`SEAM_OFFSETS`] copies have been tried.
fn fill_box(
    template: &[[Vec3; 3]],
    solute: &PeriodicGrid,
    box_lengths: [f64; 3],
    seed: u64,
    cell: [f64; 3],
    limits: ClashLimits,
) -> Vec<Water> {
    let mut target = 0usize;
    let mut waters = Vec::new();
    tile(
        template,
        box_lengths,
        [0.0; 3],
        cell,
        |key, positions| match solute_contact(solute, &positions) {
            SoluteContact::Oxygen => {}
            SoluteContact::Hydrogen => target += 1,
            SoluteContact::Clear(solute_distance2) => {
                target += 1;
                waters.push(Water {
                    positions,
                    solute_distance2,
                    tie: splitmix64(seed ^ key),
                });
            }
        },
    );
    let reach = WATER_OXYGEN_ANGSTROM.max(SEAM_OXYGEN_ANGSTROM);
    let mut grid = PeriodicGrid::new(box_lengths, reach);
    for (index, water) in waters.iter().enumerate() {
        for (atom, position) in water.positions.iter().enumerate() {
            grid.insert(*position, 3 * index + atom);
        }
    }
    let mut clashes = vec![BTreeSet::new(); waters.len()];
    for (index, water) in waters.iter().enumerate() {
        for (atom, position) in water.positions.iter().enumerate() {
            water_clashes(
                &grid,
                *position,
                atom,
                Some(index),
                limits.oxygen,
                limits.hydrogen,
                |other| {
                    clashes[index].insert(other);
                },
            );
        }
    }
    // Each clash is found from both waters, so `clashes` is symmetric. The
    // water in the most clashes goes first (the later one in the tiling on a
    // tie), until no clash is left.
    let mut queue = clashes
        .iter()
        .enumerate()
        .filter(|(_, others)| !others.is_empty())
        .map(|(index, others)| (others.len(), index))
        .collect::<BTreeSet<_>>();
    let mut removed = vec![false; waters.len()];
    while let Some((_, index)) = queue.pop_last() {
        removed[index] = true;
        for other in std::mem::take(&mut clashes[index]) {
            queue.remove(&(clashes[other].len(), other));
            clashes[other].remove(&index);
            if !clashes[other].is_empty() {
                queue.insert((clashes[other].len(), other));
            }
        }
    }
    let mut kept = 0;
    waters.retain(|_| {
        kept += 1;
        !removed[kept - 1]
    });

    let mut grid = PeriodicGrid::new(box_lengths, reach);
    for (index, water) in waters.iter().enumerate() {
        for (atom, position) in water.positions.iter().enumerate() {
            grid.insert(*position, 3 * index + atom);
        }
    }
    // Shifted copies of the template, their origins spread through one
    // template cell by the R3 low-discrepancy sequence.
    const R3: [f64; 3] = [
        0.754_877_666_246_692_7,
        0.569_840_290_998_053_2,
        0.430_159_709_001_946_7,
    ];
    for copy in 1..=SEAM_OFFSETS {
        if waters.len() >= target {
            break;
        }
        let origin = std::array::from_fn(|axis| (copy as f64 * R3[axis]).fract() * cell[axis]);
        tile(template, box_lengths, origin, cell, |key, positions| {
            let oxygen = [positions[0].x, positions[0].y, positions[0].z];
            let at_seam = oxygen
                .iter()
                .zip(box_lengths)
                .any(|(&coordinate, length)| coordinate.min(length - coordinate) < SEAM_ANGSTROM);
            if waters.len() >= target || !at_seam {
                return;
            }
            let SoluteContact::Clear(solute_distance2) = solute_contact(solute, &positions) else {
                return;
            };
            let mut clear = true;
            for (atom, position) in positions.iter().enumerate() {
                water_clashes(
                    &grid,
                    *position,
                    atom,
                    None,
                    SEAM_OXYGEN_ANGSTROM,
                    limits.hydrogen,
                    |_| {
                        clear = false;
                    },
                );
            }
            if clear {
                let index = waters.len();
                for (atom, position) in positions.iter().enumerate() {
                    grid.insert(*position, 3 * index + atom);
                }
                waters.push(Water {
                    positions,
                    solute_distance2,
                    tie: splitmix64(seed ^ key ^ (copy as u64) << 56),
                });
            }
        });
    }
    waters
}

/// Squared distance between two points by the minimum image of a
/// rectangular box.
fn image_distance2(a: Vec3, b: Vec3, box_lengths: [f64; 3]) -> f64 {
    let image = |delta: f64, length: f64| delta - length * (delta / length).round();
    image(a.x - b.x, box_lengths[0]).powi(2)
        + image(a.y - b.y, box_lengths[1]).powi(2)
        + image(a.z - b.z, box_lengths[2]).powi(2)
}

/// Points of a rectangular periodic box sorted into cells at least `reach`
/// wide, so that every point within `reach` of a position, by the minimum
/// image, lies in the cells around it.
struct PeriodicGrid {
    box_lengths: [f64; 3],
    counts: [usize; 3],
    cells: Vec<Vec<(Vec3, usize)>>,
}

impl PeriodicGrid {
    fn new(box_lengths: [f64; 3], reach: f64) -> Self {
        let counts = box_lengths.map(|length| ((length / reach).floor() as usize).max(1));
        Self {
            box_lengths,
            counts,
            cells: vec![Vec::new(); counts.iter().product()],
        }
    }

    fn cell(&self, position: Vec3) -> [usize; 3] {
        let coordinates = [position.x, position.y, position.z];
        std::array::from_fn(|axis| {
            let length = self.box_lengths[axis];
            let wrapped = coordinates[axis] - length * (coordinates[axis] / length).floor();
            ((wrapped / length * self.counts[axis] as f64) as usize).min(self.counts[axis] - 1)
        })
    }

    fn index(&self, cell: [usize; 3]) -> usize {
        (cell[0] * self.counts[1] + cell[1]) * self.counts[2] + cell[2]
    }

    fn insert(&mut self, position: Vec3, tag: usize) {
        let index = self.index(self.cell(position));
        self.cells[index].push((position, tag));
    }

    /// Visit every point in the cells around `position`, each once, with its
    /// squared minimum-image distance from `position`.
    fn visit(&self, position: Vec3, mut visit: impl FnMut(usize, f64)) {
        let centre = self.cell(position);
        // the cells along one axis, each once when the box has fewer than three
        let around = |axis: usize| -> ([usize; 3], usize) {
            let (count, centre) = (self.counts[axis], centre[axis]);
            match count {
                1 => ([0; 3], 1),
                2 => ([0, 1, 0], 2),
                _ => (
                    [(centre + count - 1) % count, centre, (centre + 1) % count],
                    3,
                ),
            }
        };
        let ((xs, nx), (ys, ny), (zs, nz)) = (around(0), around(1), around(2));
        for &x in &xs[..nx] {
            for &y in &ys[..ny] {
                for &z in &zs[..nz] {
                    for &(point, tag) in &self.cells[self.index([x, y, z])] {
                        visit(tag, image_distance2(position, point, self.box_lengths));
                    }
                }
            }
        }
    }
}

/// The closest minimum-image contacts of a periodic box and its density.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BoxCheck {
    /// Closest pair of any atoms: (distance in Å, atom, atom).
    pub closest: Option<(f64, usize, usize)>,
    /// Closest pair of heavy atoms.
    pub closest_heavy: Option<(f64, usize, usize)>,
    pub density_g_ml: f64,
}

/// Contacts of the box as written, by the minimum image: pairs of atoms in
/// two different molecules, or in one molecule and its periodic image, within
/// 3 Å. Pairs of solute atoms in the same image are the input's own geometry
/// (metal coordination, contacts between chains) and are not counted.
/// Refuses a box with a heavy-atom contact under
/// [`HEAVY_ATOM_CONTACT_ANGSTROM`]: two molecules in each other or a solute
/// that reaches its own image.
pub(crate) fn check_box(system: &System) -> Result<BoxCheck> {
    const REACH: f64 = 3.0;
    let box_lengths = system.box_angstrom;
    // Extra points of four-site water are not atoms: they are left out.
    let mut site = vec![false; system.atoms.len()];
    for virtual_site in &system.virtual_sites {
        site[virtual_site.site] = true;
    }
    let mut grid = PeriodicGrid::new(box_lengths, REACH);
    for (index, atom) in system.atoms.iter().enumerate() {
        if !site[index] {
            grid.insert(atom.position, index);
        }
    }
    let component = |atom: usize| system.residues[system.atoms[atom].residue].component;
    let solute = system.solute_atom_count;
    let mut closest: Option<(f64, usize, usize)> = None;
    let mut closest_heavy: Option<(f64, usize, usize)> = None;
    for (index, atom) in system.atoms.iter().enumerate() {
        if site[index] {
            continue;
        }
        grid.visit(atom.position, |other, distance2| {
            if other <= index || distance2 >= REACH * REACH {
                return;
            }
            let second = &system.atoms[other];
            let through_image = [
                (atom.position.x - second.position.x, box_lengths[0]),
                (atom.position.y - second.position.y, box_lengths[1]),
                (atom.position.z - second.position.z, box_lengths[2]),
            ]
            .iter()
            .any(|(delta, length)| (delta / length).round() != 0.0);
            if !through_image
                && (component(index) == component(other) || (index < solute && other < solute))
            {
                return;
            }
            let distance = distance2.sqrt();
            if closest.is_none_or(|(best, _, _)| distance < best) {
                closest = Some((distance, index, other));
            }
            if atom.element != 1
                && second.element != 1
                && closest_heavy.is_none_or(|(best, _, _)| distance < best)
            {
                closest_heavy = Some((distance, index, other));
            }
        });
    }
    if let Some((distance, first, second)) = closest_heavy
        && distance < HEAVY_ATOM_CONTACT_ANGSTROM
    {
        return Err(BuildError::BoxContact(format!(
            "{} and {} are {distance:.3} Å apart by the minimum image (limit {HEAVY_ATOM_CONTACT_ANGSTROM} Å); a solute that reaches its own periodic image needs a larger padding",
            atom_label(system, first),
            atom_label(system, second)
        )));
    }
    let mass = system.atoms.iter().map(|atom| atom.mass).sum::<f64>();
    let volume = box_lengths.iter().product::<f64>();
    Ok(BoxCheck {
        closest,
        closest_heavy,
        density_g_ml: mass / volume * GRAMS_PER_ML_PER_AMU_PER_A3,
    })
}

/// `chain:number residue atom`, e.g. `W:812 WAT O` (`12 ALA CB` without a
/// chain).
pub(crate) fn atom_label(system: &System, atom: usize) -> String {
    let residue = &system.residues[system.atoms[atom].residue];
    let chain = if residue.chain.is_empty() {
        String::new()
    } else {
        format!("{}:", residue.chain)
    };
    format!(
        "{chain}{}{} {} {}",
        residue.number,
        residue.insertion_code.map(String::from).unwrap_or_default(),
        residue.name,
        system.atoms[atom].name
    )
}

/// An ion of the bath: Na+ and Cl- (Joung-Cheatham), Ca2+ and Mg2+ (Li/Merz
/// 12-6 compromise set, as for structural metal ions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ion {
    Sodium,
    Chloride,
    Calcium,
    Magnesium,
}

impl Ion {
    fn template(self) -> &'static str {
        match self {
            Ion::Sodium => "Na+",
            Ion::Chloride => "Cl-",
            Ion::Calcium => "CA",
            Ion::Magnesium => "MG",
        }
    }

    fn residue(self) -> &'static str {
        match self {
            Ion::Sodium => "NA",
            Ion::Chloride => "CL",
            Ion::Calcium => "CA",
            Ion::Magnesium => "MG",
        }
    }
}

/// The divalent cations that neutralize a solute of charge `solute_charge`
/// when `counterion` asks for them: one per two negative charges (an odd
/// charge is left for one Na+ of the NaCl); none for a positive or neutral
/// solute, or with sodium counterions.
fn divalent_neutralization(solute_charge: i64, counterion: Counterion) -> (Ion, usize) {
    let pairs = usize::try_from((-solute_charge).max(0) / 2).unwrap_or(0);
    match counterion {
        Counterion::Sodium => (Ion::Sodium, 0),
        Counterion::Calcium => (Ion::Calcium, pairs),
        Counterion::Magnesium => (Ion::Magnesium, pairs),
    }
}

/// Divalent cations of a CaCl2 or MgCl2 concentration `molar` among `waters`
/// water molecules (each comes with two chloride ions, so the salt adds no
/// charge; the solute is neutralized by the NaCl of [`ion_counts`]).
fn divalent_count(waters: f64, molar: f64) -> usize {
    (molar * waters / WATER_MOLAR).round().max(0.0) as usize
}

/// Na+, Cl-, Ca2+ and Mg2+ of the bath for a box of `available` waters, of
/// which `counterions` are already taken by divalent counter-ions, around a
/// solute whose charge left to neutralize is `charge`.
///
/// Every ion takes the place of one water, so the concentrations are counted
/// from the water left in the box once the ions are in (N0 = c × waters left
/// / 55.34 M), not from the waters there were before. The number left depends
/// on the counts, so it is found by iteration; each ion changes it by one
/// water and the counts by about 0.005 ions, so a few steps converge. The
/// equation is solved before the counts are rounded: on a rounding boundary
/// no whole count fits its own water exactly (the example glycoprotein at
/// 10 Å padding: 111 Na+ leave water for 111.501, 112 leave water for 111.496;
/// the solution is 111.499 and gives 111).
fn bath_ions(
    available: usize,
    counterions: usize,
    charge: i64,
    salt_molar: f64,
    cacl2_molar: f64,
    mgcl2_molar: f64,
) -> (usize, usize, usize, usize) {
    let half = charge.unsigned_abs() as f64 / 2.0;
    let mut waters = available as f64;
    for _ in 0..64 {
        let pairs = salt_molar * waters / WATER_MOLAR;
        let divalent = (cacl2_molar + mgcl2_molar) * waters / WATER_MOLAR;
        let ions = counterions as f64 + 2.0 * pairs.hypot(half) + 3.0 * divalent;
        let left = (available as f64 - ions).max(0.0);
        if (left - waters).abs() < 1.0e-9 {
            break;
        }
        waters = left;
    }
    let (sodium, chloride) = ion_counts(waters, charge, salt_molar);
    (
        sodium,
        chloride,
        divalent_count(waters, cacl2_molar),
        divalent_count(waters, mgcl2_molar),
    )
}

fn add_ion(
    system: &mut System,
    templates: &TemplateSet,
    parameters: &ParameterSet,
    template_name: &str,
    residue_name: &str,
    position: Vec3,
) -> Result<()> {
    let template = templates
        .ion(template_name)
        .ok_or_else(|| BuildError::ForceField(format!("missing {template_name} ion template")))?;
    let source = template
        .atoms
        .first()
        .ok_or_else(|| BuildError::ForceField(format!("empty {template_name} ion template")))?;
    let (radius, epsilon) = parameters.nonbonded(&source.atom_type)?;
    let residue_index = system.residues.len();
    let first_atom = system.atoms.len();
    system.atoms.push(Atom {
        name: residue_name.into(),
        atom_type: source.atom_type.clone(),
        element: source.element,
        residue: residue_index,
        charge: source.charge,
        mass: parameters.mass(&source.atom_type, source.element),
        radius,
        epsilon,
        position,
    });
    system.exclusions.push(BTreeSet::new());
    system.residues.push(Residue {
        name: residue_name.into(),
        number: residue_index as i32 + 1,
        insertion_code: None,
        chain: "I".into(),
        first_atom,
        atom_count: 1,
        component: system.component_count,
    });
    system.component_count += 1;
    Ok(())
}

/// Sodium and chloride ions for a solute of charge `solute_charge` (in e)
/// among `waters` water molecules, at a salt concentration of `salt_molar`.
///
/// The counts follow SLTCAP (Schmit, Kariyawasam, Needham and Smith, J. Chem.
/// Theory Comput. 2018, 14, 1823). With N0 the ion pairs that the water alone
/// would hold at that concentration, the box is in equilibrium with a bath of
/// the same concentration when N+ N- = N0^2, and it is neutral when
/// N+ - N- = -Q, which gives N+- = sqrt(N0^2 + Q^2/4) -+ Q/2. A charged solute
/// therefore brings fewer co-ions as well as more counter-ions; a neutral one
/// gets N0 pairs, and without salt only the neutralizing counter-ions remain.
/// N0 is counted from the water molecules, not from the volume of the box as
/// built, which also holds the solute and relaxes under pressure coupling.
fn ion_counts(waters: f64, solute_charge: i64, salt_molar: f64) -> (usize, usize) {
    let pairs_in_water = salt_molar * waters / WATER_MOLAR;
    let excess = usize::try_from(solute_charge.unsigned_abs()).unwrap_or(usize::MAX);
    let half = excess as f64 / 2.0;
    let co_ions = (pairs_in_water.hypot(half) - half).round().max(0.0) as usize;
    let counter_ions = co_ions.saturating_add(excess);
    if solute_charge < 0 {
        (counter_ions, co_ions)
    } else {
        (co_ions, counter_ions)
    }
}

/// Choose the water each ion of `schedule` replaces (`true`: sodium).
///
/// The ions are spread through the solvent the way salt is in solution: the
/// waters are offered in a seeded pseudo-random order, and an ion takes the
/// first one that is `ION_SEPARATION_ANGSTROM` from the solute and from the
/// ions already placed, across the periodic faces of the box as well. Where
/// the box has no such water left, the distance to the solute is given up
/// first, then the distance between ions.
///
/// Ions used to go where the solute's own electrostatic potential was lowest
/// (sodium) or highest (chloride), without the potential of the ions already
/// placed. Around a charged solute that put every counter-ion on its surface
/// and every co-ion in one cluster in the far corner of the box.
fn place_ions(waters: &[Water], box_lengths: [f64; 3], schedule: &[Ion]) -> Vec<(usize, Ion)> {
    let separation2 = ION_SEPARATION_ANGSTROM.powi(2);
    let apart = |left: usize, right: usize| {
        image_distance2(
            waters[left].positions[0],
            waters[right].positions[0],
            box_lengths,
        ) >= separation2
    };
    let mut available = (0..waters.len()).collect::<Vec<_>>();
    available.sort_by_key(|&water| (waters[water].tie, water));
    let mut selected = Vec::<(usize, Ion)>::with_capacity(schedule.len());
    for &ion in schedule {
        let clear_of_ions =
            |candidate: usize| selected.iter().all(|&(placed, _)| apart(candidate, placed));
        let position = available
            .iter()
            .position(|&candidate| {
                waters[candidate].solute_distance2 >= separation2 && clear_of_ions(candidate)
            })
            .or_else(|| {
                available
                    .iter()
                    .position(|&candidate| clear_of_ions(candidate))
            })
            .unwrap_or(0);
        selected.push((available.remove(position), ion));
    }
    selected
}

/// The order ions are placed in: the counter-ions that neutralize the solute,
/// then the NaCl pairs, then each Ca2+ and Mg2+ with its two Cl-.
fn ion_schedule(
    sodium: usize,
    chloride: usize,
    solute_charge: i64,
    calcium: usize,
    magnesium: usize,
) -> Vec<Ion> {
    let mut result = Vec::with_capacity(sodium + chloride + 3 * (calcium + magnesium));
    let neutral_sodium = usize::try_from((-solute_charge).max(0)).unwrap_or(0);
    let neutral_chloride = usize::try_from(solute_charge.max(0)).unwrap_or(0);
    result.extend(std::iter::repeat_n(Ion::Sodium, neutral_sodium));
    result.extend(std::iter::repeat_n(Ion::Chloride, neutral_chloride));
    let pairs = sodium
        .saturating_sub(neutral_sodium)
        .min(chloride.saturating_sub(neutral_chloride));
    for _ in 0..pairs {
        result.push(Ion::Sodium);
        result.push(Ion::Chloride);
    }
    for (cation, count) in [(Ion::Calcium, calcium), (Ion::Magnesium, magnesium)] {
        for _ in 0..count {
            result.extend([cation, Ion::Chloride, Ion::Chloride]);
        }
    }
    result
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ion_schedule_starts_with_neutralization() {
        use Ion::{Chloride as Cl, Sodium as Na};
        assert_eq!(ion_schedule(4, 2, -2, 0, 0), vec![Na, Na, Na, Cl, Na, Cl]);
        assert_eq!(ion_schedule(1, 3, 2, 0, 0), vec![Cl, Cl, Na, Cl]);
    }

    #[test]
    fn divalent_counterions_take_two_charges_each() {
        assert_eq!(
            divalent_neutralization(-6, Counterion::Calcium),
            (Ion::Calcium, 3)
        );
        assert_eq!(
            divalent_neutralization(-5, Counterion::Magnesium),
            (Ion::Magnesium, 2)
        );
        assert_eq!(divalent_neutralization(-6, Counterion::Sodium).1, 0);
        assert_eq!(divalent_neutralization(3, Counterion::Calcium).1, 0);
        // the odd charge left is neutralized by one Na+ of the NaCl
        assert_eq!(ion_counts(2000.0, -5 + 2 * 2, 0.0), (1, 0));
    }

    #[test]
    fn divalent_salts_come_with_two_chlorides_each() {
        use Ion::{Calcium as Ca, Chloride as Cl, Magnesium as Mg, Sodium as Na};
        let schedule = ion_schedule(2, 1, -1, 2, 1);
        assert_eq!(
            schedule,
            vec![Na, Na, Cl, Ca, Cl, Cl, Ca, Cl, Cl, Mg, Cl, Cl]
        );
        let charge = |ion: &Ion| match ion {
            Na => 1,
            Cl => -1,
            Ca | Mg => 2,
        };
        // the ions neutralize a solute of charge -1
        assert_eq!(schedule.iter().map(charge).sum::<i64>(), 1);
        // 0.01 M CaCl2 in 5,551 waters (0.1 L of them would be 5,551 mol at 55.5 M): one Ca2+
        assert_eq!(divalent_count(5551.0, 0.01), 1);
        assert_eq!(divalent_count(5551.0, 0.0), 0);
    }

    /// Waters on a 3 Å lattice in a 30 Å box, around a solute atom at its centre.
    fn lattice() -> (Vec<Water>, [f64; 3]) {
        let centre = Vec3 {
            x: 15.0,
            y: 15.0,
            z: 15.0,
        };
        let mut waters = Vec::new();
        for index in 0..1000_u64 {
            let oxygen = Vec3 {
                x: 1.5 + 3.0 * (index % 10) as f64,
                y: 1.5 + 3.0 * (index / 10 % 10) as f64,
                z: 1.5 + 3.0 * (index / 100) as f64,
            };
            waters.push(Water {
                positions: [oxygen; 3],
                solute_distance2: oxygen.distance2(centre),
                tie: splitmix64(index),
            });
        }
        (waters, [30.0; 3])
    }

    fn image_distance(a: Vec3, b: Vec3, box_lengths: [f64; 3]) -> f64 {
        let image = |delta: f64, length: f64| delta - length * (delta / length).round();
        (image(a.x - b.x, box_lengths[0]).powi(2)
            + image(a.y - b.y, box_lengths[1]).powi(2)
            + image(a.z - b.z, box_lengths[2]).powi(2))
        .sqrt()
    }

    #[test]
    fn ions_are_spread_through_the_solvent() {
        let (waters, box_lengths) = lattice();
        let schedule = ion_schedule(14, 10, -4, 0, 0);
        let placed = place_ions(&waters, box_lengths, &schedule);
        assert_eq!(placed.len(), 24);
        assert_eq!(
            placed.iter().filter(|(_, ion)| *ion == Ion::Sodium).count(),
            14
        );
        // the same waters for the same seed
        assert_eq!(placed, place_ions(&waters, box_lengths, &schedule));
        let position = |index: usize| waters[placed[index].0].positions[0];
        let mut octants = BTreeSet::new();
        for i in 0..placed.len() {
            // away from the solute, and from every other ion across the faces of the box too
            assert!(waters[placed[i].0].solute_distance2 >= ION_SEPARATION_ANGSTROM.powi(2));
            for j in 0..i {
                let distance = image_distance(position(i), position(j), box_lengths);
                assert!(distance >= ION_SEPARATION_ANGSTROM, "{i} {j}: {distance}");
            }
            let at = position(i);
            octants.insert((at.x > 15.0, at.y > 15.0, at.z > 15.0));
        }
        // not one corner of the box for the chloride and the solute's surface for the sodium
        assert!(octants.len() >= 6, "ions in {} octants", octants.len());
        for sodium in [Ion::Sodium, Ion::Chloride] {
            let nearest_solute = (0..placed.len())
                .filter(|&i| placed[i].1 == sodium)
                .map(|i| waters[placed[i].0].solute_distance2.sqrt())
                .fold(f64::INFINITY, f64::min);
            let farthest_solute = (0..placed.len())
                .filter(|&i| placed[i].1 == sodium)
                .map(|i| waters[placed[i].0].solute_distance2.sqrt())
                .fold(0.0, f64::max);
            assert!(farthest_solute - nearest_solute > 5.0, "{sodium:?}");
        }
    }

    #[test]
    fn a_crowded_box_still_gets_its_ions() {
        let (mut waters, box_lengths) = lattice();
        // eight waters next to each other: no two are 5 Å apart
        waters.retain(|water| {
            let oxygen = water.positions[0];
            oxygen.x < 6.0 && oxygen.y < 6.0 && oxygen.z < 6.0
        });
        assert_eq!(waters.len(), 8);
        let placed = place_ions(&waters, box_lengths, &ion_schedule(3, 3, 0, 0, 0));
        let distinct = placed
            .iter()
            .map(|(water, _)| *water)
            .collect::<BTreeSet<_>>();
        assert_eq!((placed.len(), distinct.len()), (6, 6));
    }

    #[test]
    fn neutral_solute_gets_the_salt_of_its_water() {
        // 0.15 M in 5,534 waters: 15 pairs
        assert_eq!(ion_counts(5_534.0, 0, 0.15), (15, 15));
        assert_eq!(ion_counts(5_534.0, 0, 0.0), (0, 0));
    }

    #[test]
    fn charged_solute_trades_co_ions_for_counter_ions() {
        // N0 = 0.2 * 5291 / 55.34 = 19.12; sqrt(N0^2 + 4) = 19.23: 21.23 and 17.23
        assert_eq!(ion_counts(5_291.0, -4, 0.2), (21, 17));
        assert_eq!(ion_counts(5_291.0, 4, 0.2), (17, 21));
        // the product stays at N0^2 as the charge grows
        let (sodium, chloride) = ion_counts(5_291.0, -12, 0.2);
        assert_eq!((sodium, chloride), (26, 14));
    }

    #[test]
    fn ion_counts_are_always_neutral() {
        for charge in [-9_i64, -3, -1, 0, 1, 2, 7] {
            for salt in [0.0, 0.05, 0.15, 0.5] {
                let (sodium, chloride) = ion_counts(3_000.0, charge, salt);
                assert_eq!(sodium as i64 - chloride as i64, -charge, "{charge} {salt}");
            }
        }
        // without salt only the neutralizing ions are left
        assert_eq!(ion_counts(3_000.0, -8, 0.0), (8, 0));
        assert_eq!(ion_counts(3_000.0, 3, 0.0), (0, 3));
    }

    #[test]
    fn counts_come_from_the_water_left_after_the_ions() {
        // 5,720 waters before the ions: N0 = 0.15 × 5720 / 55.34 = 15.50 would
        // round to 16 pairs, but 16 pairs leave 5,688 waters (N0 = 15.42) and
        // 15 pairs 5,690 (15.42): the box holds 15.
        assert_eq!(ion_counts(5_720.0, 0, 0.15), (16, 16));
        assert_eq!(bath_ions(5_720, 0, 0, 0.15, 0.0, 0.0), (15, 15, 0, 0));
        // a charged solute and the divalent salts are counted the same way
        let (sodium, chloride, calcium, magnesium) = bath_ions(4_000, 2, -3, 0.1, 0.02, 0.01);
        let left = (4_000 - 2 - sodium - chloride - 3 * (calcium + magnesium)) as f64;
        assert_eq!((sodium, chloride), ion_counts(left, -3, 0.1));
        assert_eq!(
            (calcium, magnesium),
            (divalent_count(left, 0.02), divalent_count(left, 0.01))
        );
        assert_eq!(bath_ions(10, 0, 0, 0.0, 0.0, 0.0), (0, 0, 0, 0));
    }

    #[test]
    fn grid_sees_across_the_faces_of_the_box() {
        for box_lengths in [[30.0, 27.0, 25.0], [5.0, 9.0, 30.0]] {
            let mut grid = PeriodicGrid::new(box_lengths, 2.6);
            let points = (0..400)
                .map(|index| {
                    let u = splitmix64(index) as f64 / u64::MAX as f64;
                    let v = splitmix64(index + 1000) as f64 / u64::MAX as f64;
                    let w = splitmix64(index + 2000) as f64 / u64::MAX as f64;
                    Vec3 {
                        x: u * box_lengths[0],
                        y: v * box_lengths[1] - 0.5 * box_lengths[1],
                        z: w * box_lengths[2] + box_lengths[2],
                    }
                })
                .collect::<Vec<_>>();
            for (index, point) in points.iter().enumerate() {
                grid.insert(*point, index);
            }
            for (index, point) in points.iter().enumerate() {
                let mut found = Vec::new();
                grid.visit(*point, |other, distance2| {
                    if distance2 < 2.6 * 2.6 {
                        found.push(other);
                    }
                });
                let mut expected = (0..points.len())
                    .filter(|&other| {
                        image_distance2(*point, points[other], box_lengths) < 2.6 * 2.6
                    })
                    .collect::<Vec<_>>();
                found.sort_unstable();
                expected.sort_unstable();
                assert_eq!(found, expected, "point {index} in {box_lengths:?}");
            }
        }
    }

    #[test]
    fn a_water_sees_the_solute_across_a_face() {
        let box_lengths = [30.0, 30.0, 30.0];
        let mut solute = PeriodicGrid::new(box_lengths, ION_SEPARATION_ANGSTROM);
        solute.insert(
            Vec3 {
                x: 0.5,
                y: 15.0,
                z: 15.0,
            },
            0,
        );
        let water = |x: f64| {
            [
                Vec3 {
                    x,
                    y: 15.0,
                    z: 15.0,
                },
                Vec3 {
                    x,
                    y: 15.9572,
                    z: 15.0,
                },
                Vec3 {
                    x,
                    y: 14.0428,
                    z: 15.0,
                },
            ]
        };
        // 28.0 Å away in the box, 2.5 Å by the image
        assert!(matches!(
            solute_contact(&solute, &water(28.0)),
            SoluteContact::Clear(distance2) if (distance2 - 6.25).abs() < 1e-9
        ));
        assert!(matches!(
            solute_contact(&solute, &water(28.6)),
            SoluteContact::Oxygen
        ));
    }

    const TIP3P_CELL_ANGSTROM: f64 = 18.774_349;

    fn template() -> Vec<[Vec3; 3]> {
        model_template(WaterModel::Tip3p).0
    }

    fn model_template(model: WaterModel) -> (Vec<[Vec3; 3]>, [f64; 3]) {
        let templates = TemplateSet::load_for(crate::ProteinForceField::Ff14sb, model).unwrap();
        let (water_box, cell) = templates.water_box();
        let sites = if model.has_extra_point() { 4 } else { 3 };
        (
            periodic_template(
                water_box
                    .atoms
                    .chunks(sites)
                    .map(|water| [water[0].position, water[1].position, water[2].position]),
                cell,
            ),
            cell,
        )
    }

    /// Pairs of waters closer than the clash limits, by the minimum image.
    fn water_clashes_by_brute_force(
        waters: &[Water],
        box_lengths: [f64; 3],
    ) -> Vec<(usize, usize, f64)> {
        water_clashes_within(waters, box_lengths, ClashLimits::of(WaterModel::Tip3p))
    }

    fn water_clashes_within(
        waters: &[Water],
        box_lengths: [f64; 3],
        limits: ClashLimits,
    ) -> Vec<(usize, usize, f64)> {
        let mut clashes = Vec::new();
        for (i, first) in waters.iter().enumerate() {
            for (j, second) in waters.iter().enumerate().skip(i + 1) {
                for (a, p) in first.positions.iter().enumerate() {
                    for (b, q) in second.positions.iter().enumerate() {
                        let limit = if a == 0 && b == 0 {
                            limits.oxygen
                        } else {
                            limits.hydrogen
                        };
                        let distance = image_distance2(*p, *q, box_lengths).sqrt();
                        if distance < limit {
                            clashes.push((i, j, distance));
                        }
                    }
                }
            }
        }
        clashes
    }

    #[test]
    fn the_template_tiles_a_matching_box_without_a_clash() {
        // two template lengths: the tiling is periodic in the box
        let length = 2.0 * TIP3P_CELL_ANGSTROM;
        let box_lengths = [length; 3];
        let solute = PeriodicGrid::new(box_lengths, ION_SEPARATION_ANGSTROM);
        let waters = fill_box(
            &template(),
            &solute,
            box_lengths,
            0,
            [TIP3P_CELL_ANGSTROM; 3],
            ClashLimits::of(WaterModel::Tip3p),
        );
        assert_eq!(waters.len(), 8 * 216);
        assert!(water_clashes_by_brute_force(&waters, box_lengths).is_empty());
    }

    #[test]
    fn seams_are_cleared_and_refilled_to_the_template_density() {
        let template = template();
        for box_lengths in [[30.0, 27.0, 25.0], [24.9, 23.4, 21.0], [41.5, 33.3, 28.8]] {
            let solute = PeriodicGrid::new(box_lengths, ION_SEPARATION_ANGSTROM);
            let waters = fill_box(
                &template,
                &solute,
                box_lengths,
                0,
                [TIP3P_CELL_ANGSTROM; 3],
                ClashLimits::of(WaterModel::Tip3p),
            );
            let clashes = water_clashes_by_brute_force(&waters, box_lengths);
            assert!(clashes.is_empty(), "{box_lengths:?}: {clashes:?}");
            // as many waters as the template holds in that volume, give or take the cut
            let volume = box_lengths.iter().product::<f64>();
            let expected = 216.0 * volume / TIP3P_CELL_ANGSTROM.powi(3);
            let ratio = waters.len() as f64 / expected;
            assert!(
                (0.97..1.03).contains(&ratio),
                "{box_lengths:?}: {} waters, {ratio:.4}",
                waters.len()
            );
            // every water once, and the same box for the same seed
            let ties = waters
                .iter()
                .map(|water| water.tie)
                .collect::<BTreeSet<_>>();
            assert_eq!(ties.len(), waters.len());
            let again = fill_box(
                &template,
                &solute,
                box_lengths,
                0,
                [TIP3P_CELL_ANGSTROM; 3],
                ClashLimits::of(WaterModel::Tip3p),
            );
            assert!(
                waters
                    .iter()
                    .zip(&again)
                    .all(|(a, b)| a.positions == b.positions)
            );
        }
    }

    /// Every model's box tiles a box of two of its own cells, and a box of
    /// another size, clear of clashes at the model's density.
    #[test]
    fn every_water_model_fills_its_box() {
        for model in [
            WaterModel::Tip3p,
            WaterModel::Opc,
            WaterModel::Opc3,
            WaterModel::Spce,
            WaterModel::Tip4pew,
        ] {
            let (template, cell) = model_template(model);
            let limits = ClashLimits::of(model);
            let box_lengths = cell.map(|length| 2.0 * length);
            let solute = PeriodicGrid::new(box_lengths, ION_SEPARATION_ANGSTROM);
            let waters = fill_box(&template, &solute, box_lengths, 0, cell, limits);
            // TIP4P-Ew: the pair that overlaps its image is cleared and the
            // seam refilled
            assert_eq!(waters.len(), 8 * 216, "{model:?}");
            assert!(water_clashes_within(&waters, box_lengths, limits).is_empty());
            let box_lengths = [33.3, 29.0, 27.1];
            let solute = PeriodicGrid::new(box_lengths, ION_SEPARATION_ANGSTROM);
            let waters = fill_box(&template, &solute, box_lengths, 0, cell, limits);
            let clashes = water_clashes_within(&waters, box_lengths, limits);
            assert!(clashes.is_empty(), "{model:?}: {clashes:?}");
            let ratio = waters.len() as f64
                / (216.0 * box_lengths.iter().product::<f64>() / cell.iter().product::<f64>());
            assert!((0.97..1.03).contains(&ratio), "{model:?}: {ratio:.4}");
        }
    }
}
