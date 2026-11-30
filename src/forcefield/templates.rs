use std::collections::HashMap;

use crate::amber_data;
use crate::model::Vec3;
use crate::{BuildError, ProteinForceField, Result, WaterModel};

#[derive(Debug, Clone)]
pub(crate) struct TemplateAtom {
    pub name: String,
    pub atom_type: String,
    pub element: u8,
    pub charge: f64,
    pub position: Vec3,
}

#[derive(Debug, Clone)]
pub(crate) struct Template {
    pub name: String,
    pub atoms: Vec<TemplateAtom>,
    pub bonds: Vec<[usize; 2]>,
    /// Atom bonded to the previous residue of a polymer (OFF `connect` head).
    pub head: Option<usize>,
    /// Atom bonded to the next residue of a polymer (OFF `connect` tail).
    pub tail: Option<usize>,
}

impl Template {
    pub(crate) fn atom(&self, name: &str) -> Option<(usize, &TemplateAtom)> {
        self.atoms
            .iter()
            .enumerate()
            .find(|(_, atom)| atom.name == name)
    }
}

/// The tryptophan of the C-mannosyl library (`data/amber/lib/cman_trp.lib`):
/// no HD1, its CD1 (type CW) bonded to the anomeric carbon of [`C_MANNOSYL`].
pub(crate) const C_MANNOSYL_TRP: &str = "TRC";
/// Its alpha-D-mannopyranosyl residue: GLYCAM's `0MA` with the charge of C1
/// changed (0.4452 for 0.4330), whose C1 bonds to a carbon, not an oxygen.
pub(crate) const C_MANNOSYL: &str = "ChA";

#[derive(Debug)]
pub(crate) struct TemplateSet {
    central: HashMap<String, Template>,
    n_terminal: HashMap<String, Template>,
    c_terminal: HashMap<String, Template>,
    glycans: HashMap<String, Template>,
    /// Carbohydrate templates taken from GLYCAM-Web's library.
    glycam_web: std::collections::HashSet<String>,
    ions: HashMap<String, Template>,
    nucleic: HashMap<String, Template>,
    /// The protein libraries alone (central, N- and C-terminal), without
    /// GLYCAM's amino-acid libraries, for a system that loads no GLYCAM
    /// residue: GLYCAM's HYP, NHYP and CHYP differ from the protein ones.
    protein_only: [HashMap<String, Template>; 3],
    /// The equilibrated box of the water model and its edge lengths in Å.
    water_box: Template,
    water_cell: [f64; 3],
}

impl TemplateSet {
    /// ff14SB residues and the TIP3P box.
    pub(crate) fn load() -> Result<Self> {
        Self::load_for(ProteinForceField::Ff14sb, WaterModel::Tip3p)
    }

    pub(crate) fn load_for(protein: ProteinForceField, water: WaterModel) -> Result<Self> {
        let mut central = parse_off(match protein {
            ProteinForceField::Ff14sb => amber_data::AMINO,
            ProteinForceField::Ff19sb => amber_data::AMINO19,
        })?;
        // leaprc.GLYCAM_06j-1 is sourced after the protein leaprc, so its
        // amino-acid libraries replace the protein libraries' HYP and CHYP.
        let mut n_terminal = parse_off(amber_data::AMINO_N)?;
        let mut c_terminal = parse_off(amber_data::AMINO_C)?;
        let protein_only = [central.clone(), n_terminal.clone(), c_terminal.clone()];
        central.extend(parse_off(amber_data::GLYCAM_AMINO)?);
        // The C-mannosylated tryptophan (TRC, no terminal forms) and
        // its mannosyl residue (ChA); the parameters of the link they make
        // are loaded with GLYCAM's (`ParameterSet`).
        let mut cman = parse_off(amber_data::CMAN_TRP_LIB)?;
        if let Some(template) = cman.remove(C_MANNOSYL_TRP) {
            central.insert(C_MANNOSYL_TRP.into(), template);
        }
        n_terminal.extend(parse_off(amber_data::GLYCAM_AMINO_N)?);
        c_terminal.extend(parse_off(amber_data::GLYCAM_AMINO_C)?);
        let mut glycans = parse_prep(amber_data::GLYCAM_PREP)?;
        let gag_names = parse_prep(amber_data::GLYCAM_GAG_PREP)?;
        let gag_templates = parse_off(amber_data::GLYCAM_GAG_LIB)?;
        // The GAG PREP extension uses an unusual internal-coordinate order
        // for several sulfate forms. The matching Amber OFF library is the
        // authoritative atom graph and Cartesian reference frame. Only add
        // residue types that are not in the regular GLYCAM set so the GAG
        // extension cannot replace an established non-GAG template.
        for name in gag_names.into_keys() {
            if glycans.contains_key(&name) {
                continue;
            }
            if let Some(template) = gag_templates.get(&name) {
                glycans.insert(name, template.clone());
            }
        }
        // GLYCAM-Web's current library: add what 06j-1 lacks and take its
        // corrections (the extraction script lists them).
        glycans.extend(cman);
        let web = parse_off(amber_data::GLYCAM_GMML2_LIB)?;
        let glycam_web = web.keys().cloned().collect();
        glycans.extend(web);
        // GLYCAM-Web builds galactofuranose with C5 inverted (L-altro): put
        // the centres the library gets wrong right (carbohydrate.rs).
        crate::carbohydrate::correct_library_stereochemistry(&mut glycans);
        let ions = parse_off(amber_data::ATOMIC_IONS)?;
        let mut nucleic = parse_off(amber_data::DNA_OL15)?;
        nucleic.extend(parse_off(amber_data::RNA_OL3)?);
        let (box_file, box_name) = match water {
            WaterModel::Tip3p => (amber_data::TIP3P_BOX, "TIP3PBOX"),
            WaterModel::Opc => (amber_data::OPC_BOX, "OPCBOX"),
            WaterModel::Opc3 => (amber_data::OPC3_BOX, "OPC3BOX"),
            WaterModel::Spce => (amber_data::SPCE_BOX, "SPCBOX"),
            WaterModel::Tip4pew => (amber_data::TIP4PEW_BOX, "TIP4PEWBOX"),
        };
        let box_templates = parse_off(box_file)?;
        let water_box = box_templates
            .get(box_name)
            .or_else(|| box_templates.values().next())
            .cloned()
            .ok_or_else(|| {
                BuildError::ForceField(format!("{} box template is empty", water.label()))
            })?;
        let water_cell = parse_off_bound_box(box_file, box_name)?;
        Ok(Self {
            central,
            n_terminal,
            c_terminal,
            glycans,
            glycam_web,
            ions,
            nucleic,
            protein_only,
            water_box,
            water_cell,
        })
    }

    /// The residue for a system that loads GLYCAM's residue libraries
    /// (`glycam`, as `protein` gives it) or only the protein libraries.
    pub(crate) fn protein_in_stack(
        &self,
        name: &str,
        n_terminal: bool,
        c_terminal: bool,
        glycam: bool,
    ) -> Option<&Template> {
        if glycam {
            return self.protein(name, n_terminal, c_terminal);
        }
        let [central, n, c] = &self.protein_only;
        lookup_protein([central, n, c], name, n_terminal, c_terminal)
    }

    /// Whether only GLYCAM's amino-acid libraries have this residue (an
    /// N-terminal HYP: tleap maps it to NHYP, which only GLYCAM defines).
    pub(crate) fn needs_glycam(&self, name: &str, n_terminal: bool, c_terminal: bool) -> bool {
        self.protein_in_stack(name, n_terminal, c_terminal, false)
            .is_none()
            && self.protein(name, n_terminal, c_terminal).is_some()
    }

    pub(crate) fn protein(
        &self,
        name: &str,
        n_terminal: bool,
        c_terminal: bool,
    ) -> Option<&Template> {
        lookup_protein(
            [&self.central, &self.n_terminal, &self.c_terminal],
            name,
            n_terminal,
            c_terminal,
        )
    }

    pub(crate) fn glycan(&self, name: &str) -> Option<&Template> {
        self.glycans.get(name)
    }

    pub(crate) fn is_glycam_web(&self, name: &str) -> bool {
        self.glycam_web.contains(name)
    }

    pub(crate) fn glycans(&self) -> impl Iterator<Item = &Template> {
        self.glycans.values()
    }

    /// Drop carbohydrate templates the parameter set cannot cover, so they
    /// are never chosen; returns the dropped names.
    pub(crate) fn retain_parameterized_glycans(
        &mut self,
        covered: impl Fn(&Template) -> bool,
    ) -> Vec<String> {
        let mut dropped = self
            .glycans
            .iter()
            .filter(|(_, template)| !covered(template))
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        dropped.sort();
        for name in &dropped {
            self.glycans.remove(name);
        }
        dropped
    }

    /// Amber OL15 DNA / OL3 RNA residue, e.g. `DA` with 5'/3' terminal forms.
    pub(crate) fn nucleic(
        &self,
        name: &str,
        five_prime: bool,
        three_prime: bool,
    ) -> Option<&Template> {
        let suffix = match (five_prime, three_prime) {
            (true, true) => "N",
            (true, false) => "5",
            (false, true) => "3",
            (false, false) => "",
        };
        self.nucleic.get(&format!("{name}{suffix}"))
    }

    pub(crate) fn ion(&self, name: &str) -> Option<&Template> {
        self.ions.get(name)
    }

    /// The water model's equilibrated box (Amber's TIP3PBOX, OPCBOX, ...)
    /// and its edge lengths in Å.
    pub(crate) fn water_box(&self) -> (&Template, [f64; 3]) {
        (&self.water_box, self.water_cell)
    }
}

fn lookup_protein<'a>(
    [central, n_terminal_set, c_terminal_set]: [&'a HashMap<String, Template>; 3],
    name: &str,
    n_terminal: bool,
    c_terminal: bool,
) -> Option<&'a Template> {
    let mapped = match name {
        "HIS" => "HIE",
        other => other,
    };
    if n_terminal {
        n_terminal_set
            .get(mapped)
            .or_else(|| n_terminal_set.get(&format!("N{mapped}")))
    } else if c_terminal {
        c_terminal_set
            .get(mapped)
            .or_else(|| c_terminal_set.get(&format!("C{mapped}")))
    } else {
        central.get(mapped)
    }
}

/// Edge lengths of an OFF unit's periodic box (`boundbox`: a flag, the box
/// angle, then the three lengths).
fn parse_off_bound_box(contents: &str, name: &str) -> Result<[f64; 3]> {
    let header = format!("!entry.{name}.unit.boundbox ");
    let values = contents
        .lines()
        .skip_while(|line| !line.starts_with(&header))
        .skip(1)
        .take_while(|line| !line.starts_with('!'))
        .filter_map(|line| line.trim().parse::<f64>().ok())
        .collect::<Vec<_>>();
    match values.as_slice() {
        [flag, _, x, y, z] if *flag > 0.0 && [x, y, z].iter().all(|v| **v > 0.0) => {
            Ok([*x, *y, *z])
        }
        _ => Err(BuildError::ForceField(format!(
            "{name} has no periodic box"
        ))),
    }
}

fn parse_off(contents: &str) -> Result<HashMap<String, Template>> {
    #[derive(Default)]
    struct Partial {
        atoms: Vec<TemplateAtom>,
        positions: Vec<Vec3>,
        bonds: Vec<[usize; 2]>,
        connect: Vec<usize>,
    }
    #[derive(Clone, Copy)]
    enum Section {
        None,
        Atoms,
        Positions,
        Connectivity,
        Connect,
    }
    let mut partials: HashMap<String, Partial> = HashMap::new();
    let mut current_name = String::new();
    let mut section = Section::None;
    for line in contents.lines() {
        if let Some(header) = line.strip_prefix("!entry.") {
            let Some((name, tail)) = header.split_once(".unit.") else {
                section = Section::None;
                continue;
            };
            current_name = name.to_string();
            partials.entry(current_name.clone()).or_default();
            section = if tail.starts_with("atoms ") {
                Section::Atoms
            } else if tail.starts_with("positions ") {
                Section::Positions
            } else if tail.starts_with("connectivity ") {
                Section::Connectivity
            } else if tail.starts_with("connect ") {
                Section::Connect
            } else {
                Section::None
            };
            continue;
        }
        if line.starts_with('!') || line.trim().is_empty() {
            continue;
        }
        let Some(partial) = partials.get_mut(&current_name) else {
            continue;
        };
        match section {
            Section::Atoms => {
                let fields = split_amber_fields(line);
                if fields.len() >= 8 {
                    partial.atoms.push(TemplateAtom {
                        name: fields[0].clone(),
                        atom_type: fields[1].clone(),
                        element: fields[6].parse().unwrap_or(0),
                        charge: fields[7].parse().map_err(|_| {
                            BuildError::ForceField(format!(
                                "invalid charge in OFF entry {current_name}"
                            ))
                        })?,
                        position: Vec3 {
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                        },
                    });
                }
            }
            Section::Positions => {
                let values = line
                    .split_whitespace()
                    .filter_map(|value| value.parse::<f64>().ok())
                    .collect::<Vec<_>>();
                if values.len() == 3 {
                    partial.positions.push(Vec3 {
                        x: values[0],
                        y: values[1],
                        z: values[2],
                    });
                }
            }
            Section::Connectivity => {
                let values = line
                    .split_whitespace()
                    .filter_map(|value| value.parse::<usize>().ok())
                    .collect::<Vec<_>>();
                if values.len() >= 2 && values[0] != 0 && values[1] != 0 {
                    partial.bonds.push([values[0] - 1, values[1] - 1]);
                }
            }
            Section::Connect => {
                if let Ok(value) = line.trim().parse::<usize>() {
                    partial.connect.push(value);
                }
            }
            Section::None => {}
        }
    }
    partials
        .into_iter()
        .filter(|(_, partial)| !partial.atoms.is_empty())
        .map(|(name, mut partial)| {
            if partial.positions.len() == partial.atoms.len() {
                for (atom, position) in partial.atoms.iter_mut().zip(partial.positions) {
                    atom.position = position;
                }
            }
            let connect = |index: usize| {
                partial
                    .connect
                    .get(index)
                    .copied()
                    .filter(|value| *value != 0 && *value <= partial.atoms.len())
                    .map(|value| value - 1)
            };
            let (head, tail) = (connect(0), connect(1));
            Ok((
                name.clone(),
                Template {
                    name,
                    atoms: partial.atoms,
                    bonds: partial.bonds,
                    head,
                    tail,
                },
            ))
        })
        .collect()
}

fn parse_prep(contents: &str) -> Result<HashMap<String, Template>> {
    #[derive(Debug)]
    struct InternalAtom {
        atom: TemplateAtom,
        bond_to: isize,
        angle_to: isize,
        dihedral_to: isize,
        distance: f64,
        angle: f64,
        dihedral: f64,
    }
    let lines = contents.lines().collect::<Vec<_>>();
    let mut templates = HashMap::new();
    let mut index = 0usize;
    while index < lines.len() {
        let header = lines[index].split_whitespace().collect::<Vec<_>>();
        if header.len() < 2 || header[0].len() != 3 || header[1] != "INT" {
            index += 1;
            continue;
        }
        let name = header[0];
        index += 3;
        let mut internal = Vec::new();
        while index < lines.len() {
            let line = lines[index].trim();
            if line == "LOOP" || line == "DONE" || line.is_empty() {
                break;
            }
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() >= 11 && fields[0].parse::<usize>().is_ok() {
                internal.push(InternalAtom {
                    atom: TemplateAtom {
                        name: fields[1].to_string(),
                        atom_type: fields[2].to_string(),
                        element: element_from_type(fields[2]),
                        charge: fields[10].parse().unwrap_or(0.0),
                        position: Vec3 {
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                        },
                    },
                    bond_to: fields[4].parse().unwrap_or(0),
                    angle_to: fields[5].parse().unwrap_or(0),
                    dihedral_to: fields[6].parse().unwrap_or(0),
                    distance: fields[7].parse().unwrap_or(0.0),
                    angle: fields[8].parse().unwrap_or(0.0),
                    dihedral: fields[9].parse().unwrap_or(0.0),
                });
            }
            index += 1;
        }
        // Amber PREP files conventionally separate the atom table from the
        // LOOP section with a blank line.  Do not mistake that separator for
        // the end of the residue, or ring-closing bonds will be lost.
        while index < lines.len() && lines[index].trim().is_empty() {
            index += 1;
        }
        let mut loop_pairs = Vec::new();
        if index < lines.len() && lines[index].trim() == "LOOP" {
            index += 1;
            while index < lines.len() {
                let line = lines[index].trim();
                if line == "DONE" || line.is_empty() {
                    break;
                }
                let fields = line.split_whitespace().collect::<Vec<_>>();
                if fields.len() == 2 {
                    loop_pairs.push((fields[0].to_string(), fields[1].to_string()));
                }
                index += 1;
            }
        }
        let mut all_positions = vec![
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 1.0,
                z: 0.0,
            },
        ];
        for item in internal.iter().skip(3) {
            let a = reference_position(&all_positions, item.bond_to);
            let b = reference_position(&all_positions, item.angle_to);
            let c = reference_position(&all_positions, item.dihedral_to);
            all_positions.push(place_internal(
                a,
                b,
                c,
                item.distance,
                item.angle,
                item.dihedral,
            ));
        }
        let real_start = internal
            .iter()
            .position(|atom| atom.atom.atom_type != "DU")
            .unwrap_or(3);
        let mut atoms = internal
            .into_iter()
            .enumerate()
            .skip(real_start)
            .map(|(atom_index, mut item)| {
                item.atom.position = all_positions.get(atom_index).copied().unwrap_or(Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                });
                (item, atom_index)
            })
            .collect::<Vec<_>>();
        let original_to_real = atoms
            .iter()
            .enumerate()
            // PREP references are one-based, while `original` is a
            // zero-based index into the complete table including DUMM atoms.
            .map(|(real, (_, original))| (*original + 1, real))
            .collect::<HashMap<_, _>>();
        let mut bonds = Vec::new();
        for (real, (item, _)) in atoms.iter().enumerate() {
            if let Some(&parent) = original_to_real.get(&(item.bond_to as usize)) {
                bonds.push([real, parent]);
            }
        }
        let name_to_index = atoms
            .iter()
            .enumerate()
            .map(|(atom_index, (item, _))| (item.atom.name.clone(), atom_index))
            .collect::<HashMap<_, _>>();
        for (first, second) in loop_pairs {
            if let (Some(&first), Some(&second)) =
                (name_to_index.get(&first), name_to_index.get(&second))
            {
                bonds.push([first, second]);
            }
        }
        let atoms = atoms.drain(..).map(|(item, _)| item.atom).collect();
        templates.insert(
            name.to_string(),
            Template {
                name: name.to_string(),
                atoms,
                bonds,
                head: None,
                tail: None,
            },
        );
        index += 1;
    }
    Ok(templates)
}

fn reference_position(positions: &[Vec3], one_based: isize) -> Vec3 {
    if one_based <= 0 {
        Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    } else {
        positions
            .get(one_based as usize - 1)
            .copied()
            .unwrap_or(Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            })
    }
}

fn place_internal(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    distance: f64,
    angle_deg: f64,
    torsion_deg: f64,
) -> Vec3 {
    let unit = |v: [f64; 3]| {
        let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        [v[0] / length, v[1] / length, v[2] / length]
    };
    let cross = |u: [f64; 3], v: [f64; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    // Frame: `ba` along b->a, `normal` to the plane c-b-a, `binormal` in that
    // plane on c's side, so a torsion of 0 puts the new atom cis to c.
    let ba = unit([a.x - b.x, a.y - b.y, a.z - b.z]);
    let cb = unit([b.x - c.x, b.y - c.y, b.z - c.z]);
    let normal = unit(cross(cb, ba));
    let binormal = cross(normal, ba);
    let theta = angle_deg.to_radians();
    let phi = torsion_deg.to_radians();
    let direction = [
        -theta.cos() * ba[0] + theta.sin() * (phi.cos() * binormal[0] + phi.sin() * normal[0]),
        -theta.cos() * ba[1] + theta.sin() * (phi.cos() * binormal[1] + phi.sin() * normal[1]),
        -theta.cos() * ba[2] + theta.sin() * (phi.cos() * binormal[2] + phi.sin() * normal[2]),
    ];
    Vec3 {
        x: a.x + distance * direction[0],
        y: a.y + distance * direction[1],
        z: a.z + distance * direction[2],
    }
}

fn split_amber_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    for character in line.chars() {
        match character {
            '"' => quoted = !quoted,
            character if character.is_ascii_whitespace() && !quoted => {
                if !current.is_empty() {
                    fields.push(std::mem::take(&mut current));
                }
            }
            other => current.push(other),
        }
    }
    if !current.is_empty() {
        fields.push(current);
    }
    fields
}

fn element_from_type(atom_type: &str) -> u8 {
    // C0 is Amber's calcium (GLYCAM's CA2 residue), not a carbon.
    if atom_type == "C0" {
        return 20;
    }
    match atom_type.chars().next().unwrap_or('X').to_ascii_uppercase() {
        'H' => 1,
        'C' => 6,
        'N' => 7,
        'O' => 8,
        'P' => 15,
        'S' => 16,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_amber_residue_libraries() {
        let templates = TemplateSet::load().unwrap();
        let ala = templates.protein("ALA", false, false).unwrap();
        assert_eq!(ala.atoms.len(), 10);
        assert!(ala.atom("CA").is_some());
        let glycan = templates.glycan("0YB").unwrap();
        let c1 = glycan.atom("C1").unwrap().0;
        let c2 = glycan.atom("C2").unwrap().0;
        assert!(
            glycan
                .bonds
                .iter()
                .any(|bond| bond.contains(&c1) && bond.contains(&c2)),
            "GLYCAM PREP LOOP bond C1-C2 was not parsed"
        );
        assert!(templates.glycan("QYS").is_some());
        assert!(templates.glycan("VYS").is_some());
        assert!(templates.ion("Na+").is_some());
        assert_eq!(templates.water_box().0.atoms.len(), 3 * 216);
        assert_eq!(templates.water_box().1, [18.774_349; 3]);
    }

    #[test]
    fn ff19sb_and_water_model_libraries() {
        let templates = TemplateSet::load_for(ProteinForceField::Ff19sb, WaterModel::Opc).unwrap();
        let ala = templates.protein("ALA", false, false).unwrap();
        assert_eq!(ala.atom("CA").unwrap().1.atom_type, "XC");
        // termini come from the ff14SB libraries in ff19SB as well
        let nala = templates.protein("ALA", true, false).unwrap();
        assert_eq!(nala.atom("CA").unwrap().1.atom_type, "CX");
        // GLYCAM's HYP replaces amino19's only where GLYCAM is loaded
        let hyp = |glycam| {
            templates
                .protein_in_stack("HYP", false, false, glycam)
                .unwrap()
                .atom("CA")
                .unwrap()
                .1
                .atom_type
                .clone()
        };
        assert_eq!((hyp(false).as_str(), hyp(true).as_str()), ("XC", "CX"));
        // C-terminal HYP: aminoct12's without GLYCAM, GLYCAM's with it;
        // N-terminal HYP only GLYCAM has
        let chyp = |glycam| {
            templates
                .protein_in_stack("HYP", false, true, glycam)
                .unwrap()
                .atom("CD")
                .unwrap()
                .1
                .charge
        };
        assert_ne!(chyp(false), chyp(true));
        assert!(templates.needs_glycam("HYP", true, false));
        assert!(!templates.needs_glycam("HYP", false, true));
        assert!(!templates.needs_glycam("ALA", true, false));
        let (water, cell) = templates.water_box();
        assert_eq!(water.atoms.len(), 4 * 216);
        assert_eq!(cell, [18.864844, 18.478108, 19.006241]);
        assert_eq!(water.atoms[3].atom_type, "EP");
    }

    /// PREP internal coordinates must rebuild real molecules: every bond,
    /// ring closures included, at a covalent length.
    #[test]
    fn prep_internal_coordinates_give_covalent_bond_lengths() {
        let templates = TemplateSet::load().unwrap();
        let mut bad = Vec::new();
        for template in templates.glycans() {
            for &[first, second] in &template.bonds {
                let (a, b) = (&template.atoms[first], &template.atoms[second]);
                let length = a.position.distance2(b.position).sqrt();
                let limit = if a.element == 1 || b.element == 1 {
                    1.2
                } else {
                    1.9
                };
                if !(0.9..=limit).contains(&length) {
                    bad.push(format!(
                        "{} {}-{} {length:.2}",
                        template.name, a.name, b.name
                    ));
                }
            }
        }
        assert!(
            bad.is_empty(),
            "{} bad bonds, e.g. {:?}",
            bad.len(),
            &bad[..bad.len().min(8)]
        );
    }

    /// Every mass a template atom gets (its type's mass in the parameter
    /// files, else its element's) is its element's standard atomic weight,
    /// to the rounding of the Amber files: ff14SB, GLYCAM06j-1, OL15/OL3,
    /// TIP3P and the ion sets.
    #[test]
    fn template_masses_are_standard_atomic_weights() {
        let templates = TemplateSet::load().unwrap();
        let parameters = crate::forcefield::ParameterSet::load().unwrap();
        let mut worst = (0.0f64, String::new());
        let all = templates
            .central
            .values()
            .chain(templates.n_terminal.values())
            .chain(templates.c_terminal.values())
            .chain(templates.glycans.values())
            .chain(templates.ions.values())
            .chain(templates.nucleic.values())
            .chain(std::iter::once(&templates.water_box));
        let mut checked = 0;
        for template in all {
            for atom in &template.atoms {
                let mass = parameters.mass(&atom.atom_type, atom.element);
                let standard = crate::elements::standard_atomic_weight(atom.element)
                    .unwrap_or_else(|| {
                        panic!("{} {} element {}", template.name, atom.name, atom.element)
                    });
                let deviation = (mass - standard).abs() / standard;
                if deviation > worst.0 {
                    worst = (
                        deviation,
                        format!(
                            "{} {} {} {mass} vs {standard}",
                            template.name, atom.name, atom.atom_type
                        ),
                    );
                }
                checked += 1;
            }
        }
        assert!(checked > 10_000, "{checked}");
        assert!(worst.0 < 1.0e-3, "{worst:?}");
    }
}
