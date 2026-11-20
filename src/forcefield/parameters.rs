use std::collections::HashMap;

use crate::amber_data;
use crate::{BuildError, Result};

#[derive(Debug, Clone, Copy)]
pub(crate) struct BondParameter {
    pub force: f64,
    pub length: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AngleParameter {
    pub force: f64,
    pub degrees: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TorsionParameter {
    pub force: f64,
    pub periodicity: i32,
    pub phase_degrees: f64,
    pub scee: f64,
    pub scnb: f64,
}

#[derive(Debug, Default)]
pub(crate) struct ParameterSet {
    masses: HashMap<String, f64>,
    bonds: HashMap<[String; 2], BondParameter>,
    angles: HashMap<[String; 3], AngleParameter>,
    dihedrals: Vec<([String; 4], TorsionParameter)>,
    pending_dihedral: Option<([String; 4], f64, f64)>,
    /// Improper lines in reading order, each with the number of the file it
    /// was read from (a line read again replaces the earlier copy in place).
    impropers: Vec<([String; 4], TorsionParameter, usize)>,
    /// Files read so far.
    files: usize,
    nonbonded: HashMap<String, (f64, f64)>,
    nonbonded_aliases: HashMap<String, String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    Mass,
    Bond,
    Angle,
    Dihedral,
    Improper,
    Nonbond,
}

impl ParameterSet {
    pub(crate) fn load() -> Result<Self> {
        let mut parameters = Self::default();
        parameters.parse_legacy(amber_data::PARM10)?;
        // OL15 only defines DNA-specific atom types (C1, C2, C7, CJ); RNA
        // OL3 is parm10 itself.  ff14SB is applied afterwards as in tleap.
        parameters.parse_frcmod(amber_data::DNA_OL15_FRCMOD)?;
        parameters.parse_frcmod(amber_data::FF14SB)?;
        parameters.parse_legacy(amber_data::GLYCAM)?;
        parameters.parse_frcmod(amber_data::TIP3P)?;
        parameters.parse_frcmod(amber_data::IONS_JC)?;
        // Li/Merz 12-6 compromise (CM) set for divalent ions in TIP3P.
        parameters.parse_frcmod(amber_data::IONS_LM)?;
        for _ in 0..4 {
            let aliases = parameters.nonbonded_aliases.clone();
            for (alias, source) in aliases {
                if let Some(value) = parameters.nonbonded.get(&source).copied() {
                    parameters.nonbonded.entry(alias).or_insert(value);
                }
            }
        }
        Ok(parameters)
    }

    pub(crate) fn mass(&self, atom_type: &str, element: u8) -> f64 {
        self.masses
            .get(atom_type)
            .copied()
            .unwrap_or_else(|| element_mass(element))
    }

    /// Every atom type, bond, angle and proper torsion inside `template` has
    /// parameters (terms that cross into a neighbouring residue are not checked).
    pub(crate) fn covers(&self, template: &super::Template) -> bool {
        let types = template
            .atoms
            .iter()
            .map(|atom| atom.atom_type.as_str())
            .collect::<Vec<_>>();
        if types
            .iter()
            .any(|atom_type| self.nonbonded(atom_type).is_err())
        {
            return false;
        }
        let mut neighbors = vec![Vec::new(); types.len()];
        for &[first, second] in &template.bonds {
            if self.bond(types[first], types[second]).is_err() {
                return false;
            }
            neighbors[first].push(second);
            neighbors[second].push(first);
        }
        for (centre, bonded) in neighbors.iter().enumerate() {
            for (position, &first) in bonded.iter().enumerate() {
                for &third in &bonded[position + 1..] {
                    if self
                        .angle(types[first], types[centre], types[third])
                        .is_err()
                    {
                        return false;
                    }
                }
            }
        }
        for &[second, third] in &template.bonds {
            for &first in neighbors[second].iter().filter(|&&atom| atom != third) {
                for &fourth in neighbors[third]
                    .iter()
                    .filter(|&&atom| atom != second && atom != first)
                {
                    if self
                        .dihedrals([types[first], types[second], types[third], types[fourth]])
                        .is_err()
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(crate) fn nonbonded(&self, atom_type: &str) -> Result<(f64, f64)> {
        self.nonbonded
            .get(atom_type)
            .copied()
            .ok_or_else(|| BuildError::MissingParameter {
                kind: "nonbonded",
                types: atom_type.to_string(),
            })
    }

    pub(crate) fn bond(&self, first: &str, second: &str) -> Result<BondParameter> {
        self.bonds
            .get(&canonical_pair(first, second))
            .copied()
            .ok_or_else(|| BuildError::MissingParameter {
                kind: "bond",
                types: format!("{first}-{second}"),
            })
    }

    pub(crate) fn angle(&self, first: &str, second: &str, third: &str) -> Result<AngleParameter> {
        let direct = [first.to_string(), second.to_string(), third.to_string()];
        let reverse = [third.to_string(), second.to_string(), first.to_string()];
        self.angles
            .get(&direct)
            .or_else(|| self.angles.get(&reverse))
            .copied()
            .ok_or_else(|| BuildError::MissingParameter {
                kind: "angle",
                types: format!("{first}-{second}-{third}"),
            })
    }

    pub(crate) fn dihedrals(&self, types: [&str; 4]) -> Result<Vec<TorsionParameter>> {
        best_torsions(&self.dihedrals, types, false).ok_or_else(|| BuildError::MissingParameter {
            kind: "dihedral",
            types: types.join("-"),
        })
    }

    /// The improper torsion of a centre of type `center` bonded to atoms of
    /// types `outer` (in ascending atom index), as tleap assigns it (LEaP
    /// parmSet.c `zbParmSetBuildImproperTorsion`, `zbParmSetAddToImproper`):
    /// one parameter line, the one with the fewest wildcards; among equally
    /// specific lines the first found, searching the files from the last read
    /// and each file in order.  Returns the line and which of `outer` go to
    /// its positions 1, 2 and 4; the atom order is then settled by
    /// [`amber_improper_order`].
    pub(crate) fn amber_improper(&self, center: &str, outer: [&str; 3]) -> Option<AmberImproper> {
        const PERMUTATIONS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let fits = |expected: &str, actual: &str| expected == "X" || expected == actual;
        let mut best: Option<((usize, std::cmp::Reverse<usize>, usize), AmberImproper)> = None;
        for (position, (pattern, parameter, file)) in self.impropers.iter().enumerate() {
            if !fits(&pattern[2], center) || pattern[2] == "X" {
                continue;
            }
            let Some(order) = PERMUTATIONS.iter().find(|order| {
                fits(&pattern[0], outer[order[0]])
                    && fits(&pattern[1], outer[order[1]])
                    && fits(&pattern[3], outer[order[2]])
            }) else {
                continue;
            };
            let generality = pattern.iter().filter(|value| *value == "X").count();
            let rank = (generality, std::cmp::Reverse(*file), position);
            if best.as_ref().is_none_or(|(known, _)| rank < *known) {
                best = Some((
                    rank,
                    AmberImproper {
                        parameter: *parameter,
                        order: *order,
                        line: pattern.clone(),
                    },
                ));
            }
        }
        best.map(|(_, found)| found)
    }

    /// The same improper as tleap writes it for a parameter line already
    /// used in this system: tleap keeps each line it uses in the unit's own
    /// parameter set in its sorted form (outer types in ASCII order,
    /// wildcards first) and finds later centres there, so they take that
    /// order (wildcard and same-type atoms by index).
    pub(crate) fn amber_improper_again(
        &self,
        found: &AmberImproper,
        outer: [&str; 3],
    ) -> ([usize; 3], [String; 3]) {
        let key = |value: &String| {
            if value == "X" {
                " ".to_string()
            } else {
                value.clone()
            }
        };
        let mut sorted = [&found.line[0], &found.line[1], &found.line[3]];
        sorted.sort_by_key(|value| key(value));
        let fits = |expected: &str, actual: &str| expected == "X" || expected == actual;
        const PERMUTATIONS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let order = PERMUTATIONS
            .iter()
            .find(|order| {
                fits(sorted[0], outer[order[0]])
                    && fits(sorted[1], outer[order[1]])
                    && fits(sorted[2], outer[order[2]])
            })
            .copied()
            .unwrap_or(found.order);
        (order, sorted.map(|value| value.clone()))
    }

    fn parse_legacy(&mut self, contents: &str) -> Result<()> {
        self.files += 1;
        let blocks = split_blocks(contents);
        if blocks.len() < 5 {
            return Err(BuildError::ForceField(
                "legacy Amber parameter file has too few sections".into(),
            ));
        }
        self.parse_lines(Section::Mass, blocks[0].iter().skip(1).copied())?;
        self.parse_lines(Section::Bond, blocks[1].iter().copied())?;
        self.parse_lines(Section::Angle, blocks[2].iter().copied())?;
        self.parse_lines(Section::Dihedral, blocks[3].iter().copied())?;
        self.parse_lines(Section::Improper, blocks[4].iter().copied())?;
        if let Some(equivalences) = blocks.get(5) {
            for line in equivalences {
                let fields = line.split_whitespace().collect::<Vec<_>>();
                if let Some(source) = fields.first() {
                    for alias in &fields[1..] {
                        self.nonbonded_aliases
                            .insert((*alias).to_string(), (*source).to_string());
                    }
                }
            }
        }
        for block in blocks.iter().skip(5) {
            if block
                .iter()
                .any(|line| line.trim_start().starts_with("MOD4"))
                || block.iter().any(|line| parse_nonbond_line(line).is_some())
            {
                self.parse_lines(Section::Nonbond, block.iter().copied())?;
            }
        }
        Ok(())
    }

    fn parse_frcmod(&mut self, contents: &str) -> Result<()> {
        self.files += 1;
        let mut section = Section::None;
        for line in contents.lines().skip(1) {
            // tleap recognizes frcmod sections by their first four letters
            // (NONBOND, IMPROPER, DIHEDRAL, ...).
            let trimmed = line.trim();
            let keyword = if trimmed.len() >= 4 && trimmed.chars().all(|c| c.is_ascii_alphabetic())
            {
                &trimmed[..4]
            } else {
                trimmed
            };
            section = match keyword {
                "MASS" => Section::Mass,
                "BOND" => Section::Bond,
                "ANGL" => Section::Angle,
                "DIHE" => Section::Dihedral,
                "IMPR" => Section::Improper,
                "NONB" => Section::Nonbond,
                _ => {
                    if !line.trim().is_empty() {
                        self.parse_lines(section, std::iter::once(line))?;
                    }
                    section
                }
            };
        }
        Ok(())
    }

    fn parse_lines<'a>(
        &mut self,
        section: Section,
        lines: impl Iterator<Item = &'a str>,
    ) -> Result<()> {
        for raw in lines {
            let line = raw.split('!').next().unwrap_or("").trim_end();
            if line.trim().is_empty()
                || line.trim_start().starts_with("MOD4")
                || line.trim() == "END"
            {
                continue;
            }
            match section {
                Section::Mass => {
                    let fields = line.split_whitespace().collect::<Vec<_>>();
                    if fields.len() >= 2
                        && let Ok(mass) = fields[1].parse()
                    {
                        self.masses.insert(fields[0].to_string(), mass);
                    }
                }
                Section::Bond => {
                    if let Some((types, values)) = parse_typed_values(line, 2)
                        && values.len() >= 2
                    {
                        self.bonds.insert(
                            canonical_pair(&types[0], &types[1]),
                            BondParameter {
                                force: values[0],
                                length: values[1],
                            },
                        );
                    }
                }
                Section::Angle => {
                    if let Some((types, values)) = parse_typed_values(line, 3)
                        && values.len() >= 2
                    {
                        self.angles.insert(
                            [types[0].clone(), types[1].clone(), types[2].clone()],
                            AngleParameter {
                                force: values[0],
                                degrees: values[1],
                            },
                        );
                    }
                }
                Section::Dihedral => {
                    let parsed = parse_typed_values(line, 4).or_else(|| {
                        let (types, _, _) = self.pending_dihedral.as_ref()?;
                        let values = line
                            .split_whitespace()
                            .take_while(|v| v.parse::<f64>().is_ok())
                            .filter_map(|v| v.parse().ok())
                            .collect::<Vec<_>>();
                        (values.len() >= 4).then(|| (types.to_vec(), values))
                    });
                    if let Some((types, values)) = parsed
                        && values.len() >= 4
                    {
                        let pattern: [String; 4] = types.try_into().expect("four torsion types");
                        let mut reversed = pattern.clone();
                        reversed.reverse();
                        let continuation = self
                            .pending_dihedral
                            .as_ref()
                            .filter(|(p, _, _)| p == &pattern || p == &reversed);
                        let scee = scaling_annotation(line, "SCEE")
                            .unwrap_or(continuation.map_or(1.2, |p| p.1));
                        let scnb = scaling_annotation(line, "SCNB")
                            .unwrap_or(continuation.map_or(2.0, |p| p.2));
                        if continuation.is_none() {
                            self.dihedrals
                                .retain(|(p, _)| p != &pattern && p != &reversed);
                        }
                        self.dihedrals.push((
                            pattern.clone(),
                            TorsionParameter {
                                force: values[1] / values[0].abs().max(1.),
                                phase_degrees: values[2],
                                periodicity: values[3].abs().round() as i32,
                                scee,
                                scnb,
                            },
                        ));
                        self.pending_dihedral = (values[3] < 0.).then_some((pattern, scee, scnb));
                    }
                }
                Section::Improper => {
                    if let Some((types, values)) = parse_typed_values(line, 4)
                        && values.len() >= 3
                    {
                        let entry = (
                            [
                                types[0].clone(),
                                types[1].clone(),
                                types[2].clone(),
                                types[3].clone(),
                            ],
                            TorsionParameter {
                                scee: scaling_annotation(line, "SCEE").unwrap_or(1.2),
                                scnb: scaling_annotation(line, "SCNB").unwrap_or(2.0),
                                force: values[0],
                                phase_degrees: values[1],
                                periodicity: values[2].abs().round() as i32,
                            },
                            self.files,
                        );
                        // A line read again replaces the earlier copy in place.
                        match self
                            .impropers
                            .iter()
                            .position(|(pattern, _, _)| pattern[..] == types[..4])
                        {
                            Some(index) => self.impropers[index] = entry,
                            None => self.impropers.push(entry),
                        }
                    }
                }
                Section::Nonbond => {
                    if let Some((atom_type, radius, epsilon)) = parse_nonbond_line(line) {
                        self.nonbonded.insert(atom_type, (radius, epsilon));
                    }
                }
                Section::None => {}
            }
        }
        Ok(())
    }
}

fn split_blocks(contents: &str) -> Vec<Vec<&str>> {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    for line in contents.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                blocks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        blocks.push(current);
    }
    blocks
}

fn parse_typed_values(line: &str, type_count: usize) -> Option<(Vec<String>, Vec<f64>)> {
    let prefix_width = match type_count {
        2 => 5,
        3 => 8,
        4 => 11,
        _ => return None,
    };
    if line.len() < prefix_width {
        return None;
    }
    let prefix = &line[..prefix_width];
    let types = prefix
        .split('-')
        .map(str::trim)
        .map(str::to_string)
        .collect::<Vec<_>>();
    if types.len() != type_count || types.iter().any(String::is_empty) {
        return None;
    }
    let values = line[prefix_width..]
        .split_whitespace()
        .take_while(|value| value.parse::<f64>().is_ok())
        .filter_map(|value| value.parse().ok())
        .collect::<Vec<_>>();
    Some((types, values))
}

fn scaling_annotation(line: &str, name: &str) -> Option<f64> {
    let marker = format!("{name}=");
    let start = line.find(&marker)? + marker.len();
    line[start..]
        .split_whitespace()
        .next()?
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.)
}

fn parse_nonbond_line(line: &str) -> Option<(String, f64, f64)> {
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() < 3 || matches!(fields[0], "MOD4" | "RE" | "END") {
        return None;
    }
    Some((
        fields[0].to_string(),
        fields[1].parse().ok()?,
        fields[2].parse().ok()?,
    ))
}

fn canonical_pair(first: &str, second: &str) -> [String; 2] {
    if first <= second {
        [first.to_string(), second.to_string()]
    } else {
        [second.to_string(), first.to_string()]
    }
}

/// An improper parameter line matched to a centre (see
/// [`ParameterSet::amber_improper`]).
pub(crate) struct AmberImproper {
    pub parameter: TorsionParameter,
    /// Which outer atom goes to positions 1, 2 and 4 of the line.
    pub order: [usize; 3],
    pub line: [String; 4],
}

/// tleap's atom order for an improper whose parameter line (outer types
/// `line`, positions 1, 2 and 4) holds `atoms` (index, atom type) in those
/// positions: as LEaP's `ParmSetImproperOrderAtoms` finishes, the atoms in
/// wildcard positions are sorted by index, then atoms of equal type.  Returns
/// the atoms for positions 1, 2 and 4.
pub(crate) fn amber_improper_order(atoms: [(usize, &str); 3], line: [&str; 3]) -> [usize; 3] {
    let mut atoms = atoms;
    for i in 0..3 {
        if line[i] != "X" {
            continue;
        }
        let best = (i + 1..3)
            .filter(|&j| line[j] == "X")
            .min_by_key(|&j| atoms[j].0)
            .filter(|&j| atoms[j].0 < atoms[i].0);
        if let Some(j) = best {
            atoms.swap(i, j);
        }
    }
    for i in 0..3 {
        let best = (i + 1..3)
            .filter(|&j| atoms[j].1 == atoms[i].1)
            .min_by_key(|&j| atoms[j].0)
            .filter(|&j| atoms[j].0 < atoms[i].0);
        if let Some(j) = best {
            atoms.swap(i, j);
        }
    }
    atoms.map(|(index, _)| index)
}

fn best_torsions(
    parameters: &[([String; 4], TorsionParameter)],
    query: [&str; 4],
    improper: bool,
) -> Option<Vec<TorsionParameter>> {
    let permutations = if improper {
        vec![
            query,
            [query[1], query[0], query[2], query[3]],
            [query[0], query[3], query[2], query[1]],
            [query[3], query[1], query[2], query[0]],
            [query[1], query[3], query[2], query[0]],
            [query[3], query[0], query[2], query[1]],
        ]
    } else {
        vec![query, [query[3], query[2], query[1], query[0]]]
    };
    let mut best_score = None;
    let mut found = Vec::new();
    for (pattern, parameter) in parameters {
        let score = permutations
            .iter()
            .filter(|candidate| {
                pattern
                    .iter()
                    .zip(candidate.iter())
                    .all(|(expected, actual)| expected == "X" || expected == *actual)
            })
            .map(|_| pattern.iter().filter(|value| value.as_str() != "X").count())
            .max();
        let Some(score) = score else {
            continue;
        };
        match best_score {
            Some(best) if score < best => {}
            Some(best) if score == best => found.push(*parameter),
            _ => {
                best_score = Some(score);
                found.clear();
                found.push(*parameter);
            }
        }
    }
    (!found.is_empty()).then_some(found)
}

/// The mass of an atom of `element` that no parameter file gives a mass:
/// its standard atomic weight ([`crate::elements`]; 0 only for an element
/// beyond the table, which the prepared-system check refuses).
pub(crate) fn element_mass(element: u8) -> f64 {
    crate::elements::standard_atomic_weight(element).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torsion_continuations_scaling_and_override_are_preserved() {
        let mut p = ParameterSet::default();
        p.parse_lines(
            Section::Dihedral,
            [
                "Cg-Cg-Os-Cg   1 0.3 0.0 -3. SCEE=1.0 SCNB=1.0",
                "              1 0.2 180.0 2.",
            ]
            .into_iter(),
        )
        .unwrap();
        let t = p.dihedrals(["Cg", "Cg", "Os", "Cg"]).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t[1].scee, 1.);
        assert_eq!(t[1].scnb, 1.);
        p.parse_lines(
            Section::Dihedral,
            ["Cg-Cg-Os-Cg   1 0.7 0.0 1. SCEE=1.2 SCNB=2.0"].into_iter(),
        )
        .unwrap();
        let t = p.dihedrals(["Cg", "Cg", "Os", "Cg"]).unwrap();
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].force, 0.7);
        assert_eq!(t[0].scee, 1.2);
    }

    #[test]
    fn loads_combined_parameter_precedence() {
        let parameters = ParameterSet::load().unwrap();
        assert!((parameters.mass("CX", 6) - 12.01).abs() < 1e-6);
        assert!((parameters.bond("C", "N").unwrap().length - 1.335).abs() < 1e-6);
        assert!(parameters.angle("N", "CX", "C").is_ok());
        assert!(parameters.dihedrals(["X", "C", "N", "X"]).is_ok());
        assert!(parameters.nonbonded("OW").is_ok());
        assert!(parameters.nonbonded("Na+").is_ok());
    }
}
