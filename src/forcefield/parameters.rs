use std::collections::HashMap;

use crate::amber_data;
use crate::{BuildError, ProteinForceField, Result, WaterModel};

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

/// A residue-specific CMAP grid (`frcmod.ff19SB`): the energy, in kcal/mol,
/// on a `resolution` x `resolution` grid of (phi, psi) from -180 degrees in
/// steps of 360 / `resolution`, in the order of the parameter file.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CmapParameter {
    pub title: String,
    pub residues: Vec<String>,
    pub resolution: usize,
    pub values: Vec<f64>,
}

#[derive(Debug, Default)]
pub(crate) struct ParameterSet {
    masses: HashMap<String, f64>,
    bonds: HashMap<[String; 2], BondParameter>,
    angles: HashMap<[String; 3], AngleParameter>,
    dihedrals: Vec<([String; 4], TorsionParameter)>,
    pending_dihedral: Option<([String; 4], f64, f64)>,
    impropers: Vec<([String; 4], TorsionParameter)>,
    nonbonded: HashMap<String, (f64, f64)>,
    nonbonded_aliases: HashMap<String, String>,
    /// CMAP grids in the order the parameter files define them.
    cmaps: Vec<CmapParameter>,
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
    Cmap,
}

/// The parameter files of one system, in the order tleap loads them: the
/// protein leaprc, `leaprc.DNA.OL15` and `leaprc.RNA.OL3`, `leaprc.GLYCAM_06j-1`
/// and the water leaprc. With ff19SB the nucleic-acid and GLYCAM files are
/// loaded only for a system that holds such residues, as a tleap user sources
/// them only then: loaded after ff19SB they redefine parameters ff19SB changed
/// (`parm10.dat` and `GLYCAM_06j.dat` give the S, SH and HS Lennard-Jones
/// parameters of parm10). With ff14SB every file is always loaded; none of
/// them changes a parameter ff14SB uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Stack {
    pub protein: ProteinForceField,
    pub water: WaterModel,
    pub nucleic: bool,
    pub glycam: bool,
}

impl ParameterSet {
    /// ff14SB, OL15/OL3, GLYCAM06j-1, TIP3P and its ions.
    pub(crate) fn load() -> Result<Self> {
        Self::load_stack(Stack {
            protein: ProteinForceField::Ff14sb,
            water: WaterModel::Tip3p,
            nucleic: true,
            glycam: true,
        })
    }

    pub(crate) fn load_stack(stack: Stack) -> Result<Self> {
        let mut parameters = Self::default();
        match stack.protein {
            ProteinForceField::Ff14sb => {
                parameters.parse_legacy(amber_data::PARM10)?;
                // OL15 only defines DNA-specific atom types (C1, C2, C7, CJ); RNA
                // OL3 is parm10 itself.  ff14SB is applied afterwards as in tleap.
                parameters.parse_frcmod(amber_data::DNA_OL15_FRCMOD)?;
                parameters.parse_frcmod(amber_data::FF14SB)?;
                parameters.parse_legacy(amber_data::GLYCAM)?;
            }
            ProteinForceField::Ff19sb => {
                parameters.parse_legacy(amber_data::PARM19)?;
                parameters.parse_frcmod(amber_data::FF19SB)?;
                if stack.nucleic {
                    // leaprc.DNA.OL15 and leaprc.RNA.OL3 both load parm10.dat.
                    parameters.parse_legacy(amber_data::PARM10)?;
                    parameters.parse_frcmod(amber_data::DNA_OL15_FRCMOD)?;
                }
                if stack.glycam {
                    parameters.parse_legacy(amber_data::GLYCAM)?;
                }
            }
        }
        match stack.water {
            WaterModel::Tip3p => {
                parameters.parse_frcmod(amber_data::TIP3P)?;
                parameters.parse_frcmod(amber_data::IONS_JC)?;
                // Li/Merz 12-6 compromise (CM) set for divalent ions in TIP3P.
                parameters.parse_frcmod(amber_data::IONS_LM)?;
            }
            WaterModel::Opc => {
                parameters.parse_frcmod(amber_data::OPC)?;
                // Li/Merz 12-6 for OPC: HFE set for monovalent, CM set for
                // multivalent ions.
                parameters.parse_frcmod(amber_data::IONS_LM_OPC)?;
            }
            WaterModel::Opc3 => {
                parameters.parse_frcmod(amber_data::OPC3)?;
                parameters.parse_frcmod(amber_data::IONS_LM_OPC3)?;
            }
            WaterModel::Spce => {
                parameters.parse_frcmod(amber_data::SPCE)?;
                parameters.parse_frcmod(amber_data::IONS_JC_SPCE)?;
                parameters.parse_frcmod(amber_data::IONS_LM_SPCE)?;
            }
            WaterModel::Tip4pew => {
                parameters.parse_frcmod(amber_data::TIP4PEW)?;
                parameters.parse_frcmod(amber_data::IONS_JC_TIP4PEW)?;
                parameters.parse_frcmod(amber_data::IONS_LM_TIP4PEW)?;
            }
        }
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

    pub(crate) fn improper(&self, types: [&str; 4]) -> Option<Vec<TorsionParameter>> {
        best_torsions(&self.impropers, types, true)
    }

    /// Every CMAP grid, in the order the parameter files define them.
    pub(crate) fn cmaps(&self) -> &[CmapParameter] {
        &self.cmaps
    }

    /// The CMAP grid tleap gives a residue of this name (the last one whose
    /// residue list holds it), as an index into [`Self::cmaps`].
    pub(crate) fn cmap_for_residue(&self, residue: &str) -> Option<usize> {
        self.cmaps
            .iter()
            .rposition(|cmap| cmap.residues.iter().any(|name| name == residue))
    }

    fn parse_legacy(&mut self, contents: &str) -> Result<()> {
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
        let mut section = Section::None;
        let mut lines = contents.lines().skip(1);
        while let Some(line) = lines.next() {
            if section == Section::Cmap {
                self.parse_cmap_line(line, &mut lines)?;
                continue;
            }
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
                // CMAP is the last section of an frcmod file (frcmod.ff19SB).
                "CMAP" => Section::Cmap,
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

    /// One line of an frcmod CMAP section: `%FLAG CMAP_COUNT`, `CMAP_TITLE`
    /// (title on the next line), `CMAP_RESLIST n` (residue names on the
    /// following lines), `CMAP_RESOLUTION r` and `CMAP_PARAMETER` (r x r
    /// values on the following lines).
    fn parse_cmap_line<'a>(
        &mut self,
        line: &'a str,
        lines: &mut impl Iterator<Item = &'a str>,
    ) -> Result<()> {
        let invalid = |what: &str| BuildError::ForceField(format!("invalid CMAP section: {what}"));
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.first() != Some(&"%FLAG") {
            return if fields.is_empty() {
                Ok(())
            } else {
                Err(invalid(line))
            };
        }
        match fields.get(1).copied() {
            Some("CMAP_COUNT") => self.cmaps.push(CmapParameter {
                title: String::new(),
                residues: Vec::new(),
                resolution: 0,
                values: Vec::new(),
            }),
            Some("CMAP_TITLE") => {
                let title = lines.next().ok_or_else(|| invalid("no title"))?;
                self.cmaps
                    .last_mut()
                    .ok_or_else(|| invalid("title before count"))?
                    .title = title.trim().to_string();
            }
            Some("CMAP_RESLIST") => {
                let count = fields
                    .get(2)
                    .and_then(|value| value.parse::<usize>().ok())
                    .ok_or_else(|| invalid(line))?;
                let cmap = self
                    .cmaps
                    .last_mut()
                    .ok_or_else(|| invalid("residues before count"))?;
                while cmap.residues.len() < count {
                    let names = lines.next().ok_or_else(|| invalid("short residue list"))?;
                    cmap.residues
                        .extend(names.split_whitespace().map(str::to_string));
                }
            }
            Some("CMAP_RESOLUTION") => {
                let resolution = fields
                    .get(2)
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|value| *value > 0)
                    .ok_or_else(|| invalid(line))?;
                self.cmaps
                    .last_mut()
                    .ok_or_else(|| invalid("resolution before count"))?
                    .resolution = resolution;
            }
            Some("CMAP_PARAMETER") => {
                let cmap = self
                    .cmaps
                    .last_mut()
                    .ok_or_else(|| invalid("grid before count"))?;
                let size = cmap.resolution * cmap.resolution;
                if size == 0 {
                    return Err(invalid("grid before resolution"));
                }
                while cmap.values.len() < size {
                    let values = lines.next().ok_or_else(|| invalid("short grid"))?;
                    for value in values.split_whitespace() {
                        cmap.values
                            .push(value.parse().map_err(|_| invalid(values))?);
                    }
                }
                if cmap.values.len() != size {
                    return Err(invalid("grid size"));
                }
            }
            _ => return Err(invalid(line)),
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
                        // A later file's improper replaces an earlier one of
                        // the same types, as in tleap (parm10.dat loaded after
                        // parm19.dat for nucleic acids repeats every improper).
                        let pattern = [
                            types[0].clone(),
                            types[1].clone(),
                            types[2].clone(),
                            types[3].clone(),
                        ];
                        self.impropers.retain(|(existing, _)| existing != &pattern);
                        self.impropers.push((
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
                        ));
                    }
                }
                Section::Nonbond => {
                    if let Some((atom_type, radius, epsilon)) = parse_nonbond_line(line) {
                        self.nonbonded.insert(atom_type, (radius, epsilon));
                    }
                }
                Section::None | Section::Cmap => {}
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

pub(crate) fn element_mass(element: u8) -> f64 {
    match element {
        1 => 1.008,
        6 => 12.01,
        7 => 14.01,
        8 => 16.00,
        11 => 22.989_77,
        15 => 30.97,
        16 => 32.06,
        17 => 35.45,
        _ => 0.0,
    }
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
    fn ff19sb_cmap_grids_are_read_in_file_order() {
        let stack = |nucleic, glycam| Stack {
            protein: ProteinForceField::Ff19sb,
            water: WaterModel::Opc,
            nucleic,
            glycam,
        };
        let parameters = ParameterSet::load_stack(stack(false, false)).unwrap();
        let titles = parameters
            .cmaps()
            .iter()
            .map(|cmap| cmap.title.as_str())
            .collect::<Vec<_>>();
        assert_eq!(titles.len(), 16);
        assert_eq!((titles[0], titles[15]), ("Gly CMAP", "ASH CMAP"));
        assert!(
            parameters
                .cmaps()
                .iter()
                .all(|cmap| cmap.values.len() == 576)
        );
        assert_eq!(parameters.cmaps()[0].values[0], 0.82366);
        let leu = parameters.cmap_for_residue("TRP").unwrap();
        assert_eq!(parameters.cmaps()[leu].title, "Leu CMAP");
        assert_eq!(parameters.cmap_for_residue("NLN"), None);
        // ff19SB's sulfur, unless GLYCAM06j-1 or parm10 (OL15/OL3) follow it.
        assert_eq!(parameters.nonbonded("S").unwrap(), (1.9825, 0.2824));
        let glycam = ParameterSet::load_stack(stack(false, true)).unwrap();
        assert_eq!(glycam.nonbonded("S").unwrap(), (2.0, 0.25));
        assert_eq!(glycam.nonbonded("SH").unwrap(), (1.9825, 0.2824));
        let nucleic = ParameterSet::load_stack(stack(true, false)).unwrap();
        assert_eq!(nucleic.nonbonded("SH").unwrap(), (2.0, 0.25));
        // parm10.dat after parm19.dat: one improper per pattern, not two
        assert_eq!(nucleic.improper(["CX", "N", "C", "O"]).unwrap().len(), 1);
        assert_eq!(nucleic.improper(["CB", "NB", "CB", "CA"]).unwrap().len(), 1);
        // OPC: the extra point and the Li/Merz HFE sodium for OPC.
        assert_eq!(parameters.bond("OW", "EP").unwrap().length, 0.15939833);
        assert_eq!(parameters.nonbonded("Na+").unwrap(), (1.467, 0.02960343));
        assert_eq!(parameters.mass("EP", 0), 0.0);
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
