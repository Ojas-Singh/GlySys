//! PDBx/mmCIF structure input: the model, alternate locations and the
//! records GlySys reads from PDB headers, mapped onto the structures the PDB
//! reader produces ([`crate::pdb::RawModel`]).
//!
//! | PDB record | mmCIF category |
//! |---|---|
//! | ATOM/HETATM, MODEL, TER | `_atom_site` (TER: end of each polymer instance) |
//! | SEQRES | `_pdbx_poly_seq_scheme` (else `_entity_poly_seq` + `_entity_poly`) |
//! | REMARK 465 | `_pdbx_unobs_or_zero_occ_residues` (polymer, unobserved) |
//! | MODRES | `_pdbx_struct_mod_residue` |
//! | SSBOND, LINK, CONECT between residues | `_struct_conn` (typed) |
//! | CRYST1 | `_cell`, `_symmetry` |
//!
//! Author identifiers are used by default, as the PDB-format file shows them;
//! [`MmcifIdentifiers::Label`] switches to the label identifiers. Unlike a
//! PDB file, an mmCIF file says what each connection is: metal coordination
//! (`metalc`) and hydrogen bonds stay in [`RawModel::connections`] and never
//! become covalent `links` or CONECT-style bonds.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::cif::{self, Block, Category, Column, Value};
use crate::glycan_view::{CrabView, ViewAtom};
use crate::model::Vec3;
use crate::pdb::{
    Connection, ConnectionKind, DeclaredLink, MmcifIdentifiers, ModelAssembler, PdbAtom, RawModel,
    ResidueKey, UnitCell, guess_element, normalize_element,
};
use crate::{BuildError, Result};

/// Read the selected model of mmCIF text.
pub(crate) fn read_model(
    contents: &str,
    model: u32,
    altloc: Option<char>,
    identifiers: MmcifIdentifiers,
) -> Result<RawModel> {
    let blocks = cif::parse(contents)?;
    Entry::new(&blocks[0], identifiers)?.raw_model(model, altloc)
}

/// The selected model and the coordinate view crabWURCS reads glycans from,
/// from one parse of the text.
pub(crate) fn read_model_and_view(
    contents: &str,
    model: u32,
    altloc: Option<char>,
    identifiers: MmcifIdentifiers,
) -> Result<(RawModel, CrabView)> {
    let blocks = cif::parse(contents)?;
    let entry = Entry::new(&blocks[0], identifiers)?;
    let raw = entry.raw_model(model, altloc)?;
    let view = entry.crab_view(model)?;
    Ok((raw, view))
}

/// The `_atom_site` columns GlySys reads.
struct AtomColumns {
    group: Column,
    id: Column,
    element: Column,
    atom: Column,
    altloc: Column,
    residue_name: Column,
    chain: Column,
    number: Column,
    label_asym: Column,
    label_seq: Column,
    label_comp: Column,
    label_atom: Column,
    label_entity: Column,
    auth_seq: Column,
    insertion: Column,
    x: Column,
    y: Column,
    z: Column,
    occupancy: Column,
    b_factor: Column,
    charge: Column,
    model: Column,
}

struct Entry<'b, 'a> {
    block: &'b Block<'a>,
    atoms: Category<'b, 'a>,
    columns: AtomColumns,
    identifiers: MmcifIdentifiers,
    /// Entities of type `polymer` (`_entity.type`), if the file says.
    polymer_entities: Option<HashSet<&'a str>>,
}

/// One `_atom_site` row as GlySys reads it.
struct SiteAtom {
    row: usize,
    atom: PdbAtom,
    altloc: Option<char>,
    /// Occupancy as written (0 when absent), to rank alternate locations.
    occupancy: f64,
    hetero: bool,
    charge: i32,
}

impl<'b, 'a> Entry<'b, 'a> {
    fn new(block: &'b Block<'a>, identifiers: MmcifIdentifiers) -> Result<Self> {
        let atoms = block.category("_atom_site").ok_or_else(|| {
            BuildError::InvalidPdb("mmCIF file has no _atom_site category".into())
        })?;
        let auth = identifiers == MmcifIdentifiers::Auth;
        let pick = |auth_name: &str, label_name: &str| {
            if auth {
                atoms.first_column(&[auth_name, label_name])
            } else {
                atoms.first_column(&[label_name, auth_name])
            }
        };
        let columns = AtomColumns {
            group: atoms.column("group_PDB"),
            id: atoms.column("id"),
            element: atoms.column("type_symbol"),
            atom: pick("auth_atom_id", "label_atom_id"),
            altloc: atoms.column("label_alt_id"),
            residue_name: pick("auth_comp_id", "label_comp_id"),
            chain: pick("auth_asym_id", "label_asym_id"),
            number: pick("auth_seq_id", "label_seq_id"),
            label_asym: atoms.first_column(&["label_asym_id", "auth_asym_id"]),
            label_seq: atoms.column("label_seq_id"),
            label_comp: atoms.first_column(&["label_comp_id", "auth_comp_id"]),
            label_atom: atoms.first_column(&["label_atom_id", "auth_atom_id"]),
            label_entity: atoms.column("label_entity_id"),
            auth_seq: atoms.first_column(&["auth_seq_id", "label_seq_id"]),
            insertion: atoms.column("pdbx_PDB_ins_code"),
            x: atoms.column("Cartn_x"),
            y: atoms.column("Cartn_y"),
            z: atoms.column("Cartn_z"),
            occupancy: atoms.column("occupancy"),
            b_factor: atoms.column("B_iso_or_equiv"),
            charge: atoms.column("pdbx_formal_charge"),
            model: atoms.column("pdbx_PDB_model_num"),
        };
        for (column, name) in [
            (columns.x, "Cartn_x"),
            (columns.y, "Cartn_y"),
            (columns.z, "Cartn_z"),
            (columns.atom, "atom_id"),
            (columns.residue_name, "comp_id"),
            (columns.chain, "asym_id"),
            (columns.number, "seq_id"),
        ] {
            if !atoms.has(column) {
                return Err(BuildError::InvalidPdb(format!(
                    "mmCIF _atom_site has no {name} column"
                )));
            }
        }
        let polymer_entities = block.category("_entity").map(|entity| {
            let id = entity.column("id");
            let kind = entity.column("type");
            (0..entity.rows())
                .filter(|&row| {
                    entity
                        .get(row, kind)
                        .as_str()
                        .is_some_and(|kind| kind.eq_ignore_ascii_case("polymer"))
                })
                .filter_map(|row| entity.get(row, id).as_str())
                .collect()
        });
        Ok(Self {
            block,
            atoms,
            columns,
            identifiers,
            polymer_entities,
        })
    }

    fn row_model(&self, row: usize) -> Option<u32> {
        let value = self.atoms.get(row, self.columns.model);
        if value.is_null() {
            Some(1)
        } else {
            value.as_i64().and_then(|model| u32::try_from(model).ok())
        }
    }

    /// Residue number and insertion code of a row in the chosen identifiers.
    fn residue_number(&self, row: usize) -> Result<(i32, Option<char>)> {
        let label_seq = self.atoms.get(row, self.columns.label_seq).as_i64();
        if self.identifiers == MmcifIdentifiers::Label
            && let Some(number) = label_seq
        {
            return Ok((number as i32, None));
        }
        let number = self
            .atoms
            .get(row, self.columns.auth_seq)
            .as_i64()
            .or(label_seq)
            .and_then(|number| i32::try_from(number).ok())
            .ok_or_else(|| {
                BuildError::InvalidPdb(format!(
                    "mmCIF _atom_site row {} has no residue number",
                    row + 1
                ))
            })?;
        Ok((
            number,
            first_char(self.atoms.get(row, self.columns.insertion)),
        ))
    }

    fn site_atom(&self, row: usize) -> Result<SiteAtom> {
        let get = |column| self.atoms.get(row, column);
        let coordinate = |column, label| {
            get(column).as_f64().ok_or_else(|| {
                BuildError::InvalidPdb(format!(
                    "mmCIF _atom_site row {} has invalid {label}",
                    row + 1
                ))
            })
        };
        let name = get(self.columns.atom).as_str().unwrap_or("").to_string();
        let residue_name = get(self.columns.residue_name)
            .as_str()
            .unwrap_or("")
            .to_string();
        let chain = get(self.columns.chain).as_str().unwrap_or("").to_string();
        let (residue_number, insertion_code) = self.residue_number(row)?;
        let element = match get(self.columns.element).as_str() {
            Some(symbol) if symbol.chars().all(|c| c.is_ascii_alphabetic()) => {
                normalize_element(symbol)
            }
            _ => guess_element(&pdb_atom_field(&name), &residue_name),
        };
        let written_occupancy = get(self.columns.occupancy).as_f64();
        let serial = get(self.columns.id)
            .as_i64()
            .and_then(|id| u32::try_from(id).ok())
            .filter(|&id| id < 900_000_000)
            .unwrap_or(900_000_000 + row as u32);
        Ok(SiteAtom {
            row,
            atom: PdbAtom {
                serial,
                name,
                residue_name,
                chain,
                residue_number,
                insertion_code,
                element,
                occupancy: written_occupancy.unwrap_or(1.0).clamp(0.0, 1.0),
                b_factor: get(self.columns.b_factor).as_f64().unwrap_or(0.0).max(0.0),
                position: Vec3 {
                    x: coordinate(self.columns.x, "Cartn_x")?,
                    y: coordinate(self.columns.y, "Cartn_y")?,
                    z: coordinate(self.columns.z, "Cartn_z")?,
                },
            },
            altloc: first_char(get(self.columns.altloc)),
            occupancy: written_occupancy.unwrap_or(0.0),
            hetero: get(self.columns.group)
                .as_str()
                .is_some_and(|group| group.eq_ignore_ascii_case("HETATM")),
            charge: get(self.columns.charge)
                .as_i64()
                .and_then(|charge| i32::try_from(charge).ok())
                .unwrap_or(0),
        })
    }

    /// The rows of `model`, failing when the model does not exist.
    fn model_rows(&self, model: u32) -> Result<Vec<usize>> {
        let rows = (0..self.atoms.rows())
            .filter(|&row| self.row_model(row) == Some(model))
            .collect::<Vec<_>>();
        if rows.is_empty() {
            let any = (0..self.atoms.rows()).any(|row| self.row_model(row).is_some());
            return Err(if any {
                BuildError::ModelNotFound(model)
            } else {
                BuildError::InvalidPdb("selected model contains no atoms".into())
            });
        }
        Ok(rows)
    }

    /// Whether a row belongs to a polymer instance (a TER follows the last).
    fn polymer_row(&self, row: usize) -> bool {
        match &self.polymer_entities {
            Some(polymers) if self.atoms.has(self.columns.label_entity) => self
                .atoms
                .get(row, self.columns.label_entity)
                .as_str()
                .is_some_and(|entity| polymers.contains(entity)),
            _ => self
                .atoms
                .get(row, self.columns.label_seq)
                .as_i64()
                .is_some(),
        }
    }

    fn raw_model(&self, model: u32, altloc: Option<char>) -> Result<RawModel> {
        let rows = self.model_rows(model)?;
        let mut result = RawModel::default();
        let mut assembler = ModelAssembler::new();
        let mut previous: Option<(&str, bool)> = None;
        let mut site_atoms = Vec::with_capacity(rows.len());
        for &row in &rows {
            let asym = self.atoms.get(row, self.columns.label_asym).text;
            // The end of a polymer instance is where the PDB file has TER.
            if let Some((previous_asym, polymer)) = previous
                && previous_asym != asym
                && polymer
            {
                assembler.ter();
            }
            previous = Some((asym, self.polymer_row(row)));
            let site = self.site_atom(row)?;
            assembler.add(site.atom.clone(), site.altloc, site.occupancy);
            site_atoms.push(site);
        }
        if previous.is_some_and(|(_, polymer)| polymer) {
            assembler.ter();
        }
        self.read_sequence(&mut result);
        self.read_unobserved(model, &mut result);
        self.read_modified(&mut result);
        result.cell = self.read_cell();
        self.read_connections(&site_atoms, &mut result);
        assembler.finish(altloc, &mut result)?;
        Ok(result)
    }

    /// SEQRES: the sequence of every polymer chain.
    fn read_sequence(&self, result: &mut RawModel) {
        let auth = self.identifiers == MmcifIdentifiers::Auth;
        if let Some(scheme) = self.block.category("_pdbx_poly_seq_scheme") {
            let chain = if auth {
                scheme.first_column(&["pdb_strand_id", "asym_id"])
            } else {
                scheme.column("asym_id")
            };
            let asym = scheme.column("asym_id");
            let sequence = scheme.column("seq_id");
            let name = scheme.column("mon_id");
            let mut seen = HashSet::new();
            for row in 0..scheme.rows() {
                let (Some(chain), Some(name)) = (
                    scheme.get(row, chain).as_str(),
                    scheme.get(row, name).as_str(),
                ) else {
                    continue;
                };
                // Microheterogeneity lists several monomers at one position;
                // SEQRES has the first.
                if !seen.insert((scheme.get(row, asym).text, scheme.get(row, sequence).text)) {
                    continue;
                }
                result
                    .seqres
                    .entry(chain.to_string())
                    .or_default()
                    .push(name.to_string());
            }
            return;
        }
        // Older files: the entity sequence, repeated for each chain of it.
        let (Some(sequence), Some(polymers)) = (
            self.block.category("_entity_poly_seq"),
            self.block.category("_entity_poly"),
        ) else {
            return;
        };
        let mut chains_of_entity: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        if auth {
            let entity = polymers.column("entity_id");
            let strands = polymers.column("pdbx_strand_id");
            for row in 0..polymers.rows() {
                if let (Some(entity), Some(strands)) = (
                    polymers.get(row, entity).as_str(),
                    polymers.get(row, strands).as_str(),
                ) {
                    chains_of_entity.entry(entity).or_default().extend(
                        strands
                            .split(',')
                            .map(str::trim)
                            .filter(|chain| !chain.is_empty())
                            .map(str::to_string),
                    );
                }
            }
        } else if let Some(asyms) = self.block.category("_struct_asym") {
            let id = asyms.column("id");
            let entity = asyms.column("entity_id");
            for row in 0..asyms.rows() {
                if let (Some(asym), Some(entity)) =
                    (asyms.get(row, id).as_str(), asyms.get(row, entity).as_str())
                {
                    chains_of_entity
                        .entry(entity)
                        .or_default()
                        .push(asym.to_string());
                }
            }
        }
        let entity = sequence.column("entity_id");
        let number = sequence.column("num");
        let name = sequence.column("mon_id");
        let mut by_entity: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        let mut seen = HashSet::new();
        for row in 0..sequence.rows() {
            let (Some(entity), Some(name)) = (
                sequence.get(row, entity).as_str(),
                sequence.get(row, name).as_str(),
            ) else {
                continue;
            };
            if seen.insert((entity, sequence.get(row, number).text)) {
                by_entity.entry(entity).or_default().push(name.to_string());
            }
        }
        for (entity, names) in by_entity {
            for chain in chains_of_entity.get(entity).into_iter().flatten() {
                result
                    .seqres
                    .entry(chain.clone())
                    .or_default()
                    .extend(names.iter().cloned());
            }
        }
    }

    /// REMARK 465: unobserved polymer residues of `model`.
    fn read_unobserved(&self, model: u32, result: &mut RawModel) {
        let Some(table) = self.block.category("_pdbx_unobs_or_zero_occ_residues") else {
            return;
        };
        let polymer = table.column("polymer_flag");
        let unobserved = table.column("occupancy_flag");
        let model_number = table.column("PDB_model_num");
        let label = self.identifiers == MmcifIdentifiers::Label;
        let chain = if label {
            table.first_column(&["label_asym_id", "auth_asym_id"])
        } else {
            table.first_column(&["auth_asym_id", "label_asym_id"])
        };
        let name = if label {
            table.first_column(&["label_comp_id", "auth_comp_id"])
        } else {
            table.first_column(&["auth_comp_id", "label_comp_id"])
        };
        let label_seq = table.column("label_seq_id");
        let auth_seq = table.first_column(&["auth_seq_id", "label_seq_id"]);
        let insertion = table.column("PDB_ins_code");
        for row in 0..table.rows() {
            if table
                .get(row, polymer)
                .as_str()
                .is_some_and(|flag| flag != "Y")
                || table
                    .get(row, unobserved)
                    .as_str()
                    .is_some_and(|flag| flag != "1")
                || table
                    .get(row, model_number)
                    .as_i64()
                    .is_some_and(|number| number != i64::from(model))
            {
                continue;
            }
            let (number, insertion_code) = match table.get(row, label_seq).as_i64() {
                Some(number) if label => (Some(number), None),
                _ => (
                    table.get(row, auth_seq).as_i64(),
                    first_char(table.get(row, insertion)),
                ),
            };
            let (Some(chain), Some(name), Some(number)) = (
                table.get(row, chain).as_str(),
                table.get(row, name).as_str(),
                number.and_then(|number| i32::try_from(number).ok()),
            ) else {
                continue;
            };
            result.unobserved.push((
                ResidueKey {
                    chain: chain.to_string(),
                    number,
                    insertion_code,
                },
                name.to_string(),
            ));
        }
    }

    /// MODRES: modified residues and their standard parents.
    fn read_modified(&self, result: &mut RawModel) {
        let Some(table) = self.block.category("_pdbx_struct_mod_residue") else {
            return;
        };
        let label = self.identifiers == MmcifIdentifiers::Label;
        let chain = if label {
            table.first_column(&["label_asym_id", "auth_asym_id"])
        } else {
            table.first_column(&["auth_asym_id", "label_asym_id"])
        };
        let name = if label {
            table.first_column(&["label_comp_id", "auth_comp_id"])
        } else {
            table.first_column(&["auth_comp_id", "label_comp_id"])
        };
        let label_seq = table.column("label_seq_id");
        let auth_seq = table.first_column(&["auth_seq_id", "label_seq_id"]);
        let insertion = table.column("PDB_ins_code");
        let parent = table.column("parent_comp_id");
        for row in 0..table.rows() {
            let (number, insertion_code) = match table.get(row, label_seq).as_i64() {
                Some(number) if label => (Some(number), None),
                _ => (
                    table.get(row, auth_seq).as_i64(),
                    first_char(table.get(row, insertion)),
                ),
            };
            let (Some(chain), Some(name), Some(number)) = (
                table.get(row, chain).as_str(),
                table.get(row, name).as_str(),
                number.and_then(|number| i32::try_from(number).ok()),
            ) else {
                continue;
            };
            result.modres.push((
                ResidueKey {
                    chain: chain.to_string(),
                    number,
                    insertion_code,
                },
                name.to_string(),
                table.get(row, parent).as_str().unwrap_or("").to_string(),
            ));
        }
    }

    /// CRYST1: `_cell` and `_symmetry`.
    fn read_cell(&self) -> Option<UnitCell> {
        let cell = self.block.category("_cell")?;
        let number = |name| cell.get(0, cell.column(name)).as_f64();
        let space_group = self
            .block
            .category("_symmetry")
            .and_then(|symmetry| {
                symmetry
                    .get(0, symmetry.column("space_group_name_H-M"))
                    .as_str()
                    .map(str::to_string)
            })
            .unwrap_or_default();
        Some(UnitCell {
            lengths: [
                number("length_a")?,
                number("length_b")?,
                number("length_c")?,
            ],
            angles: [
                number("angle_alpha")?,
                number("angle_beta")?,
                number("angle_gamma")?,
            ],
            space_group,
            z: cell
                .get(0, cell.column("Z_PDB"))
                .as_i64()
                .and_then(|z| u32::try_from(z).ok()),
        })
    }

    /// The key that finds a `_struct_conn` partner among `_atom_site` rows:
    /// label asym, component and atom, the label sequence number (or, for
    /// ligands and water, the author number and insertion code) and altloc.
    fn site_key(&self, row: usize) -> SiteKey<'a> {
        let get = |column| self.atoms.get(row, column);
        SiteKey {
            asym: get(self.columns.label_asym).text,
            component: get(self.columns.label_comp).text,
            atom: get(self.columns.label_atom).text,
            number: match get(self.columns.label_seq).as_str() {
                Some(number) => number,
                None => get(self.columns.auth_seq).text,
            },
            insertion: if get(self.columns.label_seq).is_null() {
                get(self.columns.insertion).as_str().unwrap_or("")
            } else {
                ""
            },
            altloc: get(self.columns.altloc).as_str().unwrap_or(""),
        }
    }

    /// `_struct_conn`: typed connections; the covalent ones also become
    /// `links`, `ssbonds` and CONECT-style bonds, as their PDB records would.
    fn read_connections(&self, site_atoms: &[SiteAtom], result: &mut RawModel) {
        // GlySys writes the CONECT records of its PDB output as
        // `_glysys_conect` (pairs of `_atom_site.id`).
        if let Some(table) = self.block.category("_glysys_conect") {
            let first = table.column("atom_site_id_1");
            let second = table.column("atom_site_id_2");
            let serials = site_atoms
                .iter()
                .map(|site| site.atom.serial)
                .collect::<HashSet<_>>();
            for row in 0..table.rows() {
                let id = |column| {
                    table
                        .get(row, column)
                        .as_i64()
                        .and_then(|id| u32::try_from(id).ok())
                };
                if let (Some(a), Some(b)) = (id(first), id(second))
                    && a != b
                    && serials.contains(&a)
                    && serials.contains(&b)
                {
                    result.conect.insert((a.min(b), a.max(b)));
                }
            }
        }
        let Some(table) = self.block.category("_struct_conn") else {
            return;
        };
        let mut by_key: HashMap<SiteKey, usize> = HashMap::new();
        let mut by_key_any_altloc: HashMap<SiteKey, usize> = HashMap::new();
        for (index, site) in site_atoms.iter().enumerate() {
            let key = self.site_key(site.row);
            by_key.entry(key).or_insert(index);
            by_key_any_altloc
                .entry(SiteKey { altloc: "", ..key })
                .or_insert(index);
        }
        let kind_column = table.column("conn_type_id");
        let distance = table.column("pdbx_dist_value");
        for row in 0..table.rows() {
            let kind = match table.get(row, kind_column).as_str() {
                Some(kind) => match kind.to_ascii_lowercase().as_str() {
                    "covale" | "covale_base" | "covale_phosphate" | "covale_sugar" => {
                        ConnectionKind::Covalent
                    }
                    "disulf" => ConnectionKind::Disulfide,
                    "metalc" => ConnectionKind::MetalCoordination,
                    "hydrog" => ConnectionKind::HydrogenBond,
                    other => ConnectionKind::Other(other.to_string()),
                },
                None => continue,
            };
            let partners = [1, 2].map(|partner| self.partner(&table, row, partner));
            let [Some(first), Some(second)] = partners else {
                continue;
            };
            let find = |partner: &Partner<'a>| {
                let key = partner.site_key;
                by_key.get(&key).copied().or_else(|| {
                    by_key_any_altloc
                        .get(&SiteKey { altloc: "", ..key })
                        .copied()
                })
            };
            let first_site = find(&first).map(|index| &site_atoms[index]);
            let second_site = find(&second).map(|index| &site_atoms[index]);
            // The residue key and atom name as this reader names them.
            let named = |partner: &Partner<'a>, site: Option<&SiteAtom>| match site {
                Some(site) => (
                    ResidueKey {
                        chain: site.atom.chain.clone(),
                        number: site.atom.residue_number,
                        insertion_code: site.atom.insertion_code,
                    },
                    site.atom.name.clone(),
                ),
                None => (partner.key.clone(), partner.atom.to_string()),
            };
            let (first_key, first_atom) = named(&first, first_site);
            let (second_key, second_atom) = named(&second, second_site);
            let symmetry = match (
                table.get(row, table.column("ptnr1_symmetry")).as_str(),
                table.get(row, table.column("ptnr2_symmetry")).as_str(),
            ) {
                (None, None) => None,
                (first, second) => Some((
                    first.unwrap_or("").to_string(),
                    second.unwrap_or("").to_string(),
                )),
            };
            let connection = Connection {
                kind,
                first: first_key,
                first_atom,
                first_altloc: first.altloc,
                second: second_key,
                second_atom,
                second_altloc: second.altloc,
                symmetry,
                distance: table.get(row, distance).as_f64(),
            };
            match connection.kind {
                ConnectionKind::Covalent => result.links.push(DeclaredLink {
                    first: connection.first.clone(),
                    first_atom: connection.first_atom.clone(),
                    second: connection.second.clone(),
                    second_atom: connection.second_atom.clone(),
                }),
                ConnectionKind::Disulfide => result
                    .ssbonds
                    .push((connection.first.clone(), connection.second.clone())),
                _ => {}
            }
            // A PDB file lists covalent connections in CONECT too.
            if connection.is_covalent()
                && let (Some(first), Some(second)) = (first_site, second_site)
                && first.atom.serial != second.atom.serial
            {
                let (a, b) = (first.atom.serial, second.atom.serial);
                result.conect.insert((a.min(b), a.max(b)));
            }
            result.connections.push(connection);
        }
    }

    /// Partner 1 or 2 of a `_struct_conn` row.
    fn partner(&self, table: &Category<'_, 'a>, row: usize, partner: u8) -> Option<Partner<'a>> {
        let get = |name: &str| table.get(row, table.column(name));
        let label = |item: &str| get(&format!("ptnr{partner}_label_{item}"));
        let auth = |item: &str| get(&format!("ptnr{partner}_auth_{item}"));
        let pdbx = |item: &str| get(&format!("pdbx_ptnr{partner}_{item}"));
        let atom = label("atom_id").as_str()?;
        let asym = label("asym_id").as_str().or(auth("asym_id").as_str())?;
        let component = label("comp_id").as_str().or(auth("comp_id").as_str())?;
        let label_seq = label("seq_id");
        let insertion = pdbx("PDB_ins_code");
        let altloc = pdbx("label_alt_id");
        let use_label = self.identifiers == MmcifIdentifiers::Label;
        let (number, insertion_code) = match label_seq.as_i64() {
            Some(number) if use_label => (number, None),
            _ => (
                auth("seq_id").as_i64().or(label_seq.as_i64())?,
                first_char(insertion),
            ),
        };
        let chain = if use_label {
            label("asym_id").as_str().or(auth("asym_id").as_str())?
        } else {
            auth("asym_id").as_str().or(label("asym_id").as_str())?
        };
        Some(Partner {
            site_key: SiteKey {
                asym,
                component,
                atom,
                number: match label_seq.as_str() {
                    Some(number) => number,
                    None => auth("seq_id").text,
                },
                insertion: if label_seq.is_null() {
                    insertion.as_str().unwrap_or("")
                } else {
                    ""
                },
                altloc: altloc.as_str().unwrap_or(""),
            },
            key: ResidueKey {
                chain: chain.to_string(),
                number: i32::try_from(number).ok()?,
                insertion_code,
            },
            atom,
            altloc: first_char(altloc),
        })
    }

    /// The coordinate view crabWURCS reads glycans from: every atom of the
    /// model (all alternate locations), the covalent connections as CONECT
    /// and the disulfides as SSBOND, as the PDB-format file would give them.
    fn crab_view(&self, model: u32) -> Result<CrabView> {
        let rows = self.model_rows(model)?;
        let mut atoms = Vec::with_capacity(rows.len());
        let mut sites = Vec::with_capacity(rows.len());
        for &row in &rows {
            let site = self.site_atom(row)?;
            atoms.push(ViewAtom {
                hetero: site.hetero,
                id: row as u64,
                name: site.atom.name.clone(),
                altloc: site.altloc,
                residue_name: site.atom.residue_name.clone(),
                chain: site.atom.chain.clone(),
                number: site.atom.residue_number,
                insertion_code: site.atom.insertion_code,
                position: site.atom.position,
                occupancy: site.atom.occupancy,
                b_factor: site.atom.b_factor,
                element: site.atom.element.clone(),
                charge: site.charge,
            });
            sites.push(site);
        }
        let mut raw = RawModel::default();
        self.read_connections(&sites, &mut raw);
        // CONECT pairs by serial -> the rows' view ids.
        let id_of_serial = sites
            .iter()
            .map(|site| (site.atom.serial, site.row as u64))
            .collect::<HashMap<_, _>>();
        let mut conect = raw
            .conect
            .iter()
            .filter_map(|(first, second)| {
                Some((*id_of_serial.get(first)?, *id_of_serial.get(second)?))
            })
            .collect::<Vec<_>>();
        conect.extend(heterogen_bonds(&atoms));
        crate::glycan_view::build(&atoms, &conect, &raw.ssbonds)
    }
}

/// Covalent bonds inside HETATM residues other than water, by distance
/// (heavy atoms under 1.95 Å, hydrogens under 1.35 Å; residues of up to 400
/// atoms), as atom-id pairs.
///
/// A PDB-format file lists these bonds as CONECT records (wwPDB writes them
/// from the Chemical Component Dictionary) and crabWURCS reads CONECT bonds
/// as declared ones, which decides some readings (an attachment through a
/// strained residue); an mmCIF file leaves them to the dictionary. The
/// distance rule is the one the structure fixer writes CONECT records with.
fn heterogen_bonds(atoms: &[ViewAtom]) -> Vec<(u64, u64)> {
    let mut residues: Vec<Vec<&ViewAtom>> = Vec::new();
    let mut index = HashMap::<(&str, i32, Option<char>, &str), usize>::new();
    for atom in atoms
        .iter()
        .filter(|atom| atom.hetero && !matches!(atom.residue_name.as_str(), "HOH" | "WAT" | "DOD"))
    {
        let key = (
            atom.chain.as_str(),
            atom.number,
            atom.insertion_code,
            atom.residue_name.as_str(),
        );
        let slot = *index.entry(key).or_insert_with(|| {
            residues.push(Vec::new());
            residues.len() - 1
        });
        residues[slot].push(atom);
    }
    let mut bonds = Vec::new();
    for residue in residues.iter().filter(|residue| residue.len() <= 400) {
        for (i, first) in residue.iter().enumerate() {
            for second in &residue[i + 1..] {
                // Alternate locations of one atom are not bonded to each other.
                if first.altloc.is_some()
                    && second.altloc.is_some()
                    && first.altloc != second.altloc
                {
                    continue;
                }
                let hydrogen = |atom: &ViewAtom| matches!(atom.element.as_str(), "H" | "D");
                let limit = match (hydrogen(first), hydrogen(second)) {
                    (true, true) => continue,
                    (false, false) => 1.95,
                    _ => 1.35,
                };
                if first.position.distance2(second.position) < limit * limit {
                    bonds.push((first.id, second.id));
                }
            }
        }
    }
    bonds
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SiteKey<'a> {
    asym: &'a str,
    component: &'a str,
    atom: &'a str,
    number: &'a str,
    insertion: &'a str,
    altloc: &'a str,
}

struct Partner<'a> {
    site_key: SiteKey<'a>,
    key: ResidueKey,
    atom: &'a str,
    altloc: Option<char>,
}

fn first_char(value: Value<'_>) -> Option<char> {
    value
        .as_str()
        .and_then(|text| text.chars().next())
        .filter(|character| !character.is_whitespace())
}

/// An atom name in the PDB atom-name columns, as [`guess_element`] expects.
fn pdb_atom_field(name: &str) -> String {
    if name.len() >= 4 {
        name.to_string()
    } else {
        format!(" {name:<3}")
    }
}
