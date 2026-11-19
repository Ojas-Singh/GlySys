//! A small reader for the CIF 1.1 syntax used by PDBx/mmCIF files.
//!
//! The reader keeps the text it is given and records every value as a span
//! of it (eight bytes per value), so a 500,000-atom `_atom_site` loop costs
//! about 90 MB on top of the text and no string is copied until a field is
//! used. It understands data blocks, `loop_` tables, single-valued items,
//! quoted values (a quote closes only before whitespace or the end of the
//! line), semicolon text fields and comments; save frames and global blocks
//! are skipped. It reads text only: decompression and file access belong to
//! the caller, so the library stays usable in WebAssembly.

use std::collections::HashMap;

use crate::{BuildError, Result};

/// One value of a CIF file: a span of the source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    start: u32,
    /// Length in bytes; the top bit marks a quoted (or text-field) value.
    length: u32,
}

const QUOTED: u32 = 1 << 31;

impl Span {
    fn range(self) -> std::ops::Range<usize> {
        let start = self.start as usize;
        start..start + (self.length & !QUOTED) as usize
    }

    fn quoted(self) -> bool {
        self.length & QUOTED != 0
    }
}

/// A table of one category: the rows of a `loop_`, or the single row of the
/// category's key-value items.
#[derive(Debug, Clone)]
struct Table {
    /// Item names after the category, lower case (`cartn_x` of `_atom_site.Cartn_x`).
    columns: Vec<String>,
    values: Vec<Span>,
}

/// One `data_` block.
#[derive(Debug, Clone)]
pub(crate) struct Block<'a> {
    text: &'a str,
    /// Category (lower case, with the leading underscore) -> table.
    tables: HashMap<String, Table>,
}

/// A borrowed view of one category of a block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Category<'b, 'a> {
    block: &'b Block<'a>,
    table: &'b Table,
}

/// A column of a category; `None` columns are absent from the file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Column(Option<usize>);

impl<'a> Block<'a> {
    /// The category `name` (`_atom_site`), looped or single-valued.
    pub fn category<'b>(&'b self, name: &str) -> Option<Category<'b, 'a>> {
        self.tables
            .get(&name.to_ascii_lowercase())
            .map(|table| Category { block: self, table })
    }

    fn value(&self, span: Span) -> Value<'a> {
        Value {
            text: &self.text[span.range()],
            quoted: span.quoted(),
        }
    }
}

impl<'a> Category<'_, 'a> {
    pub fn rows(&self) -> usize {
        self.table
            .values
            .len()
            .checked_div(self.table.columns.len())
            .unwrap_or(0)
    }

    /// The column of item `name` (case-insensitive, without the category).
    pub fn column(&self, name: &str) -> Column {
        Column(
            self.table
                .columns
                .iter()
                .position(|column| column.eq_ignore_ascii_case(name)),
        )
    }

    /// The first of several alternative columns present in the file.
    pub fn first_column(&self, names: &[&str]) -> Column {
        names
            .iter()
            .map(|name| self.column(name))
            .find(|column| column.0.is_some())
            .unwrap_or(Column(None))
    }

    pub fn has(&self, column: Column) -> bool {
        column.0.is_some()
    }

    /// The value in `row` of `column`; an absent column reads as unknown (`?`).
    pub fn get(&self, row: usize, column: Column) -> Value<'a> {
        match column.0 {
            Some(index) => self
                .block
                .value(self.table.values[row * self.table.columns.len() + index]),
            None => Value::UNKNOWN,
        }
    }
}

/// A CIF value. Unquoted `?` (unknown) and `.` (inapplicable) are null.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Value<'a> {
    pub text: &'a str,
    pub quoted: bool,
}

impl<'a> Value<'a> {
    const UNKNOWN: Value<'static> = Value {
        text: "?",
        quoted: false,
    };

    pub fn is_null(&self) -> bool {
        !self.quoted && (self.text == "?" || self.text == ".")
    }

    /// The text, or `None` for `?` and `.`.
    pub fn as_str(&self) -> Option<&'a str> {
        (!self.is_null()).then_some(self.text)
    }

    pub fn as_f64(&self) -> Option<f64> {
        let text = self.as_str()?;
        // CIF numbers may carry a standard uncertainty: 12.345(6).
        let number = text.split_once('(').map_or(text, |(number, _)| number);
        number.parse().ok()
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_str()?.parse().ok()
    }
}

/// Whether `text` is CIF rather than PDB: its first line that is neither
/// blank nor a comment opens a data block.
pub(crate) fn looks_like_cif(text: &str) -> bool {
    text.lines()
        .map(str::trim_start)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .is_some_and(|line| {
            line.get(..5)
                .is_some_and(|start| start.eq_ignore_ascii_case("data_"))
        })
}

/// Parse every data block of a CIF text.
pub(crate) fn parse(text: &str) -> Result<Vec<Block<'_>>> {
    if text.len() >= (QUOTED as usize) {
        return Err(BuildError::InvalidPdb(
            "mmCIF text larger than 2 GB is not supported".into(),
        ));
    }
    let tokens = tokenize(text)?;
    let mut blocks: Vec<Block> = Vec::new();
    let mut index = 0;
    // Tokens of a save frame or global block are skipped.
    let mut skipping = false;
    while index < tokens.len() {
        let token = tokens[index];
        let word = &text[token.range()];
        if !token.quoted() {
            if keyword(word, "data_").is_some() {
                blocks.push(Block {
                    text,
                    tables: HashMap::new(),
                });
                skipping = false;
                index += 1;
                continue;
            }
            if keyword(word, "save_").is_some() {
                // `save_name` opens a frame, a bare `save_` closes it.
                skipping = word.len() > 5;
                index += 1;
                continue;
            }
            if keyword(word, "global_").is_some() {
                skipping = true;
                index += 1;
                continue;
            }
        }
        if skipping {
            index += 1;
            continue;
        }
        let Some(block) = blocks.last_mut() else {
            // Values before the first data block: ignore, as other readers do.
            index += 1;
            continue;
        };
        if !token.quoted() && word.eq_ignore_ascii_case("loop_") {
            index += 1;
            let mut tags = Vec::new();
            while index < tokens.len()
                && !tokens[index].quoted()
                && text[tokens[index].range()].starts_with('_')
            {
                tags.push(&text[tokens[index].range()]);
                index += 1;
            }
            let start = index;
            while index < tokens.len() && !ends_values(text, tokens[index]) {
                index += 1;
            }
            let values = &tokens[start..index];
            let Some(first) = tags.first() else {
                return Err(BuildError::InvalidPdb(
                    "mmCIF loop_ without item names".into(),
                ));
            };
            if values.len() % tags.len() != 0 {
                return Err(BuildError::InvalidPdb(format!(
                    "mmCIF loop of {first}: {} values do not fill rows of {} items",
                    values.len(),
                    tags.len()
                )));
            }
            let (category, _) = split_tag(first);
            let mut columns = Vec::with_capacity(tags.len());
            for tag in &tags {
                let (other, item) = split_tag(tag);
                if !other.eq_ignore_ascii_case(category) {
                    return Err(BuildError::InvalidPdb(format!(
                        "mmCIF loop mixes categories {category} and {other}"
                    )));
                }
                columns.push(item.to_ascii_lowercase());
            }
            block.tables.insert(
                category.to_ascii_lowercase(),
                Table {
                    columns,
                    values: values.to_vec(),
                },
            );
            continue;
        }
        if !token.quoted() && word.starts_with('_') {
            let value = tokens
                .get(index + 1)
                .copied()
                .filter(|value| !ends_values(text, *value));
            let Some(value) = value else {
                return Err(BuildError::InvalidPdb(format!(
                    "mmCIF item {word} has no value"
                )));
            };
            let (category, item) = split_tag(word);
            let table = block
                .tables
                .entry(category.to_ascii_lowercase())
                .or_insert_with(|| Table {
                    columns: Vec::new(),
                    values: Vec::new(),
                });
            // A single-valued item joins its category's one-row table; a
            // repeated item replaces the earlier value.
            let item = item.to_ascii_lowercase();
            match table.columns.iter().position(|column| *column == item) {
                Some(position) if table.values.len() == table.columns.len() => {
                    table.values[position] = value;
                }
                _ if table.values.len() == table.columns.len() => {
                    table.columns.push(item);
                    table.values.push(value);
                }
                _ => {
                    return Err(BuildError::InvalidPdb(format!(
                        "mmCIF category {category} is both looped and single-valued"
                    )));
                }
            }
            index += 2;
            continue;
        }
        // A stray value outside any loop.
        index += 1;
    }
    if blocks.is_empty() {
        return Err(BuildError::InvalidPdb(
            "mmCIF text has no data block".into(),
        ));
    }
    Ok(blocks)
}

/// `_category.item` -> (`_category`, `item`); a tag without a dot is its own category.
fn split_tag(tag: &str) -> (&str, &str) {
    tag.split_once('.').unwrap_or((tag, ""))
}

/// The rest of `word` after a case-insensitive reserved `prefix`.
fn keyword<'w>(word: &'w str, prefix: &str) -> Option<&'w str> {
    word.get(..prefix.len())
        .filter(|start| start.eq_ignore_ascii_case(prefix))
        .map(|_| &word[prefix.len()..])
}

/// Whether `token` ends the values of a loop: a tag or a reserved word.
fn ends_values(text: &str, token: Span) -> bool {
    if token.quoted() {
        return false;
    }
    let word = &text[token.range()];
    word.starts_with('_')
        || word.eq_ignore_ascii_case("loop_")
        || keyword(word, "data_").is_some()
        || keyword(word, "save_").is_some()
        || keyword(word, "global_").is_some()
        || word.eq_ignore_ascii_case("stop_")
}

fn tokenize(text: &str) -> Result<Vec<Span>> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::with_capacity(bytes.len() / 6);
    let mut index = 0usize;
    let mut line_start = true;
    let span = |start: usize, end: usize, quoted: bool| Span {
        start: start as u32,
        length: (end - start) as u32 | if quoted { QUOTED } else { 0 },
    };
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'\n' {
            line_start = true;
            index += 1;
            continue;
        }
        if line_start && byte == b';' {
            // Text field: from after the `;` to the next line that starts with `;`.
            let start = index + 1;
            let mut cursor = start;
            let end = loop {
                match bytes[cursor..].iter().position(|&b| b == b'\n') {
                    Some(offset) => {
                        let newline = cursor + offset;
                        if bytes.get(newline + 1) == Some(&b';') {
                            break newline;
                        }
                        cursor = newline + 1;
                    }
                    None => {
                        return Err(BuildError::InvalidPdb(
                            "mmCIF text field (;) is not closed".into(),
                        ));
                    }
                }
            };
            let value_end = if end > start && bytes[end - 1] == b'\r' {
                end - 1
            } else {
                end
            };
            tokens.push(span(start, value_end, true));
            // Skip the closing `;`.
            index = end + 2;
            line_start = false;
            continue;
        }
        line_start = false;
        if byte.is_ascii_whitespace() {
            index += 1;
            continue;
        }
        if byte == b'#' {
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
            continue;
        }
        if byte == b'\'' || byte == b'"' {
            // A quote closes only when whitespace or the line end follows it.
            let start = index + 1;
            let mut cursor = start;
            let mut end = None;
            while cursor < bytes.len() && bytes[cursor] != b'\n' {
                if bytes[cursor] == byte
                    && bytes
                        .get(cursor + 1)
                        .is_none_or(|next| next.is_ascii_whitespace())
                {
                    end = Some(cursor);
                    break;
                }
                cursor += 1;
            }
            match end {
                Some(end) => {
                    tokens.push(span(start, end, true));
                    index = end + 1;
                }
                None => {
                    // Unterminated: the rest of the line, as permissive readers do.
                    let end = if cursor > start && bytes[cursor - 1] == b'\r' {
                        cursor - 1
                    } else {
                        cursor
                    };
                    tokens.push(span(start, end, true));
                    index = cursor;
                }
            }
            continue;
        }
        let start = index;
        while index < bytes.len() && !bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        tokens.push(span(start, index, false));
    }
    Ok(tokens)
}

/// Quote a value for writing, if CIF syntax requires it.
pub(crate) fn quote(value: &str) -> String {
    if value.is_empty() {
        return "?".into();
    }
    let needs_quotes = value.contains(|c: char| c.is_whitespace())
        || value.starts_with(['_', '#', '$', '\'', '"', ';', '[', ']'])
        || value == "?"
        || value == "."
        || ["data_", "loop_", "save_", "global_", "stop_"]
            .iter()
            .any(|word| keyword(value, word).is_some());
    if !needs_quotes {
        return value.to_string();
    }
    if !value.contains("' ") && !value.ends_with('\'') && !value.contains('\n') {
        format!("'{value}'")
    } else if !value.contains("\" ") && !value.ends_with('"') && !value.contains('\n') {
        format!("\"{value}\"")
    } else {
        format!("\n;{value}\n;\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "# comment\ndata_TEST\n_cell.length_a 10.5(2)\n_cell.length_b   20\n\
_struct.title\n;A multi-line\n title\n;\nloop_\n_atom_site.id\n_atom_site.label_atom_id\n\
_atom_site.auth_comp_id\n1 \"O5'\" NAG\n2 'it''s' ?\n3 C1 .\n_exptl.method 'X-RAY DIFFRACTION'\n";

    #[test]
    fn reads_items_loops_quotes_and_text_fields() {
        let blocks = parse(TEXT).unwrap();
        assert_eq!(blocks.len(), 1);
        let block = &blocks[0];
        let cell = block.category("_cell").unwrap();
        assert_eq!(cell.rows(), 1);
        assert_eq!(cell.get(0, cell.column("length_a")).as_f64(), Some(10.5));
        assert_eq!(cell.get(0, cell.column("Length_B")).as_f64(), Some(20.0));
        let title = block.category("_struct").unwrap();
        assert_eq!(
            title.get(0, title.column("title")).text,
            "A multi-line\n title"
        );
        let atoms = block.category("_atom_site").unwrap();
        assert_eq!(atoms.rows(), 3);
        let name = atoms.column("label_atom_id");
        let residue = atoms.column("auth_comp_id");
        assert_eq!(atoms.get(0, name).as_str(), Some("O5'"));
        assert_eq!(atoms.get(1, name).as_str(), Some("it''s"));
        assert!(atoms.get(1, residue).is_null());
        assert!(atoms.get(2, residue).is_null());
        assert!(atoms.get(0, atoms.column("missing")).is_null());
        let method = block.category("_exptl").unwrap();
        assert_eq!(
            method.get(0, method.column("method")).as_str(),
            Some("X-RAY DIFFRACTION")
        );
    }

    #[test]
    fn quoted_question_mark_is_a_value() {
        let blocks = parse("data_x\n_a.b '?'\n_a.c ?\n").unwrap();
        let category = blocks[0].category("_a").unwrap();
        assert_eq!(category.get(0, category.column("b")).as_str(), Some("?"));
        assert_eq!(category.get(0, category.column("c")).as_str(), None);
    }

    #[test]
    fn ragged_loop_is_an_error() {
        assert!(parse("data_x\nloop_\n_a.b\n_a.c\n1 2 3\n").is_err());
    }

    #[test]
    fn sniffing_skips_comments_and_blank_lines() {
        assert!(looks_like_cif("\n# hello\n  data_1ABC\n"));
        assert!(!looks_like_cif("HEADER    data_\nATOM      1"));
        assert!(!looks_like_cif(""));
    }

    #[test]
    fn values_that_need_quotes_are_quoted() {
        assert_eq!(quote("C1"), "C1");
        assert_eq!(quote("O5'"), "O5'");
        assert_eq!(quote("X-RAY DIFFRACTION"), "'X-RAY DIFFRACTION'");
        assert_eq!(quote("?"), "'?'");
        assert_eq!(quote(""), "?");
        assert_eq!(quote("_x"), "'_x'");
    }
}
