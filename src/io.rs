//! Molecular structure and parameterized-system input/output.
//!
//! Structure text is PDB or PDBx/mmCIF; every reader recognizes mmCIF by its
//! content (the first line that is not blank or a comment opens a `data_`
//! block), so `read_str` and the `*_str` entry points of the builder and the
//! fixer take either. Files may be gzipped.

use std::io::Read;
use std::path::Path;

/// Read a structure file as text, decompressing gzip (`.gz`, or any file
/// that starts with the gzip magic bytes). Invalid UTF-8 is replaced.
pub fn read_structure_text(path: impl AsRef<Path>) -> crate::Result<String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(crate::error::read_error(path.to_path_buf()))?;
    decode_structure_bytes(&bytes).map_err(crate::error::read_error(path.to_path_buf()))
}

/// Structure bytes as text, decompressing gzip when the bytes start with the
/// gzip magic number. Invalid UTF-8 is replaced.
pub fn decode_structure_bytes(bytes: &[u8]) -> std::io::Result<String> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut text = Vec::new();
        flate2::read::MultiGzDecoder::new(bytes).read_to_end(&mut text)?;
        return Ok(String::from_utf8(text)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()));
    }
    Ok(match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => String::from_utf8_lossy(bytes).into_owned(),
    })
}

/// PDB input and output. The readers take mmCIF too.
pub mod pdb {
    pub use crate::structure::{
        read_pdb as read, read_pdb_str as read_str, write_pdb as write,
        write_pdb_string as write_string,
    };
}

/// PDBx/mmCIF input and output (the readers are the same as [`pdb`]'s and
/// take either format).
pub mod mmcif {
    pub use crate::structure::{
        read_pdb as read, read_pdb_str as read_str, write_mmcif as write,
        write_mmcif_string as write_string,
    };
}

pub mod amber {
    use std::path::Path;

    use crate::{ParameterizedSystem, Result};

    pub fn to_prmtop(system: &ParameterizedSystem) -> Result<String> {
        crate::writers::amber::write_prmtop(&system.system)
    }

    pub fn to_inpcrd(system: &ParameterizedSystem) -> String {
        crate::writers::amber::write_inpcrd(&system.system, &system.amber_title())
    }

    pub fn write(
        system: &ParameterizedSystem,
        prmtop: impl AsRef<Path>,
        inpcrd: impl AsRef<Path>,
    ) -> Result<()> {
        let prmtop = prmtop.as_ref();
        let inpcrd = inpcrd.as_ref();
        std::fs::write(prmtop, to_prmtop(system)?)
            .map_err(crate::error::write_error(prmtop.to_path_buf()))?;
        std::fs::write(inpcrd, to_inpcrd(system))
            .map_err(crate::error::write_error(inpcrd.to_path_buf()))
    }
}

pub mod gromacs {
    use std::path::Path;

    use crate::{ParameterizedSystem, Result};

    pub fn to_topology(system: &ParameterizedSystem) -> String {
        crate::writers::gromacs::write_topology(&system.system, &system.gromacs_title())
    }

    pub fn to_gro(system: &ParameterizedSystem) -> String {
        crate::writers::gromacs::write_gro(&system.system)
    }

    pub fn write(
        system: &ParameterizedSystem,
        topology: impl AsRef<Path>,
        gro: impl AsRef<Path>,
    ) -> Result<()> {
        let topology = topology.as_ref();
        let gro = gro.as_ref();
        std::fs::write(topology, to_topology(system))
            .map_err(crate::error::write_error(topology.to_path_buf()))?;
        std::fs::write(gro, to_gro(system)).map_err(crate::error::write_error(gro.to_path_buf()))
    }
}
