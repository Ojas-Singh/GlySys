//! Chemical Component Dictionary definitions and RCSB downloads, with the
//! same order and cache as the `glysysbuilder` command line: local files
//! first, then the cache, then the RCSB (unless offline). Only component
//! codes (and PDB IDs for [`fetch_pdb`]) are sent.

use std::path::{Path, PathBuf};
use std::time::Duration;

use glysys::ComponentLibrary;

/// Where definitions come from, as given by the Python caller.
#[derive(Debug, Clone, Default)]
pub(crate) struct ComponentSource {
    /// mmCIF files, directories of `.cif` files, or mmCIF text.
    pub ccd: Vec<String>,
    pub offline: bool,
    pub cache: Option<PathBuf>,
}

/// What loading the definitions did, reported back to Python.
#[derive(Debug, Default)]
pub(crate) struct ComponentNotes {
    pub downloaded: Vec<String>,
    pub from_cache: Vec<String>,
    pub failed: Vec<String>,
}

pub(crate) fn cache_root() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .map(|base| base.join("glysys"))
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .build()
        .into()
}

pub(crate) fn download(url: &str) -> Result<String, String> {
    let mut response = agent()
        .get(url)
        .call()
        .map_err(|error| format!("{url}: {error}"))?;
    response
        .body_mut()
        .with_config()
        .limit(512 * 1024 * 1024)
        .read_to_string()
        .map_err(|error| format!("{url}: {error}"))
}

fn add_local(library: &mut ComponentLibrary, entry: &str) -> Result<(), String> {
    let looks_like_text = entry.contains('\n') && entry.contains("data_");
    if looks_like_text {
        return library
            .add_cif(entry)
            .map(|_| ())
            .map_err(|error| format!("invalid chemical component definition: {error}"));
    }
    let path = Path::new(entry);
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|error| format!("{}: {error}", path.display()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("cif"))
            })
            .collect();
        files.sort();
        files
    } else {
        vec![path.to_path_buf()]
    };
    for file in files {
        let text = std::fs::read_to_string(&file)
            .map_err(|error| format!("{}: {error}", file.display()))?;
        library
            .add_cif(&text)
            .map_err(|error| format!("{}: {error}", file.display()))?;
    }
    Ok(())
}

/// Definitions for `requests`: local entries, then the cache, then the RCSB.
/// A component that cannot be found is left out (and listed in `failed`);
/// preparation then reports the residue that needed it.
pub(crate) fn library(
    requests: Vec<String>,
    source: &ComponentSource,
) -> Result<(ComponentLibrary, ComponentNotes), String> {
    let mut library = ComponentLibrary::new();
    let mut notes = ComponentNotes::default();
    for entry in &source.ccd {
        add_local(&mut library, entry)?;
    }
    let cache = source
        .cache
        .clone()
        .or_else(|| cache_root().map(|root| root.join("ccd")));
    for id in requests {
        if library.get(&id).is_some() {
            continue;
        }
        let cached = cache.as_ref().map(|dir| dir.join(format!("{id}.cif")));
        if let Some(path) = &cached
            && let Ok(text) = std::fs::read_to_string(path)
            && library.add_cif(&text).is_ok()
        {
            notes.from_cache.push(id);
            continue;
        }
        if source.offline {
            notes.failed.push(format!("{id}: not available offline"));
            continue;
        }
        let url = format!("https://files.rcsb.org/ligands/download/{id}.cif");
        match download(&url) {
            Ok(text) if library.add_cif(&text).is_ok() => {
                if let Some(path) = cached {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent).ok();
                    }
                    std::fs::write(path, &text).ok();
                }
                notes.downloaded.push(id);
            }
            Ok(_) => notes
                .failed
                .push(format!("{id}: the RCSB returned an unreadable definition")),
            Err(error) => notes.failed.push(format!("{id}: {error}")),
        }
    }
    Ok((library, notes))
}

/// PDB text of an entry from the RCSB, cached as `<cache>/pdb/<ID>.pdb`.
pub(crate) fn fetch_pdb(
    id: &str,
    cache: Option<PathBuf>,
    offline: bool,
) -> Result<(String, bool), String> {
    let id = id.trim().to_ascii_uppercase();
    if id.len() != 4 || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
        return Err(format!("{id:?} is not a four-character PDB ID"));
    }
    let cached = cache
        .or_else(|| cache_root().map(|root| root.join("pdb")))
        .map(|dir| dir.join(format!("{id}.pdb")));
    if let Some(path) = &cached
        && let Ok(text) = std::fs::read_to_string(path)
        && !text.trim().is_empty()
    {
        return Ok((text, true));
    }
    if offline {
        return Err(format!("{id} is not in the PDB cache and offline=True"));
    }
    let text = download(&format!("https://files.rcsb.org/download/{id}.pdb"))?;
    if let Some(path) = cached {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(path, &text).ok();
    }
    Ok((text, false))
}
