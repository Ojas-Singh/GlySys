use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use glysys::{
    BuildOptions, ComponentLibrary, FixOptions, MissingResidues, MmcifIdentifiers, Naming,
    ProtonationOverrides, StructureFixer, StructureFormat, SystemBuilder,
};

#[derive(Debug, Parser)]
#[command(
    name = "glysysbuilder",
    version,
    about = "Prepare solvated Amber/GLYCAM systems in pure Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Analyze models, chains, glycans, attachment sites, and residue support.
    Inspect(InputArgs),
    /// Parameterize, solvate, ionize, and write Amber/GROMACS files.
    Prepare(PrepareArgs),
    /// Repair a structure (PDBFixer-style) and write the fixed structure plus a JSON report.
    Fix(FixArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MmcifIdsArg {
    Auth,
    Label,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MissingResiduesArg {
    None,
    Internal,
    All,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ProteinFfArg {
    Ff14sb,
    Ff19sb,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum WaterArg {
    Tip3p,
    Opc,
    Opc3,
    Spce,
    Tip4pew,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum NamingArg {
    Pdb,
    Amber,
}

#[derive(Debug, Args)]
struct FixArgs {
    #[command(flatten)]
    input: InputArgs,
    /// Output path. `.cif`/`.mmcif` writes mmCIF; any other name writes PDB,
    /// unless PDB cannot hold the structure (over 99,999 atoms, long chain
    /// IDs, residue numbers beyond 9999, coordinates beyond the PDB columns):
    /// then mmCIF goes to the same name with a `.cif` extension, with a
    /// notice. A `.gz` suffix compresses the file.
    #[arg(short, long)]
    output: PathBuf,
    /// Optional JSON report output path.
    #[arg(long)]
    report: Option<PathBuf>,
    /// pH for side-chain protonation states.
    #[arg(long, default_value_t = 7.0)]
    ph: f64,
    /// Model residues listed in SEQRES but missing from the coordinates:
    /// internal gaps (default), all (terminal tails too, built as extended
    /// strands; tails longer than 20 residues are reported), or none.
    #[arg(long, value_enum, default_value = "internal")]
    missing_residues: MissingResiduesArg,
    /// Keep modified residues (MSE, SEP, ...) instead of replacing them.
    #[arg(long)]
    keep_nonstandard: bool,
    /// Do not rebuild missing heavy atoms.
    #[arg(long)]
    no_missing_atoms: bool,
    /// Do not add hydrogens.
    #[arg(long)]
    no_hydrogens: bool,
    /// Remove crystallographic waters.
    #[arg(long)]
    remove_water: bool,
    /// Remove ligands, ions and other heterogens (glycans are kept).
    #[arg(long)]
    remove_heterogens: bool,
    /// Remove carbohydrate residues.
    #[arg(long)]
    remove_glycans: bool,
    /// Skip clash relief of rebuilt atoms.
    #[arg(long)]
    no_relax: bool,
    /// Residue naming in the output PDB.
    #[arg(long, value_enum, default_value = "pdb")]
    naming: NamingArg,
    #[command(flatten)]
    components: ComponentArgs,
}

#[derive(Debug, Args)]
struct InputArgs {
    /// Input structure: PDB or PDBx/mmCIF (recognized by content), either
    /// optionally gzipped (`.pdb.gz`, `.ent.gz`, `.cif.gz`).
    input: PathBuf,
    /// Load defaults from a TOML or JSON file.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Model number (PDB MODEL, mmCIF pdbx_PDB_model_num).
    #[arg(long)]
    model: Option<u32>,
    /// Preferred alternate-location identifier.
    #[arg(long)]
    altloc: Option<char>,
    /// mmCIF identifiers for chains, residues and atoms: author (as the PDB
    /// file shows them) or label.
    #[arg(long, value_enum)]
    mmcif_ids: Option<MmcifIdsArg>,
    /// Residue state override, for example A:42=HID.
    #[arg(long = "protonation", value_parser = parse_override)]
    protonation: Vec<(String, String)>,
}

#[derive(Debug, Args)]
struct PrepareArgs {
    #[command(flatten)]
    input: InputArgs,
    /// Output directory.
    #[arg(short, long)]
    output: PathBuf,
    /// Solute-to-box-face padding in Å.
    #[arg(long)]
    padding: Option<f64>,
    /// NaCl concentration in mol/L (ion counts by the SLTCAP rule).
    #[arg(long)]
    salt: Option<f64>,
    /// CaCl2 concentration in mol/L, added to the NaCl (Ca2+ with two Cl-).
    #[arg(long)]
    cacl2: Option<f64>,
    /// MgCl2 concentration in mol/L, added to the NaCl (Mg2+ with two Cl-).
    #[arg(long)]
    mgcl2: Option<f64>,
    /// Cation that neutralizes a negative solute: na (default), or ca / mg,
    /// one Ca2+ or Mg2+ per two charges.
    #[arg(long, value_parser = ["na", "ca", "mg"])]
    counterion: Option<String>,
    /// Electronic continuum correction: prosECCo75 scaled-charge ions and
    /// carbohydrate charged groups at 0.75 of their charge.
    #[arg(long)]
    ecc: bool,
    /// Write an unsolvated, non-periodic system without water or ions.
    #[arg(long)]
    no_water: bool,
    /// Solvate with water but do not add neutralizing ions or salt.
    #[arg(long)]
    no_ions: bool,
    /// Seed of the ion placement (the same seed gives the same system).
    #[arg(long)]
    seed: Option<u64>,
    /// Replace an existing generated bundle.
    #[arg(long)]
    overwrite: bool,
    /// Repair the structure first (missing atoms, hydrogens, modified residues).
    #[arg(long)]
    fix: bool,
    /// Hydrogen mass repartitioning: every hydrogen carries FACTOR x 1.008 Da,
    /// taken from its heavy atom (default 3: 3.024 Da, for a 4 fs time step).
    /// Water is left alone unless --hmr-water is given.
    #[arg(long, value_name = "FACTOR", num_args = 0..=1, default_missing_value = "3")]
    hmr: Option<f64>,
    /// Repartition the water hydrogens too (as GROMACS' mass-repartition-factor).
    #[arg(long, requires = "hmr")]
    hmr_water: bool,
    /// Protein force field: ff14sb (default) or ff19sb, with its
    /// residue-specific CMAP terms (the authors recommend OPC water). An ff19SB
    /// system is written for OpenMM, Amber and GROMACS; glysys-md refuses it.
    #[arg(long = "protein-ff", value_enum)]
    protein_ff: Option<ProteinFfArg>,
    /// Water model, with the ion parameters AmberTools loads for it: tip3p
    /// (default), opc, opc3, spce, tip4pew (opc and tip4pew carry a massless
    /// extra point). A model other than TIP3P is written for OpenMM, Amber and
    /// GROMACS; glysys-md refuses it.
    #[arg(long, value_enum)]
    water: Option<WaterArg>,
    #[command(flatten)]
    components: ComponentArgs,
}

/// Where Chemical Component Dictionary definitions come from.
#[derive(Debug, Args)]
struct ComponentArgs {
    /// Local Chemical Component Dictionary mmCIF files or directories (repeatable).
    #[arg(long = "ccd")]
    ccd: Vec<PathBuf>,
    /// Never download component definitions from the RCSB.
    #[arg(long)]
    offline: bool,
    /// Directory caching downloaded component definitions.
    #[arg(long)]
    ccd_cache: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect(arguments) => {
            let options = options(&arguments, None)?;
            let builder = SystemBuilder::new(options)?;
            let report = builder.inspect_pdb(&arguments.input)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Prepare(arguments) => {
            let mut options = options(&arguments.input, Some(&arguments))?;
            options.repair = options.repair || arguments.fix;
            let contents = glysys::io::read_structure_text(&arguments.input.input)?;
            let mut builder = SystemBuilder::new(options)?;
            let requests = builder.component_requests(&contents)?;
            *builder.components_mut() = component_library(requests, &arguments.components)?;
            let prepared = builder.prepare_pdb_str(&contents)?;
            prepared.write_bundle(&arguments.output)?;
            let limits = prepared.pdb_limits();
            if !limits.is_empty() {
                eprintln!(
                    "note: system.pdb cannot hold this system exactly ({}); system.cif has every identifier",
                    limits.join("; ")
                );
            }
            for warning in &prepared.report().warnings {
                match warning {
                    glysys::BuildWarning::SmallMoleculeParameterized(message) => {
                        eprintln!("small molecule: {message}")
                    }
                    glysys::BuildWarning::StructureRepaired(message) => eprintln!("{message}"),
                    _ => {}
                }
            }
            println!(
                "Prepared {} atoms ({} waters, {} Na+, {} Cl-) in {}",
                prepared.report().total_atoms,
                prepared.report().waters,
                prepared.report().sodium_ions,
                prepared.report().chloride_ions,
                arguments.output.display()
            );
            if let Some(repartition) = &prepared.report().mass_repartition {
                println!(
                    "Hydrogen masses repartitioned: {} hydrogens at {:.3} Da{}",
                    repartition.hydrogens,
                    repartition.hydrogen_mass_amu,
                    if repartition.water {
                        " (water included)"
                    } else {
                        " (water unchanged)"
                    }
                );
            }
        }
        Command::Fix(arguments) => {
            let build = options(&arguments.input, None)?;
            let requested = StructureFormat::from_path(&arguments.output);
            let fix_options = FixOptions {
                model: build.model,
                altloc: build.altloc,
                mmcif_identifiers: build.mmcif_identifiers,
                // mmCIF when asked for; otherwise PDB unless PDB cannot hold it.
                output_format: (requested == Some(StructureFormat::Mmcif))
                    .then_some(StructureFormat::Mmcif),
                protonation: build.protonation,
                ph: arguments.ph,
                missing_residues: match arguments.missing_residues {
                    MissingResiduesArg::None => MissingResidues::None,
                    MissingResiduesArg::Internal => MissingResidues::Internal,
                    MissingResiduesArg::All => MissingResidues::All,
                },
                replace_nonstandard: !arguments.keep_nonstandard,
                add_missing_atoms: !arguments.no_missing_atoms,
                add_hydrogens: !arguments.no_hydrogens,
                keep_water: !arguments.remove_water,
                keep_heterogens: !arguments.remove_heterogens,
                keep_glycans: !arguments.remove_glycans,
                relax: !arguments.no_relax,
                naming: match arguments.naming {
                    NamingArg::Pdb => Naming::Pdb,
                    NamingArg::Amber => Naming::Amber,
                },
            };
            let contents = glysys::io::read_structure_text(&arguments.input.input)?;
            let mut fixer = StructureFixer::new(fix_options)?;
            let requests = fixer.component_requests(&contents)?;
            let library = component_library(requests, &arguments.components)?;
            *fixer.components_mut() = library;
            let fixed = fixer.fix_pdb_str(&contents)?;
            let output = if fixed.format == StructureFormat::Mmcif
                && requested != Some(StructureFormat::Mmcif)
            {
                let path = with_format_extension(&arguments.output, StructureFormat::Mmcif);
                eprintln!(
                    "note: PDB format cannot hold the repaired structure; writing mmCIF to {}",
                    path.display()
                );
                path
            } else {
                arguments.output.clone()
            };
            write_text(&output, &fixed.pdb)?;
            if let Some(report) = &arguments.report {
                std::fs::write(report, serde_json::to_string_pretty(&fixed.report)?)?;
            }
            let report = &fixed.report;
            println!(
                "Fixed {} -> {} atoms ({} heavy atoms rebuilt, {} residues modelled, {} hydrogens added) in {}",
                report.atoms_in,
                report.atoms_out,
                report.heavy_atoms_added,
                report.residues_added,
                report.hydrogens_added,
                output.display()
            );
            for warning in &report.warnings {
                eprintln!("warning: {warning}");
            }
        }
    }
    Ok(())
}

fn options(input: &InputArgs, prepare: Option<&PrepareArgs>) -> anyhow::Result<BuildOptions> {
    let mut options = if let Some(path) = &input.config {
        BuildOptions::from_config_file(path)?
    } else {
        BuildOptions::default()
    };
    if let Some(model) = input.model {
        options.model = model;
    }
    if let Some(altloc) = input.altloc {
        options.altloc = Some(altloc);
    }
    match input.mmcif_ids {
        Some(MmcifIdsArg::Auth) => options.mmcif_identifiers = MmcifIdentifiers::Auth,
        Some(MmcifIdsArg::Label) => options.mmcif_identifiers = MmcifIdentifiers::Label,
        None => {}
    }
    let mut overrides: BTreeMap<String, String> = options.protonation.residues;
    overrides.extend(input.protonation.iter().cloned());
    options.protonation = ProtonationOverrides {
        residues: overrides,
    };
    if let Some(prepare) = prepare {
        if let Some(padding) = prepare.padding {
            options.padding_angstrom = padding;
        }
        if let Some(cacl2) = prepare.cacl2 {
            options.cacl2_molar = cacl2;
        }
        if let Some(mgcl2) = prepare.mgcl2 {
            options.mgcl2_molar = mgcl2;
        }
        match prepare.counterion.as_deref() {
            Some("ca") => options.counterion = glysys::Counterion::Calcium,
            Some("mg") => options.counterion = glysys::Counterion::Magnesium,
            Some(_) => options.counterion = glysys::Counterion::Sodium,
            None => {}
        }
        if prepare.ecc {
            options.ecc = true;
        }
        if let Some(factor) = prepare.hmr {
            options.mass_repartition_factor = factor;
        }
        if prepare.hmr_water {
            options.mass_repartition_water = true;
        }
        if let Some(protein) = prepare.protein_ff {
            options.protein_force_field = match protein {
                ProteinFfArg::Ff14sb => glysys::ProteinForceField::Ff14sb,
                ProteinFfArg::Ff19sb => glysys::ProteinForceField::Ff19sb,
            };
        }
        if let Some(water) = prepare.water {
            options.water_model = match water {
                WaterArg::Tip3p => glysys::WaterModel::Tip3p,
                WaterArg::Opc => glysys::WaterModel::Opc,
                WaterArg::Opc3 => glysys::WaterModel::Opc3,
                WaterArg::Spce => glysys::WaterModel::Spce,
                WaterArg::Tip4pew => glysys::WaterModel::Tip4pew,
            };
        }
        if let Some(salt) = prepare.salt {
            options.salt_molar = salt;
        }
        if let Some(seed) = prepare.seed {
            options.seed = seed;
        }
        if prepare.no_water {
            options.add_water = false;
            options.add_ions = false;
        } else if prepare.no_ions {
            options.add_ions = false;
        }
        options.overwrite = prepare.overwrite || options.overwrite;
    }
    Ok(options)
}

/// Chemical component definitions for ligands and modified residues:
/// local files first, then the cache, then the RCSB (unless offline).
fn component_library(
    requests: Vec<String>,
    arguments: &ComponentArgs,
) -> anyhow::Result<ComponentLibrary> {
    let mut library = ComponentLibrary::new();
    for path in &arguments.ccd {
        let files = if path.is_dir() {
            std::fs::read_dir(path)?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| {
                    path.extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("cif"))
                })
                .collect()
        } else {
            vec![path.clone()]
        };
        for file in files {
            library.add_cif(&std::fs::read_to_string(&file)?)?;
        }
    }
    let requests = requests
        .into_iter()
        .filter(|id| library.get(id).is_none())
        .collect::<Vec<_>>();
    let cache = arguments.ccd_cache.clone().or_else(|| {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
            .map(|base| base.join("glysys").join("ccd"))
    });
    let mut downloaded = 0;
    for id in requests {
        let cached = cache.as_ref().map(|dir| dir.join(format!("{id}.cif")));
        if let Some(path) = &cached
            && let Ok(text) = std::fs::read_to_string(path)
            && library.add_cif(&text).is_ok()
        {
            continue;
        }
        if arguments.offline {
            continue;
        }
        let url = format!("https://files.rcsb.org/ligands/download/{id}.cif");
        let text = match ureq::get(&url).call() {
            Ok(mut response) => response.body_mut().read_to_string()?,
            Err(error) => {
                eprintln!("warning: could not download component {id}: {error}");
                continue;
            }
        };
        if library.add_cif(&text).is_ok() {
            downloaded += 1;
            if let Some(path) = cached {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).ok();
                }
                std::fs::write(path, &text).ok();
            }
        }
    }
    if downloaded > 0 {
        eprintln!("Downloaded {downloaded} chemical component definitions from the RCSB");
    }
    Ok(library)
}

/// `path` with the extension of `format`, keeping a `.gz` suffix
/// (`fixed.pdb.gz` -> `fixed.cif.gz`).
fn with_format_extension(path: &std::path::Path, format: StructureFormat) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (stem, gz) = match name.strip_suffix(".gz") {
        Some(stem) => (stem.to_string(), ".gz"),
        None => (name.clone(), ""),
    };
    let stem = match stem.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_string(),
        _ => stem,
    };
    path.with_file_name(format!("{stem}.{}{gz}", format.extension()))
}

/// Write text, gzip-compressed when the path ends in `.gz`.
fn write_text(path: &std::path::Path, text: &str) -> anyhow::Result<()> {
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"))
    {
        use std::io::Write;
        let file = std::fs::File::create(path)?;
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        encoder.write_all(text.as_bytes())?;
        encoder.finish()?;
    } else {
        std::fs::write(path, text)?;
    }
    Ok(())
}

fn parse_override(value: &str) -> Result<(String, String), String> {
    let (selector, state) = value
        .split_once('=')
        .ok_or_else(|| "expected SELECTOR=STATE, for example A:42=HID".to_string())?;
    if selector.trim().is_empty() || state.trim().is_empty() {
        return Err("selector and state must both be non-empty".into());
    }
    Ok((
        selector.trim().to_string(),
        state.trim().to_ascii_uppercase(),
    ))
}
