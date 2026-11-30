//! Strict, dependency-free parsing of the supported GOTW `.mdp` recipe.
//!
//! This is deliberately a settings resolver, not a second topology builder.
//! A GlySys run still consumes a lossless `system.snapshot.json`, because a
//! GROMACS topology cannot safely be reconstructed from text without the
//! original parameter provenance.  The resolver makes the physical choices in
//! an `.mdp` explicit and refuses settings that would silently change the
//! Hamiltonian or integrator.
//!
//! A GOTW run is four parameter files: an energy minimisation, an NVT and an
//! NPT equilibration, and the NPT production. [`recipe`] turns them into one
//! protocol with a stage per dynamics file.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use glysys_dynamics::{
    ConstraintModel, ElectrostaticsModel, Ensemble, PressureCoupling, SimulationProtocol,
    SimulationStage, SolventModel, Thermostat, ThermostatGroup, coupling,
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedMdp {
    pub source: String,
    pub integrator: String,
    pub timestep_ps: f64,
    pub steps: usize,
    pub energy_output_interval_steps: Option<usize>,
    pub compressed_coordinate_interval_steps: Option<usize>,
    pub constraints: String,
    pub cutoff_scheme: String,
    pub cutoff_angstrom: f64,
    pub coulomb_type: String,
    pub vdw_type: String,
    pub vdw_modifier: String,
    pub dispersion_correction: String,
    pub thermostat: String,
    pub temperature_groups: Vec<String>,
    pub temperature_tau_ps: Vec<f64>,
    pub reference_temperature_k: Vec<f64>,
    pub pressure_coupling: String,
    pub pressure_coupling_type: String,
    pub pressure_tau_ps: Option<f64>,
    pub reference_pressure_bar: Option<f64>,
    pub compressibility_bar_inverse: Vec<f64>,
    pub pbc: String,
    pub com_mode: String,
    pub com_groups: Vec<String>,
    /// `nsttcouple`, `nstpcouple` and `nstcomm` when the file sets them
    /// (GROMACS' own defaults apply otherwise; the protocol of a recipe
    /// carries the coupling intervals grompp would choose).
    pub temperature_coupling_interval_steps: Option<usize>,
    pub pressure_coupling_interval_steps: Option<usize>,
    pub com_removal_interval_steps: Option<usize>,
    /// `fourierspacing` (converted to angstrom), `pme-order` and
    /// `ewald-rtol` when the file sets them.
    pub fourier_spacing_angstrom: Option<f64>,
    pub pme_order: Option<usize>,
    pub ewald_tolerance: Option<f64>,
    /// `mass-repartition-factor` (GROMACS 2024+) when it is above 1: every
    /// atom lighter than this multiple of the lightest mass (the 1.008 Da
    /// hydrogens, water included) is brought up to it, the heavy atom it is
    /// bonded to giving the difference.
    pub mass_repartition_factor: Option<f64>,
    /// Every parsed key/value is retained for audit output.  This makes a
    /// resolved run reproducible without depending on the source file later.
    pub raw: BTreeMap<String, String>,
}

fn value<'a>(raw: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    raw.get(key)
        .map(String::as_str)
        .ok_or_else(|| anyhow::anyhow!("GROMACS .mdp is missing required key '{key}'"))
}

fn parse_f64(raw: &BTreeMap<String, String>, key: &str) -> Result<f64> {
    value(raw, key)?
        .parse::<f64>()
        .with_context(|| format!("GROMACS .mdp key '{key}' must be a finite number"))
}

fn parse_usize(raw: &BTreeMap<String, String>, key: &str) -> Result<usize> {
    value(raw, key)?
        .parse::<usize>()
        .with_context(|| format!("GROMACS .mdp key '{key}' must be a non-negative integer"))
}

fn optional_positive_usize(raw: &BTreeMap<String, String>, key: &str) -> Result<Option<usize>> {
    let Some(value) = raw.get(key) else {
        return Ok(None);
    };
    let parsed = value
        .parse::<usize>()
        .with_context(|| format!("GROMACS .mdp key '{key}' must be a non-negative integer"))?;
    Ok((parsed > 0).then_some(parsed))
}

fn parse_list<T: std::str::FromStr>(raw: &BTreeMap<String, String>, key: &str) -> Result<Vec<T>>
where
    T::Err: std::fmt::Display,
{
    value(raw, key)?
        .split_whitespace()
        .map(|item| item.parse::<T>().map_err(|e| anyhow::anyhow!("{key}: {e}")))
        .collect()
}

fn parse_words(raw: &BTreeMap<String, String>, key: &str) -> Result<Vec<String>> {
    Ok(value(raw, key)?
        .split_whitespace()
        .map(str::to_owned)
        .collect())
}

fn equal_f64(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1.0e-9 * a.abs().max(b.abs()).max(1.0)
}

/// An energy-minimisation parameter file. GlySys minimises with L-BFGS
/// whatever the file's `integrator`; only the step limit is taken from it.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Minimization {
    pub source: String,
    pub integrator: String,
    pub steps: usize,
    pub raw: BTreeMap<String, String>,
}

const MINIMIZERS: [&str; 3] = ["steep", "cg", "l-bfgs"];

/// True when the file's `integrator` is an energy minimiser.
pub fn is_minimization(path: &Path) -> Result<bool> {
    let raw = read(path)?;
    Ok(MINIMIZERS.contains(&value(&raw, "integrator")?.to_ascii_lowercase().as_str()))
}

pub fn parse_minimization(path: &Path) -> Result<Minimization> {
    let raw = read(path)?;
    let integrator = value(&raw, "integrator")?.to_ascii_lowercase();
    if !MINIMIZERS.contains(&integrator.as_str()) {
        bail!("{} is not an energy-minimisation recipe", path.display());
    }
    let steps = parse_usize(&raw, "nsteps")?;
    Ok(Minimization {
        source: path.display().to_string(),
        integrator,
        steps,
        raw,
    })
}

fn read(path: &Path) -> Result<BTreeMap<String, String>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading GROMACS mdp {}", path.display()))?;
    let mut raw = BTreeMap::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.split(';').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            bail!("GROMACS .mdp line {} has no '='", line_number + 1);
        };
        // GROMACS accepts both hyphenated and underscore spellings for
        // several keys (the GOTW files use `tau_t`, `ref_t`, and
        // `comm_mode`). Normalize those aliases once so the resolver cannot
        // accidentally parse one spelling while ignoring the other.
        let key = key.trim().to_ascii_lowercase().replace('_', "-");
        let value = value.trim().to_owned();
        if key.is_empty() || value.is_empty() {
            bail!(
                "GROMACS .mdp line {} has an empty key or value",
                line_number + 1
            );
        }
        if raw.insert(key.clone(), value).is_some() {
            bail!("GROMACS .mdp contains duplicate key '{key}'");
        }
    }
    Ok(raw)
}

/// GROMACS writes -1 for "use the default" in its interval settings.
fn optional_interval(raw: &BTreeMap<String, String>, key: &str) -> Result<Option<usize>> {
    let Some(value) = raw.get(key) else {
        return Ok(None);
    };
    let parsed = value
        .parse::<i64>()
        .with_context(|| format!("GROMACS .mdp key '{key}' must be an integer"))?;
    Ok(usize::try_from(parsed).ok().filter(|steps| *steps > 0))
}

fn optional_f64(raw: &BTreeMap<String, String>, key: &str) -> Result<Option<f64>> {
    raw.get(key)
        .map(|value| {
            value
                .parse::<f64>()
                .with_context(|| format!("GROMACS .mdp key '{key}' must be a number"))
        })
        .transpose()
}

/// Parse a GROMACS dynamics parameter file and enforce the subset whose
/// semantics are needed by the GOTW compatibility profile.
pub fn parse(path: &Path) -> Result<ResolvedMdp> {
    let raw = read(path)?;

    let integrator = value(&raw, "integrator")?.to_ascii_lowercase();
    if integrator != "md" {
        bail!(
            "unsupported GOTW integrator '{integrator}'; GlySys compatibility requires leap-frog md"
        );
    }
    let timestep_ps = parse_f64(&raw, "dt")?;
    let steps = parse_usize(&raw, "nsteps")?;
    if !timestep_ps.is_finite() || timestep_ps <= 0. || steps == 0 {
        bail!("GROMACS dt and nsteps must be positive and finite");
    }
    let energy_output_interval_steps = optional_positive_usize(&raw, "nstenergy")?;
    let compressed_coordinate_interval_steps = optional_positive_usize(&raw, "nstxout-compressed")?;

    let constraints = value(&raw, "constraints")?.to_ascii_lowercase();
    if constraints != "h-bonds" {
        bail!(
            "unsupported constraints='{constraints}'; the compatibility profile requires h-bonds with SETTLE/LINCS validation"
        );
    }
    let cutoff_scheme = value(&raw, "cutoff-scheme")?.to_ascii_lowercase();
    if cutoff_scheme != "verlet" {
        bail!(
            "unsupported cutoff-scheme='{cutoff_scheme}'; the compatibility profile requires Verlet lists"
        );
    }
    let pbc = value(&raw, "pbc")?.to_ascii_lowercase();
    if pbc != "xyz" {
        bail!("unsupported pbc='{pbc}'; only orthorhombic xyz is currently supported");
    }
    let cutoff_nm = parse_f64(&raw, "rcoulomb")?;
    let rvdw_nm = parse_f64(&raw, "rvdw").unwrap_or(cutoff_nm);
    let rlist_nm = parse_f64(&raw, "rlist").unwrap_or(cutoff_nm);
    if !equal_f64(cutoff_nm, rvdw_nm) || !equal_f64(cutoff_nm, rlist_nm) {
        bail!("rcoulomb, rvdw, and rlist must match for the current shared cutoff implementation");
    }
    let cutoff_angstrom = cutoff_nm * 10.0;
    if !cutoff_angstrom.is_finite() || cutoff_angstrom <= 0. {
        bail!("GROMACS cutoff must be positive and finite");
    }

    let coulomb_type = value(&raw, "coulombtype")?.to_ascii_lowercase();
    if coulomb_type != "pme" {
        bail!("unsupported coulombtype='{coulomb_type}'; use the explicit PME path for GOTW");
    }
    // The equilibration files of the recipe leave both at the GROMACS
    // defaults: a plain cutoff whose potential is shifted to zero at the
    // cutoff. The shift changes reported energies by a constant per pair and
    // no force, so it is the same dynamics as `None`.
    let vdw_type = raw
        .get("vdwtype")
        .map_or_else(|| "cut-off".to_owned(), |v| v.to_ascii_lowercase());
    if vdw_type != "cut-off" && vdw_type != "cutoff" {
        bail!("unsupported vdwtype='{vdw_type}' for the GOTW compatibility profile");
    }
    let vdw_modifier = raw
        .get("vdw-modifier")
        .map_or_else(|| "potential-shift".to_owned(), |v| v.to_ascii_lowercase());
    if vdw_modifier != "none" && vdw_modifier != "potential-shift" {
        bail!(
            "unsupported vdw-modifier='{vdw_modifier}'; force switching would change the dynamics"
        );
    }
    let dispersion_correction = value(&raw, "dispcorr")?.to_ascii_lowercase();
    if dispersion_correction != "enerpres" {
        bail!("unsupported DispCorr='{dispersion_correction}'; the GOTW profile requires EnerPres");
    }

    let thermostat = value(&raw, "tcoupl")?.to_ascii_lowercase();
    if thermostat != "nose-hoover" {
        bail!("unsupported tcoupl='{thermostat}'; the GOTW profile requires Nose-Hoover");
    }
    let temperature_groups = parse_words(&raw, "tc-grps")?;
    let temperature_tau_ps = parse_list(&raw, "tau-t")?;
    let reference_temperature_k = parse_list(&raw, "ref-t")?;
    if temperature_groups.is_empty()
        || temperature_groups.len() != temperature_tau_ps.len()
        || temperature_groups.len() != reference_temperature_k.len()
    {
        bail!("tc-grps, tau-t, and ref-t must contain the same nonzero number of groups");
    }

    let pressure_coupling = value(&raw, "pcoupl")?.to_ascii_lowercase();
    let (
        pressure_coupling_type,
        pressure_tau_ps,
        reference_pressure_bar,
        compressibility_bar_inverse,
    ) = match pressure_coupling.as_str() {
        "no" => (String::new(), None, None, Vec::new()),
        "parrinello-rahman" => {
            let coupling_type = value(&raw, "pcoupltype")?.to_ascii_lowercase();
            if coupling_type != "isotropic" {
                bail!(
                    "unsupported pcoupltype='{coupling_type}'; only isotropic coupling is in the first GOTW profile"
                );
            }
            let compressibility: Vec<f64> = parse_list(&raw, "compressibility")?;
            if compressibility.is_empty()
                || compressibility.iter().any(|v| !v.is_finite() || *v <= 0.)
            {
                bail!("compressibility must contain positive finite values");
            }
            (
                coupling_type,
                Some(parse_f64(&raw, "tau-p")?),
                Some(parse_f64(&raw, "ref-p")?),
                compressibility,
            )
        }
        other => bail!(
            "unsupported pcoupl='{other}'; the GOTW profile uses Parrinello-Rahman, or no for constant volume"
        ),
    };
    let com_mode = raw
        .get("comm-mode")
        .map_or_else(|| "linear".to_owned(), |v| v.to_ascii_lowercase());
    let com_groups = if raw.contains_key("comm-grps") {
        parse_words(&raw, "comm-grps")?
    } else {
        Vec::new()
    };
    if com_mode != "linear" {
        bail!("unsupported comm-mode='{com_mode}'; the GOTW profile requires linear COM removal");
    }
    let temperature_coupling_interval_steps = optional_interval(&raw, "nsttcouple")?;
    let pressure_coupling_interval_steps = optional_interval(&raw, "nstpcouple")?;
    let com_removal_interval_steps = optional_interval(&raw, "nstcomm")?;
    let fourier_spacing_angstrom = optional_f64(&raw, "fourierspacing")?.map(|nm| nm * 10.0);
    let pme_order = optional_interval(&raw, "pme-order")?;
    let ewald_tolerance = optional_f64(&raw, "ewald-rtol")?;
    let mass_repartition_factor = match optional_f64(&raw, "mass-repartition-factor")? {
        Some(factor) if !factor.is_finite() || factor < 1. => {
            bail!("mass-repartition-factor must be at least 1, as GROMACS requires")
        }
        Some(factor) if factor > 1. => Some(factor),
        _ => None,
    };
    Ok(ResolvedMdp {
        source: path.display().to_string(),
        integrator,
        timestep_ps,
        steps,
        energy_output_interval_steps,
        compressed_coordinate_interval_steps,
        constraints,
        cutoff_scheme,
        cutoff_angstrom,
        coulomb_type,
        vdw_type,
        vdw_modifier,
        dispersion_correction,
        thermostat,
        temperature_groups,
        temperature_tau_ps,
        reference_temperature_k,
        pressure_coupling,
        pressure_coupling_type,
        pressure_tau_ps,
        reference_pressure_bar,
        compressibility_bar_inverse,
        pbc,
        com_mode,
        com_groups,
        temperature_coupling_interval_steps,
        pressure_coupling_interval_steps,
        com_removal_interval_steps,
        fourier_spacing_angstrom,
        pme_order,
        ewald_tolerance,
        mass_repartition_factor,
        raw,
    })
}

/// One protocol from the dynamics files of a recipe, in the order they run,
/// with an optional minimisation before them. The files may differ in length,
/// output cadence and pressure coupling (`no` for a constant-volume stage);
/// everything else has to agree, because GlySys keeps one model for a run.
pub fn recipe(
    stages: &[ResolvedMdp],
    minimization: Option<&Minimization>,
) -> Result<SimulationProtocol> {
    let Some(last) = stages.last() else {
        bail!("a recipe needs at least one dynamics .mdp file");
    };
    for stage in stages {
        let same = equal_f64(stage.timestep_ps, last.timestep_ps)
            && equal_f64(stage.cutoff_angstrom, last.cutoff_angstrom)
            && stage.temperature_groups == last.temperature_groups
            && stage.temperature_tau_ps == last.temperature_tau_ps
            && stage.reference_temperature_k == last.reference_temperature_k
            && stage.com_groups == last.com_groups
            && stage.com_removal_interval_steps == last.com_removal_interval_steps
            && stage.temperature_coupling_interval_steps
                == last.temperature_coupling_interval_steps
            && stage.fourier_spacing_angstrom == last.fourier_spacing_angstrom
            && stage.pme_order == last.pme_order
            && stage.ewald_tolerance == last.ewald_tolerance
            && stage.mass_repartition_factor == last.mass_repartition_factor;
        if !same {
            bail!(
                "{} and {} differ in time step, cutoff, PME, temperature-coupling or mass-repartitioning settings; one run keeps one model",
                stage.source,
                last.source
            );
        }
    }
    let coupled: Vec<&ResolvedMdp> = stages
        .iter()
        .filter(|stage| stage.pressure_coupling != "no")
        .collect();
    if let Some(first) = coupled.first() {
        for stage in &coupled {
            if stage.pressure_tau_ps != first.pressure_tau_ps
                || stage.reference_pressure_bar != first.reference_pressure_bar
                || stage.compressibility_bar_inverse != first.compressibility_bar_inverse
                || stage.pressure_coupling_interval_steps != first.pressure_coupling_interval_steps
            {
                bail!(
                    "{} and {} differ in pressure-coupling settings",
                    stage.source,
                    first.source
                );
            }
        }
    }
    let timestep_fs = last.timestep_ps * 1000.0;
    // 2 fs with h-bond constraints; up to 4 fs once the hydrogens carry
    // three times their mass (GROMACS: "a factor of 3 will usually enable a
    // time step of 4 fs"), from this file's mass-repartition-factor or from
    // a box prepared with `--hmr`. The engine checks the masses of the box
    // (`timestep_limit_fs`) and refuses 4 fs with light hydrogens.
    let limit_fs = glysys_dynamics::MAX_EXPLICIT_TIMESTEP_FS;
    if !timestep_fs.is_finite() || timestep_fs > limit_fs * (1. + 1e-9) {
        bail!("GOTW timestep {timestep_fs:.6} fs exceeds GlySys's validated {limit_fs} fs limit");
    }
    if timestep_fs > 2.0 * (1. + 1e-9)
        && last
            .mass_repartition_factor
            .is_some_and(|factor| factor < 3. - 1e-9)
    {
        bail!(
            "a {timestep_fs} fs time step needs mass-repartition-factor = 3 or more, not {}",
            last.mass_repartition_factor.unwrap_or(1.)
        );
    }
    let stage_list: Vec<SimulationStage> = stages
        .iter()
        .map(|stage| SimulationStage {
            id: Path::new(&stage.source)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("stage")
                .to_owned(),
            ensemble: if stage.pressure_coupling == "no" {
                Ensemble::Nvt
            } else {
                Ensemble::Npt
            },
            steps: stage.steps,
            barostat_adaptation: false,
        })
        .collect();
    let production_ensemble = stage_list[stage_list.len() - 1].ensemble;
    let protocol = SimulationProtocol {
        temperature_k: last.reference_temperature_k[0],
        timestep_fs,
        equilibration_steps: stages[..stages.len() - 1]
            .iter()
            .map(|stage| stage.steps)
            .sum(),
        production_steps: last.steps,
        save_every: last
            .compressed_coordinate_interval_steps
            .or(last.energy_output_interval_steps)
            .unwrap_or(1),
        minimization_iterations: minimization.map_or(0, |m| m.steps),
        solvent: SolventModel::Explicit,
        equilibration_ensemble: stage_list[0].ensemble,
        production_ensemble,
        pressure_bar: coupled
            .first()
            .and_then(|stage| stage.reference_pressure_bar)
            .unwrap_or(1.0),
        constraints: ConstraintModel::Settle,
        thermostat: Thermostat::NoseHoover,
        electrostatics: ElectrostaticsModel::Pme,
        pressure_coupling: if coupled.is_empty() {
            PressureCoupling::None
        } else {
            PressureCoupling::ParrinelloRahman
        },
        cutoff_angstrom: Some(last.cutoff_angstrom),
        dispersion_correction: true,
        thermostat_groups: last
            .temperature_groups
            .iter()
            .zip(last.temperature_tau_ps.iter())
            .zip(last.reference_temperature_k.iter())
            .map(
                |((name, tau_ps), reference_temperature_k)| ThermostatGroup {
                    name: name.clone(),
                    tau_ps: *tau_ps,
                    reference_temperature_k: *reference_temperature_k,
                },
            )
            .collect(),
        pressure_tau_ps: coupled.first().and_then(|stage| stage.pressure_tau_ps),
        pressure_compressibility_bar_inverse: coupled
            .first()
            .map(|stage| stage.compressibility_bar_inverse.clone())
            .unwrap_or_default(),
        com_mode: Some(last.com_mode.clone()),
        com_groups: last.com_groups.clone(),
        // GROMACS' intervals: the file's, or for `-1` (its default) the
        // ones grompp derives from the coupling times and the time step.
        temperature_coupling_interval: Some(
            last.temperature_coupling_interval_steps.unwrap_or_else(|| {
                let shortest_tau = last
                    .temperature_tau_ps
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                coupling::default_temperature_interval(shortest_tau, last.timestep_ps)
            }),
        ),
        pressure_coupling_interval: coupled.first().map(|stage| {
            stage.pressure_coupling_interval_steps.unwrap_or_else(|| {
                coupling::default_pressure_interval(
                    stage
                        .pressure_tau_ps
                        .unwrap_or(coupling::DEFAULT_PRESSURE_TAU_PS),
                    last.timestep_ps,
                )
            })
        }),
        com_removal_interval: last.com_removal_interval_steps,
        ewald_tolerance: last.ewald_tolerance,
        fourier_spacing_angstrom: last.fourier_spacing_angstrom,
        pme_order: last.pme_order,
        stages: Some(stage_list),
        // GROMACS repartitions every light atom with a bonded partner,
        // SETTLE waters included.
        mass_repartition_factor: last.mass_repartition_factor,
        mass_repartition_water: last.mass_repartition_factor.is_some(),
        ..SimulationProtocol::default()
    };
    protocol
        .validate()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(protocol)
}

impl ResolvedMdp {
    /// The protocol of this file run on its own.
    pub fn to_protocol(&self) -> Result<SimulationProtocol> {
        recipe(std::slice::from_ref(self), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn resolves_gotw_recipe_without_reinterpreting_units() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "integrator = md\ndt = 0.002\nnsteps = 250\nconstraints = h-bonds\ncutoff-scheme = Verlet\npbc = xyz\nrcoulomb = 0.9\nrvdw = 0.9\nrlist = 0.9\ncoulombtype = PME\nvdwtype = Cut-off\nvdw-modifier = None\nDispCorr = EnerPres\ntcoupl = Nose-Hoover\ntc-grps = WAT System_&_!WAT\ntau-t = 1 1\nref-t = 300 300\npcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau-p = 5\nref-p = 1\ncompressibility = 4.5e-5\ncomm-mode = linear\ncomm-grps = WAT System_&_!WAT").unwrap();
        let resolved = parse(file.path()).unwrap();
        assert!((resolved.cutoff_angstrom - 9.0).abs() < 1e-12);
        assert_eq!(resolved.steps, 250);
        let protocol = resolved.to_protocol().unwrap();
        assert_eq!(protocol.electrostatics, ElectrostaticsModel::Pme);
        assert_eq!(
            protocol.pressure_coupling,
            PressureCoupling::ParrinelloRahman
        );
        assert_eq!(protocol.thermostat, Thermostat::NoseHoover);
        assert_eq!(protocol.save_every, 1);
    }

    #[test]
    fn rejects_recipe_that_would_change_the_hamiltonian() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "integrator = md\ndt = 0.002\nnsteps = 2\nconstraints = h-bonds\ncutoff-scheme = Verlet\npbc = xyz\nrcoulomb = 0.9\nrvdw = 0.9\nrlist = 0.9\ncoulombtype = Cut-off\nvdwtype = Cut-off\nvdw-modifier = None\nDispCorr = EnerPres\ntcoupl = Nose-Hoover\ntc-grps = System\ntau-t = 1\nref-t = 300\npcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau-p = 5\nref-p = 1\ncompressibility = 4.5e-5\ncomm-mode = linear\ncomm-grps = System").unwrap();
        let error = parse(file.path()).unwrap_err().to_string();
        assert!(error.contains("coulombtype"), "{error}");
    }

    #[test]
    fn accepts_gromacs_underscore_aliases_used_by_gotw() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "integrator = md\ndt = 0.002\nnsteps = 2\nconstraints = h-bonds\ncutoff_scheme = Verlet\npbc = xyz\nrcoulomb = 0.9\nrvdw = 0.9\nrlist = 0.9\ncoulombtype = PME\nvdwtype = Cut-off\nvdw_modifier = None\nDispCorr = EnerPres\ntcoupl = Nose-Hoover\ntc-grps = WAT System_&_!WAT\ntau_t = 1 1\nref_t = 300 300\npcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau_p = 5\nref_p = 1\ncompressibility = 4.5e-5\ncomm_mode = linear\ncomm_grps = WAT System_&_!WAT").unwrap();
        let resolved = parse(file.path()).unwrap();
        assert_eq!(resolved.temperature_groups.len(), 2);
        assert_eq!(resolved.com_mode, "linear");
        assert_eq!(resolved.raw["tau-t"], "1 1");
    }

    const EQUILIBRATION: &str = "integrator = md\nnsteps = 125000\ndt = 0.002\nnstenergy = 500\ncontinuation = no\nconstraint_algorithm = LINCS\nconstraints = h-bonds\ncutoff-scheme = Verlet\nnstlist = 10\nrvdw = 0.9\nrlist = 0.9\nDispCorr = EnerPres\ncoulombtype = PME\nrcoulomb = 0.9\ntcoupl = Nose-Hoover\ntc-grps = WAT System_&_!WAT\ntau_t = 1.0 1.0\nref_t = 300 300\npbc = xyz\ngen_vel = yes\nnstcomm = 100\ncomm_mode = linear\ncomm_grps = WAT System_&_!WAT\n";
    const COUPLED: &str = "pcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau_p = 5.0\nref_p = 1.0\ncompressibility = 4.5e-5\n";

    fn mdp(directory: &Path, name: &str, text: &str) -> std::path::PathBuf {
        let path = directory.join(name);
        fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn the_four_files_of_a_gotw_run_become_one_staged_protocol() {
        let directory = tempfile::tempdir().unwrap();
        let minimisation = mdp(
            directory.path(),
            "minimisation.mdp",
            "integrator = steep\nemtol = 1000.0\nnsteps = 5000\ncoulombtype = PME\n",
        );
        let nvt = mdp(
            directory.path(),
            "equilibration_nvt.mdp",
            &format!("{EQUILIBRATION}pcoupl = no\n"),
        );
        let npt = mdp(
            directory.path(),
            "equilibration_npt.mdp",
            &format!("{}{COUPLED}", EQUILIBRATION.replace("125000", "250000")),
        );
        let production = mdp(
            directory.path(),
            "production.mdp",
            &format!(
                "{}{COUPLED}nstxout-compressed = 5000\nvdwtype = Cut-off\nvdw-modifier = None\n",
                EQUILIBRATION
                    .replace("125000", "250000000")
                    .replace("nstenergy = 500", "nstenergy = 5000")
            ),
        );
        assert!(is_minimization(&minimisation).unwrap());
        assert!(!is_minimization(&nvt).unwrap());
        let stages: Vec<ResolvedMdp> = [&nvt, &npt, &production]
            .into_iter()
            .map(|path| parse(path).unwrap())
            .collect();
        let protocol = recipe(&stages, Some(&parse_minimization(&minimisation).unwrap())).unwrap();
        let listed = protocol.execution_stages();
        assert_eq!(
            listed
                .iter()
                .map(|s| (s.id.as_str(), s.ensemble, s.steps))
                .collect::<Vec<_>>(),
            vec![
                ("equilibration_nvt", Ensemble::Nvt, 125_000),
                ("equilibration_npt", Ensemble::Npt, 250_000),
                ("production", Ensemble::Npt, 250_000_000),
            ]
        );
        assert_eq!(protocol.minimization_iterations, 5000);
        assert_eq!(protocol.save_every, 5000);
        assert_eq!(protocol.com_removal_interval, Some(100));
        assert_eq!(protocol.pressure_tau_ps, Some(5.0));
        assert_eq!(
            protocol.pressure_coupling,
            PressureCoupling::ParrinelloRahman
        );

        // a constant-volume recipe carries no barostat
        let alone = recipe(&stages[..1], None).unwrap();
        assert_eq!(alone.pressure_coupling, PressureCoupling::None);
        assert!(!alone.has_npt());

        // files that disagree on the model are refused
        let other = mdp(
            directory.path(),
            "other.mdp",
            &format!(
                "{}{COUPLED}",
                EQUILIBRATION
                    .replace("rvdw = 0.9\nrlist = 0.9", "rvdw = 1.0\nrlist = 1.0")
                    .replace("rcoulomb = 0.9", "rcoulomb = 1.0")
            ),
        );
        let mut mixed = stages.clone();
        mixed.push(parse(&other).unwrap());
        assert!(recipe(&mixed, None).is_err());
    }

    #[test]
    fn carries_gotw_output_cadence_into_protocol() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "integrator = md\ndt = 0.002\nnsteps = 5000\nnstenergy = 5000\nnstxout-compressed = 5000\nconstraints = h-bonds\ncutoff-scheme = Verlet\npbc = xyz\nrcoulomb = 0.9\nrvdw = 0.9\nrlist = 0.9\ncoulombtype = PME\nvdwtype = Cut-off\nvdw-modifier = None\nDispCorr = EnerPres\ntcoupl = Nose-Hoover\ntc-grps = System\ntau-t = 1\nref-t = 300\npcoupl = Parrinello-Rahman\npcoupltype = isotropic\ntau-p = 5\nref-p = 1\ncompressibility = 4.5e-5\ncomm-mode = linear\ncomm-grps = System").unwrap();
        let resolved = parse(file.path()).unwrap();
        assert_eq!(resolved.energy_output_interval_steps, Some(5000));
        assert_eq!(resolved.compressed_coordinate_interval_steps, Some(5000));
        assert_eq!(resolved.to_protocol().unwrap().save_every, 5000);
    }

    /// Without `nsttcouple`/`nstpcouple` (or with -1) the protocol carries
    /// the intervals grompp 2025.4 chooses (it used to leave them to the
    /// engine, which took 12 and 10 steps at 4 fs); a file's own values stay.
    #[test]
    fn coupling_intervals_are_the_ones_grompp_chooses() {
        let directory = tempfile::tempdir().unwrap();
        let intervals = |name: &str, text: String| {
            let protocol = parse(&mdp(directory.path(), name, &text))
                .unwrap()
                .to_protocol()
                .unwrap();
            (
                protocol.temperature_coupling_interval,
                protocol.pressure_coupling_interval,
            )
        };
        let npt = format!("{EQUILIBRATION}{COUPLED}");
        assert_eq!(intervals("2fs.mdp", npt.clone()), (Some(25), Some(10)));
        let four = npt.replace("dt = 0.002", "dt = 0.004");
        assert_eq!(intervals("4fs.mdp", four.clone()), (Some(10), Some(5)));
        assert_eq!(
            intervals(
                "unset.mdp",
                format!("{four}nsttcouple = -1\nnstpcouple = -1\n")
            ),
            (Some(10), Some(5))
        );
        assert_eq!(
            intervals(
                "set.mdp",
                format!("{four}nsttcouple = 12\nnstpcouple = 10\n")
            ),
            (Some(12), Some(10))
        );
        assert_eq!(
            intervals(
                "tau.mdp",
                npt.replace("tau_p = 5.0", "tau_p = 2.0")
                    .replace("tau_t = 1.0 1.0", "tau_t = 0.5 1.0")
            ),
            (Some(10), Some(5))
        );
        assert_eq!(
            intervals("nvt.mdp", format!("{EQUILIBRATION}pcoupl = no\n")),
            (Some(25), None)
        );
    }

    #[test]
    fn a_4_fs_recipe_with_mass_repartitioning_resolves_as_gromacs_writes_it() {
        let directory = tempfile::tempdir().unwrap();
        let four = |extra: &str| {
            format!(
                "{}{COUPLED}{extra}",
                EQUILIBRATION.replace("dt = 0.002", "dt = 0.004")
            )
        };
        let resolved = parse(&mdp(
            directory.path(),
            "hmr.mdp",
            &four("mass-repartition-factor = 3\n"),
        ))
        .unwrap();
        assert_eq!(resolved.mass_repartition_factor, Some(3.0));
        let protocol = resolved.to_protocol().unwrap();
        assert_eq!(protocol.timestep_fs, 4.0);
        assert_eq!(protocol.mass_repartition_factor, Some(3.0));
        // GROMACS repartitions the SETTLE waters too
        assert!(protocol.mass_repartition_water);

        // the underscore spelling, and factor 1 (GROMACS' default) is off
        let off = parse(&mdp(
            directory.path(),
            "off.mdp",
            &format!("{EQUILIBRATION}{COUPLED}mass_repartition_factor = 1\n"),
        ))
        .unwrap();
        assert_eq!(off.mass_repartition_factor, None);
        assert_eq!(off.to_protocol().unwrap().mass_repartition_factor, None);

        // 4 fs without the factor resolves: a box prepared with --hmr takes
        // it, and the engine refuses it for 1.008 Da hydrogens
        let prepared = parse(&mdp(directory.path(), "prepared.mdp", &four(""))).unwrap();
        let protocol = prepared.to_protocol().unwrap();
        assert_eq!(protocol.timestep_fs, 4.0);
        assert_eq!(protocol.mass_repartition_factor, None);

        // too small a factor for 4 fs, too long a step, a factor below 1
        let small = parse(&mdp(
            directory.path(),
            "small.mdp",
            &four("mass-repartition-factor = 2\n"),
        ))
        .unwrap();
        assert!(small.to_protocol().is_err());
        let long = parse(&mdp(
            directory.path(),
            "long.mdp",
            &format!(
                "{}{COUPLED}mass-repartition-factor = 3\n",
                EQUILIBRATION.replace("dt = 0.002", "dt = 0.005")
            ),
        ))
        .unwrap();
        assert!(long.to_protocol().is_err());
        assert!(
            parse(&mdp(
                directory.path(),
                "below.mdp",
                &four("mass-repartition-factor = 0.5\n"),
            ))
            .is_err()
        );

        // one run keeps one set of masses
        assert!(recipe(&[resolved, prepared], None).is_err());
    }
}
