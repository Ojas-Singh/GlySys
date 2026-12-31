//! Molecular dynamics: implicit-solvent Langevin plus explicit-water PBC.
//! Distances Å, time ps, energy kcal/mol.

// `!(x > limit)` is the integrators' test that also rejects NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod accumulators;
pub mod alchemical;
pub mod analysis;
pub mod coupling;
pub mod explicit;
pub mod hybrid;
pub mod minimization;
pub mod resident_rng;
pub mod session;
pub mod settle;
use glysys::{ParameterizedSystem, Vec3};
use glysys_energy::{EnergyEvaluator, EnergyOptions, Obc2Options};
use serde::{Deserialize, Serialize};
use settle::SettleWaters;
use sha2::{Digest, Sha256};
pub(crate) const KB: f64 = 0.00198720425864083;
pub const ACCEL: f64 = 418.4; // (kcal/mol/Å)/amu -> Å/ps²
/// Bar per kcal/mol/Å³, for pressure reporting from the virial.  The name is
/// deliberately explicit: this is **bar**, not kilobar.
pub const BAR_PER_KCAL_MOL_A3: f64 = 4184.0 * 1e25 / 6.02214076e23;
/// Compatibility alias for older in-tree parity probes.  New code should use
/// [`BAR_PER_KCAL_MOL_A3`].
#[allow(dead_code)]
pub(crate) const KBAR_PER_KCAL_MOL_A3: f64 = BAR_PER_KCAL_MOL_A3;
pub const MODEL_VERSION: &str = "obc2-baoab-v1";
pub const IMPLICIT_LF_MIDDLE_MODEL_VERSION: &str = "obc2-lf-middle-v1";
/// Explicit-water PBC model: TIP3P, cutoff plus reaction field, velocity
/// Verlet NVE / BAOAB NVT / Monte Carlo barostat NPT, SETTLE waters.
pub const EXPLICIT_MODEL_VERSION: &str = "tip3p-rf-md-v1";
/// Corrected constant-pressure model. The v1 model remains readable for
/// historical NVE/NVT checkpoints, while new NPT/dispersion runs use v2.
pub const EXPLICIT_NPT_MODEL_VERSION: &str = "tip3p-rf-md-npt-v2";
pub const EXPLICIT_LF_MIDDLE_MODEL_VERSION: &str = "tip3p-rf-lf-middle-v1";
/// Leap-frog with Nose–Hoover temperature coupling and, for NPT stages,
/// Parrinello–Rahman pressure coupling (the GROMACS `md` integrator).
pub const EXPLICIT_LEAPFROG_MODEL_VERSION: &str = "tip3p-leapfrog-nh-pr-v1";
/// Browser requests retain a bounded schedule so an untrusted page cannot
/// accidentally enqueue an effectively unending job. Native/HPC sessions
/// use the larger bound below and still rely on checkpoints and signals for
/// operational control.
pub const MAX_BROWSER_STEPS: usize = 10_000_000;
pub const MAX_NATIVE_STEPS: usize = 2_000_000_000;
/// Longest time step an explicit-solvent protocol may request. A system
/// takes it only with constrained bonds to hydrogen and repartitioned
/// hydrogen masses ([`explicit::timestep_limit_fs`]); implicit solvent stays
/// at [`MAX_IMPLICIT_TIMESTEP_FS`].
pub const MAX_EXPLICIT_TIMESTEP_FS: f64 = 4.0;
pub const MAX_IMPLICIT_TIMESTEP_FS: f64 = 2.0;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid simulation: {0}")]
    Invalid(String),
    #[error(transparent)]
    Energy(#[from] glysys_energy::EnergyError),
    #[error(transparent)]
    Optimization(#[from] glysys_opt::OptimizationError),
}
pub type Result<T> = std::result::Result<T, Error>;
/// Solvent treatment for a run. `implicit` is the original OBC2 path and
/// stays byte-for-byte compatible; `explicit` requires a solvated preparation
/// with a periodic box and runs the PBC engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SolventModel {
    #[default]
    Implicit,
    Explicit,
}

/// Ensemble per simulation segment. NVE exists so force, constraint, PBC,
/// and neighbor-list errors show up as energy drift instead of hiding behind
/// a thermostat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ensemble {
    Nve,
    #[default]
    Nvt,
    Npt,
}

/// A normalized execution segment. New browser requests use three explicit
/// stages; the legacy two-segment fields remain valid input adapters.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SimulationStage {
    pub id: String,
    pub ensemble: Ensemble,
    pub steps: usize,
    #[serde(default)]
    pub barostat_adaptation: bool,
}

/// Rigid-water treatment. `none` integrates flexible waters at small
/// timesteps; `settle` constrains O-H and H-H distances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConstraintModel {
    #[default]
    None,
    Settle,
    /// Constrain bonds between hydrogen and its bonded heavy atom.
    HBonds,
}

/// Langevin operator ordering. Missing values intentionally deserialize as
/// BAOAB so old protocols and checkpoints retain their original algorithm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LangevinDiscretization {
    #[default]
    Baoab,
    LfMiddle,
}

/// Velocity semantics are checkpoint data: legacy full-step velocities must
/// never be reinterpreted as OpenMM LF-middle centered velocities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VelocityConvention {
    #[default]
    LegacyFullStep,
    LfMiddleCentered,
    /// Leap-frog: the stored velocities belong to the half step before the
    /// stored positions.
    LeapfrogHalfStep,
}

impl VelocityConvention {
    pub fn for_protocol(protocol: &SimulationProtocol) -> Self {
        if protocol.uses_leapfrog() {
            return Self::LeapfrogHalfStep;
        }
        match protocol.langevin_discretization {
            LangevinDiscretization::Baoab => Self::LegacyFullStep,
            LangevinDiscretization::LfMiddle => Self::LfMiddleCentered,
        }
    }
}

/// Electrostatics model selected by a simulation protocol.  Reaction field is
/// the validated browser/native model today.  PME is represented explicitly so
/// an imported GROMACS recipe cannot be mistaken for reaction field while the
/// reciprocal-space implementation is being completed behind the same engine
/// session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ElectrostaticsModel {
    #[default]
    ReactionField,
    Pme,
}

/// Pressure-coupling algorithm.  The legacy Monte Carlo barostat remains the
/// default for old JSON protocols; Parrinello–Rahman is an explicit model
/// choice and is rejected by drivers until its constrained stress path is
/// validated against the GOTW reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PressureCoupling {
    #[default]
    MonteCarlo,
    None,
    ParrinelloRahman,
}

/// Thermostat for explicit NVT/NPT segments. Langevin matches OpenMM's
/// LangevinMiddle ordering for parity runs; v-rescale enforces the target
/// temperature exactly and is the production default with constraints.
/// SETTLE carries the position-constraint impulse into the half-step
/// velocity, and the closed-form RATTLE projection is applied after kicks.
/// Nose–Hoover selects the leap-frog integrator of [`coupling`], with one
/// thermostat per temperature group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Thermostat {
    Langevin,
    #[default]
    VRescale,
    NoseHoover,
}

/// One temperature-coupling group of a Nose–Hoover protocol. `name` selects
/// the atoms (see [`coupling::CouplingPlan`]): the waters, everything else,
/// or the whole system.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ThermostatGroup {
    pub name: String,
    pub tau_ps: f64,
    pub reference_temperature_k: f64,
}

fn default_pressure_bar() -> f64 {
    1.0
}

fn default_barostat_interval() -> usize {
    25
}

fn default_pressure_estimator() -> String {
    "atomic-virial".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
pub struct SimulationProtocol {
    pub temperature_k: f64,
    pub timestep_fs: f64,
    pub friction_per_ps: f64,
    /// Langevin operator splitting. Legacy protocol JSON without this field
    /// keeps the original BAOAB implementation.
    #[serde(default)]
    pub langevin_discretization: LangevinDiscretization,
    pub equilibration_steps: usize,
    pub production_steps: usize,
    pub save_every: usize,
    pub minimization_iterations: usize,
    #[serde(with = "u64_string")]
    pub seed: u64,
    /// Solvent treatment. Defaults to the original implicit behavior.
    pub solvent: SolventModel,
    /// Ensemble for the equilibration and production segments.
    pub equilibration_ensemble: Ensemble,
    pub production_ensemble: Ensemble,
    /// Target pressure for NPT segments, in bar.
    #[serde(default = "default_pressure_bar")]
    pub pressure_bar: f64,
    /// Water constraints for explicit runs.
    pub constraints: ConstraintModel,
    /// Thermostat for explicit NVT/NPT segments.
    pub thermostat: Thermostat,
    /// Electrostatics selected for explicit periodic simulations.
    #[serde(default)]
    pub electrostatics: ElectrostaticsModel,
    /// Pressure coupling selected for NPT segments. Old protocols deserialize
    /// as the validated Monte Carlo barostat.
    #[serde(default)]
    pub pressure_coupling: PressureCoupling,
    /// Nonbonded cutoff in angstrom for explicit runs (9-10 recommended).
    pub cutoff_angstrom: Option<f64>,
    /// Reaction-field solvent dielectric for explicit runs.
    pub rf_dielectric: Option<f64>,
    /// Monte Carlo barostat attempt interval in steps.
    #[serde(default = "default_barostat_interval")]
    pub barostat_interval: usize,
    /// Harmonic solute restraint strength in kcal/mol/A^2 (0 disables).
    #[serde(default)]
    pub restraint_force: f64,
    /// Enable OpenMM-compatible homogeneous long-range LJ correction. Old
    /// protocols omit this field and retain truncated-LJ behavior.
    #[serde(default)]
    pub dispersion_correction: bool,
    /// Optional normalized stage list. When absent, the legacy equilibration
    /// and production fields define two stages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages: Option<Vec<SimulationStage>>,
    /// Temperature-coupling groups from an imported native recipe. Empty
    /// means that the legacy single-temperature setting is in use.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thermostat_groups: Vec<ThermostatGroup>,
    /// Nose–Hoover/Parrinello–Rahman coupling time, in ps, when supplied by a
    /// native recipe. It remains metadata until its driver is validated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_tau_ps: Option<f64>,
    /// Isotropic compressibility in bar^-1, retained per coupling group.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pressure_compressibility_bar_inverse: Vec<f64>,
    /// Center-of-mass removal mode from a native recipe (for example
    /// `linear`). Empty means no imported COM policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub com_mode: Option<String>,
    /// Center-of-mass groups from a native recipe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub com_groups: Vec<String>,
    /// Steps between Nose–Hoover updates (GROMACS `nsttcouple`). Absent
    /// means GROMACS' default (`nsttcouple = -1`): 100 steps, or the largest
    /// divisor of 100 that leaves 20 steps per coupling time (25 steps for
    /// τ_T = 1 ps at 2 fs, 10 at 4 fs); see
    /// [`coupling::default_temperature_interval`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_coupling_interval: Option<usize>,
    /// Steps between Parrinello–Rahman updates (GROMACS `nstpcouple`).
    /// Absent means GROMACS' default (`nstpcouple = -1`): 100 steps, or the
    /// largest divisor of 100 that leaves 200 steps per coupling time (10
    /// steps for τ_p = 5 ps at 2 fs, 5 at 4 fs); see
    /// [`coupling::default_pressure_interval`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_coupling_interval: Option<usize>,
    /// Steps between removals of center-of-mass motion (GROMACS `nstcomm`).
    /// Absent means 100 for the leap-frog integrator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub com_removal_interval: Option<usize>,
    /// Relative strength of the direct-space Ewald term at the cutoff
    /// (GROMACS `ewald-rtol`, default 1e-5). PME only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ewald_tolerance: Option<f64>,
    /// Largest PME grid spacing in angstrom (GROMACS `fourierspacing`,
    /// default 1.2). PME only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fourier_spacing_angstrom: Option<f64>,
    /// PME B-spline order (GROMACS `pme-order`, default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pme_order: Option<usize>,
    /// PME mesh points per axis (GROMACS `fourier-nx`, `-ny`, `-nz`); takes
    /// the place of the grid spacing. Both engines transform sizes with no
    /// prime factor above 7; the GPU engine takes 8 to 256 points per axis
    /// and rounds any other size up to the next one it takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pme_grid: Option<[usize; 3]>,
    /// Hydrogen mass repartitioning for this run (GROMACS
    /// `mass-repartition-factor`): every hydrogen carries this multiple of
    /// 1.008 Da, taken from the heavy atom it is bonded to, as
    /// `glysys::ParameterizedSystem::repartition_hydrogen_masses` does at
    /// preparation. Absent keeps the masses of the prepared system; 1
    /// restores the standard masses. Sessions apply it with
    /// [`apply_mass_repartitioning`], and the drivers refuse a system whose
    /// masses differ from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_repartition_factor: Option<f64>,
    /// Repartition the water hydrogens too, as GROMACS does; otherwise water
    /// keeps the masses of the prepared system.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mass_repartition_water: bool,
}
impl Default for SimulationProtocol {
    fn default() -> Self {
        Self {
            temperature_k: 300.,
            timestep_fs: 0.5,
            friction_per_ps: 1.,
            langevin_discretization: LangevinDiscretization::Baoab,
            equilibration_steps: 2000,
            production_steps: 18000,
            save_every: 100,
            minimization_iterations: 500,
            seed: 0,
            solvent: SolventModel::Implicit,
            equilibration_ensemble: Ensemble::Nvt,
            production_ensemble: Ensemble::Nvt,
            pressure_bar: 1.0,
            constraints: ConstraintModel::None,
            thermostat: Thermostat::VRescale,
            electrostatics: ElectrostaticsModel::ReactionField,
            pressure_coupling: PressureCoupling::MonteCarlo,
            cutoff_angstrom: None,
            rf_dielectric: None,
            barostat_interval: 25,
            restraint_force: 0.0,
            dispersion_correction: false,
            stages: None,
            thermostat_groups: Vec::new(),
            pressure_tau_ps: None,
            pressure_compressibility_bar_inverse: Vec::new(),
            com_mode: None,
            com_groups: Vec::new(),
            temperature_coupling_interval: None,
            pressure_coupling_interval: None,
            com_removal_interval: None,
            ewald_tolerance: None,
            fourier_spacing_angstrom: None,
            pme_order: None,
            pme_grid: None,
            mass_repartition_factor: None,
            mass_repartition_water: false,
        }
    }
}

impl SimulationProtocol {
    /// True for the leap-frog integrator with Nose–Hoover coupling, whose
    /// velocities live on half steps.
    pub fn uses_leapfrog(&self) -> bool {
        self.solvent == SolventModel::Explicit && self.thermostat == Thermostat::NoseHoover
    }

    /// Whether hydrogen mass repartitioning asked for at run time takes the
    /// water too when the caller does not say: GROMACS' rule (water too) for
    /// the leap-frog Nose-Hoover integrator above 2 fs, ParmEd's (water left
    /// alone) otherwise. That integrator holds the kinetic energy of
    /// half-step velocities at the target, and at 4 fs that energy overstates
    /// the librations of water whose hydrogens keep 1.008 Da: on a glycan box
    /// such water translated 1.5 K cold and the box was 0.1% denser than at
    /// 2 fs, and repartitioning the water removed both. Preparation
    /// (`prepare --hmr`) keeps ParmEd's rule, which the Langevin integrators
    /// and other engines expect of an Amber file.
    pub fn repartitions_water_by_default(&self) -> bool {
        self.uses_leapfrog() && self.timestep_fs > 2.0 * (1. + 1e-9)
    }

    /// Ask for hydrogen mass repartitioning at run time (`glysys-md run
    /// --hmr`): every hydrogen carries `factor` x 1.008 Da. `water` says
    /// whether the water hydrogens are repartitioned too; `None` follows
    /// [`Self::repartitions_water_by_default`] for this protocol's
    /// integrator and time step, so set the time step first.
    pub fn set_mass_repartitioning(&mut self, factor: f64, water: Option<bool>) {
        self.mass_repartition_factor = Some(factor);
        self.mass_repartition_water = water.unwrap_or_else(|| self.repartitions_water_by_default());
    }

    /// Return the execution stages without mutating the compatibility fields.
    pub fn execution_stages(&self) -> Vec<SimulationStage> {
        self.stages.clone().unwrap_or_else(|| {
            let mut stages = Vec::with_capacity(2);
            if self.equilibration_steps > 0 {
                stages.push(SimulationStage {
                    id: "equilibration".into(),
                    ensemble: self.equilibration_ensemble,
                    steps: self.equilibration_steps,
                    barostat_adaptation: self.equilibration_ensemble == Ensemble::Npt,
                });
            }
            stages.push(SimulationStage {
                id: "production".into(),
                ensemble: self.production_ensemble,
                steps: self.production_steps,
                barostat_adaptation: false,
            });
            stages
        })
    }

    pub fn total_steps(&self) -> usize {
        self.execution_stages()
            .iter()
            .map(|stage| stage.steps)
            .sum()
    }

    /// `(stage index, id, ensemble, adaptation enabled, local step)` for a
    /// global committed step. The final stage is returned at the endpoint.
    pub fn stage_info(&self, step: usize) -> (usize, String, Ensemble, bool, usize) {
        let stages = self.execution_stages();
        let mut start = 0usize;
        for (index, stage) in stages.iter().enumerate() {
            let end = start.saturating_add(stage.steps);
            if step < end || (step == end && index + 1 == stages.len()) {
                return (
                    index,
                    stage.id.clone(),
                    stage.ensemble,
                    stage.barostat_adaptation,
                    step.saturating_sub(start).min(stage.steps),
                );
            }
            start = end;
        }
        let index = stages.len().saturating_sub(1);
        let stage = &stages[index];
        (
            index,
            stage.id.clone(),
            stage.ensemble,
            stage.barostat_adaptation,
            stage.steps,
        )
    }

    pub fn has_npt(&self) -> bool {
        self.execution_stages()
            .iter()
            .any(|stage| stage.ensemble == Ensemble::Npt)
    }

    /// True when a committed step is the end of one stage (including the
    /// final stage).  Stage-boundary frames are retained even when they do
    /// not coincide with the regular `save_every` cadence.
    pub fn is_stage_boundary(&self, step: usize) -> bool {
        let mut offset = 0usize;
        for stage in self.execution_stages() {
            offset = offset.saturating_add(stage.steps);
            if step == offset {
                return true;
            }
        }
        false
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimulationState {
    pub schema_version: u32,
    pub model_version: String,
    /// Explicit checkpoint metadata for the velocity representation.
    #[serde(default)]
    pub velocity_convention: VelocityConvention,
    /// Number of independent kinetic degrees of freedom used for reporting.
    /// Zero means a legacy checkpoint whose old unconstrained convention is
    /// reconstructed from its atom count.
    #[serde(default)]
    pub degrees_of_freedom: usize,
    pub system_fingerprint: String,
    pub protocol: SimulationProtocol,
    pub step: usize,
    pub coordinates: Vec<Vec3>,
    pub reference_coordinates: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub gradient: Vec<Vec3>,
    pub potential_energy: f64,
    #[serde(with = "u64_string")]
    pub rng_state: u64,
    /// Optional per-atom thermostat stream shared by CPU fallback and GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_rng: Option<resident_rng::ResidentThermostatRng>,
    pub integrator_phase: String,
    /// Periodic box in angstrom; zeros for the nonperiodic implicit path.
    #[serde(default)]
    pub box_angstrom: [f64; 3],
    /// `sum(r_unwrapped . F)` in kcal/mol; feeds pressure reporting.
    #[serde(default)]
    pub virial_kcal_mol: f64,
    /// Instantaneous pressure in bar.  `pressure_estimator` identifies
    /// whether this is the molecular finite-difference probe or the cheaper
    /// atomic pair-virial diagnostic.
    #[serde(default)]
    pub pressure_bar: f64,
    #[serde(default = "default_pressure_estimator")]
    pub pressure_estimator: String,
    /// Independent Monte Carlo barostat stream; thermostat noise keeps the
    /// main `rng_state` reproducible across barostat schedule changes.
    #[serde(default)]
    pub barostat_rng: u64,
    /// Absolute volume proposal width in Å³. Zero means no NPT stage.
    #[serde(default)]
    pub barostat_volume_width: f64,
    #[serde(default)]
    pub barostat_attempts: u64,
    #[serde(default)]
    pub barostat_accepts: u64,
    #[serde(default)]
    pub barostat_window_attempts: u32,
    #[serde(default)]
    pub barostat_window_accepts: u32,
    #[serde(default)]
    pub barostat_step_counter: usize,
    #[serde(default)]
    pub barostat_frozen: bool,
    /// On-the-fly water occupancy grid over production frames, if enabled.
    #[serde(default)]
    pub water_occupancy: Option<accumulators::WaterOccupancy>,
    /// Thermostat and barostat variables of the leap-frog integrator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling: Option<coupling::CouplingState>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryFrame {
    pub step: usize,
    pub time_ps: f64,
    pub segment: String,
    pub potential_energy: f64,
    pub kinetic_energy: f64,
    pub temperature_k: f64,
    pub coordinates: Vec<Vec3>,
    /// Periodic box at this frame; zeros for implicit runs.
    #[serde(default)]
    pub box_angstrom: [f64; 3],
    /// Instantaneous pressure in bar; zero for non-NPT segments.
    #[serde(default)]
    pub pressure_bar: f64,
    #[serde(default = "default_pressure_estimator")]
    pub pressure_estimator: String,
    /// System density in g/mL; zero for implicit runs.
    #[serde(default)]
    pub density_g_ml: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryChunk {
    pub first_step: usize,
    pub last_step: usize,
    pub frames: Vec<TrajectoryFrame>,
}
mod u64_string {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(
        value: &u64,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_string())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<u64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Value {
            Text(String),
            Number(u64),
        }
        match Value::deserialize(deserializer)? {
            Value::Text(s) => s.parse().map_err(serde::de::Error::custom),
            Value::Number(n) => Ok(n),
        }
    }
}
pub(crate) fn invalid(s: impl Into<String>) -> Error {
    Error::Invalid(s.into())
}

/// Give `system` the hydrogen masses the protocol asks for
/// ([`SimulationProtocol::mass_repartition_factor`]). Without a factor the
/// system is left as prepared. Repeating it changes nothing.
pub fn apply_mass_repartitioning(
    system: &mut ParameterizedSystem,
    protocol: &SimulationProtocol,
) -> Result<()> {
    if let Some(factor) = protocol.mass_repartition_factor {
        system
            .repartition_hydrogen_masses(factor, protocol.mass_repartition_water)
            .map_err(|error| invalid(error.to_string()))?;
    }
    Ok(())
}

/// Refuse a system whose masses are not the ones the protocol's hydrogen
/// mass repartitioning gives: a driver built on such a system would
/// integrate other masses than its checkpoint and reports say.
pub(crate) fn check_mass_repartitioning(
    system: &ParameterizedSystem,
    protocol: &SimulationProtocol,
) -> Result<()> {
    let Some(factor) = protocol.mass_repartition_factor else {
        return Ok(());
    };
    let expected = system
        .repartitioned_masses(factor, protocol.mass_repartition_water)
        .map_err(|error| invalid(error.to_string()))?;
    let matches = system
        .atoms()
        .iter()
        .zip(&expected)
        .all(|(atom, mass)| (atom.mass() - mass).abs() <= 1e-9 * mass.max(1.));
    if !matches {
        return Err(invalid(format!(
            "the protocol repartitions hydrogen masses (factor {factor}) but the system's masses are not repartitioned; apply glysys_dynamics::apply_mass_repartitioning first"
        )));
    }
    Ok(())
}

pub(crate) fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    ((x >> 11) as f64 + 0.5) / 9007199254740992.
}

pub(crate) fn normal(state: &mut u64) -> f64 {
    (-2. * uniform(state).ln()).sqrt() * (std::f64::consts::TAU * uniform(state)).cos()
}
fn add(a: Vec3, b: Vec3) -> Vec3 {
    Vec3 {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
    }
}
fn scale(a: Vec3, s: f64) -> Vec3 {
    Vec3 {
        x: a.x * s,
        y: a.y * s,
        z: a.z * s,
    }
}
fn norm2(a: Vec3) -> f64 {
    a.x * a.x + a.y * a.y + a.z * a.z
}
fn finite(a: &Vec3) -> bool {
    a.x.is_finite() && a.y.is_finite() && a.z.is_finite()
}
/// Advance the same RNG stream as CPU BAOAB, packing independent normal triples.
pub fn normal_noise(state: &mut u64, count: usize) -> Vec<[f32; 4]> {
    (0..count)
        .map(|_| {
            [
                normal(state) as f32,
                normal(state) as f32,
                normal(state) as f32,
                0.,
            ]
        })
        .collect()
}
fn random_velocity(state: &mut u64, s: f64) -> Vec3 {
    Vec3 {
        x: normal(state) * s,
        y: normal(state) * s,
        z: normal(state) * s,
    }
}
fn fingerprint(system: &ParameterizedSystem) -> String {
    format!(
        "{:x}",
        Sha256::digest(format!("{MODEL_VERSION}:{system:?}").as_bytes())
    )
}
pub fn implicit_model_version(protocol: &SimulationProtocol) -> &'static str {
    match protocol.langevin_discretization {
        LangevinDiscretization::Baoab => MODEL_VERSION,
        LangevinDiscretization::LfMiddle => IMPLICIT_LF_MIDDLE_MODEL_VERSION,
    }
}
impl SimulationProtocol {
    /// Validate a simulation request for native/HPC use. Native runs may
    /// represent hundreds of nanoseconds, so this uses the larger operational
    /// limit while preserving every physical setting check.
    pub fn validate(&self) -> Result<()> {
        self.validate_for_native()
    }

    /// Explicit spelling for adapters that want to document that the larger
    /// native schedule bound is intentional.
    pub fn validate_for_native(&self) -> Result<()> {
        self.validate_with_limit(MAX_NATIVE_STEPS)
    }

    /// Validate an untrusted browser request. The browser adapter must call
    /// this before constructing a session so a page cannot enqueue an
    /// accidental multi-hundred-nanosecond job.
    pub fn validate_for_browser(&self) -> Result<()> {
        self.validate_with_limit(MAX_BROWSER_STEPS)
    }

    fn validate_with_limit(&self, max_steps: usize) -> Result<()> {
        let legacy_schedule_valid = self.stages.is_some()
            || (self.production_steps > 0
                && self
                    .equilibration_steps
                    .checked_add(self.production_steps)
                    .is_some_and(|s| s <= max_steps));
        let longest_timestep_fs = match self.solvent {
            SolventModel::Explicit => MAX_EXPLICIT_TIMESTEP_FS,
            SolventModel::Implicit => MAX_IMPLICIT_TIMESTEP_FS,
        };
        if !self.timestep_fs.is_finite()
            || self.timestep_fs <= 0.
            || self.timestep_fs > longest_timestep_fs
        {
            return Err(invalid(format!(
                "timestep {} fs is outside (0, {longest_timestep_fs}] fs for {:?} solvent; explicit runs above 2 fs need constrained hydrogen bonds and repartitioned hydrogen masses",
                self.timestep_fs, self.solvent
            )));
        }
        if self
            .mass_repartition_factor
            .is_some_and(|factor| !factor.is_finite() || factor < 1.)
            || (self.mass_repartition_water && self.mass_repartition_factor.is_none())
        {
            return Err(invalid(
                "massRepartitionFactor must be finite and at least 1, and massRepartitionWater needs it",
            ));
        }
        if !self.temperature_k.is_finite()
            || self.temperature_k <= 0.
            || !self.friction_per_ps.is_finite()
            || self.friction_per_ps < 0.
            || self.save_every == 0
            || !legacy_schedule_valid
            || !self.pressure_bar.is_finite()
            || self.pressure_bar < 0.
            || self.barostat_interval == 0
            || !self.restraint_force.is_finite()
            || self.restraint_force < 0.
            || self
                .cutoff_angstrom
                .is_some_and(|c| !c.is_finite() || c <= 0.)
            || self.rf_dielectric.is_some_and(|d| !d.is_finite() || d < 1.)
            || self.thermostat_groups.iter().any(|group| {
                group.name.trim().is_empty()
                    || !group.tau_ps.is_finite()
                    || group.tau_ps <= 0.
                    || !group.reference_temperature_k.is_finite()
                    || group.reference_temperature_k <= 0.
            })
            || self
                .pressure_tau_ps
                .is_some_and(|tau| !tau.is_finite() || tau <= 0.)
            || self
                .pressure_compressibility_bar_inverse
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.)
            || self
                .com_mode
                .as_ref()
                .is_some_and(|mode| mode.trim().is_empty())
            || self.com_groups.iter().any(|group| group.trim().is_empty())
        {
            return Err(invalid(
                "positive temperature, finite friction/pressure/restraints and bounded step counts required",
            ));
        }
        let stages = self.execution_stages();
        if stages.is_empty()
            || stages.iter().any(|stage| {
                stage.id.trim().is_empty()
                    || stage.steps == 0
                    || stage.steps > max_steps
                    || (stage.ensemble == Ensemble::Npt && self.pressure_bar <= 0.)
            })
            || stages
                .iter()
                .map(|stage| stage.steps)
                .try_fold(0usize, usize::checked_add)
                .is_none_or(|total| total > max_steps)
            || {
                let mut ids = std::collections::BTreeSet::new();
                stages.iter().any(|stage| !ids.insert(stage.id.as_str()))
            }
        {
            return Err(invalid(
                "stages need unique nonempty ids, positive bounded steps, and positive NPT pressure",
            ));
        }
        if self.has_npt() && self.friction_per_ps <= 0. {
            return Err(invalid("NPT stages require nonzero Langevin friction"));
        }
        if self.solvent != SolventModel::Explicit
            && (self.electrostatics != ElectrostaticsModel::ReactionField
                || self.pressure_coupling != PressureCoupling::MonteCarlo)
        {
            return Err(invalid(
                "PME and explicit pressure-coupling choices require solvent=explicit",
            ));
        }
        if self.pressure_coupling == PressureCoupling::None && self.has_npt() {
            return Err(invalid("NPT stages require a pressure-coupling algorithm"));
        }
        if self.pressure_coupling == PressureCoupling::ParrinelloRahman && !self.has_npt() {
            return Err(invalid("Parrinello-Rahman is only valid for an NPT stage"));
        }
        if self.thermostat == Thermostat::NoseHoover {
            if self.solvent != SolventModel::Explicit {
                return Err(invalid("Nose-Hoover requires solvent=explicit"));
            }
            if self.constraints != ConstraintModel::Settle {
                return Err(invalid("Nose-Hoover requires constraints=settle"));
            }
            if self.has_npt() && self.pressure_coupling != PressureCoupling::ParrinelloRahman {
                return Err(invalid(
                    "Nose-Hoover NPT stages use pressureCoupling=parrinello-rahman",
                ));
            }
        } else if self.pressure_coupling == PressureCoupling::ParrinelloRahman {
            return Err(invalid(
                "Parrinello-Rahman requires thermostat=nose-hoover (the leap-frog integrator)",
            ));
        }
        if [
            self.temperature_coupling_interval,
            self.pressure_coupling_interval,
            self.com_removal_interval,
        ]
        .contains(&Some(0))
        {
            return Err(invalid("coupling intervals must be positive"));
        }
        if self
            .ewald_tolerance
            .is_some_and(|t| !t.is_finite() || t <= 0. || t >= 1.)
            || self
                .fourier_spacing_angstrom
                .is_some_and(|s| !s.is_finite() || s <= 0.)
            || self
                .pme_order
                .is_some_and(|order| !(4..=6).contains(&order))
        {
            return Err(invalid(
                "PME needs 0 < ewaldTolerance < 1, a positive grid spacing and order 4 to 6",
            ));
        }
        if self.thermostat != Thermostat::NoseHoover
            && self.langevin_discretization == LangevinDiscretization::LfMiddle
        {
            // Explicit solvent takes NPT stages with the Monte Carlo barostat
            // (OpenMM's LangevinMiddleIntegrator + MonteCarloBarostat): the
            // barostat moves molecule centroids between steps and leaves the
            // velocities alone. NVE stages and implicit NPT are not offered.
            let npt_allowed = self.solvent == SolventModel::Explicit
                && self.pressure_coupling == PressureCoupling::MonteCarlo;
            if self.execution_stages().iter().any(|stage| {
                stage.ensemble == Ensemble::Nve || (stage.ensemble == Ensemble::Npt && !npt_allowed)
            }) {
                return Err(invalid(
                    "LF-middle runs NVT stages, and explicit-solvent NPT stages with the Monte Carlo barostat",
                ));
            }
            let expected_constraint = match self.solvent {
                SolventModel::Explicit => ConstraintModel::Settle,
                SolventModel::Implicit => ConstraintModel::HBonds,
            };
            if self.constraints != expected_constraint {
                return Err(invalid(format!(
                    "LF-middle requires constraints={:?} for {:?} solvent",
                    expected_constraint, self.solvent
                )));
            }
            if self.thermostat != Thermostat::Langevin {
                return Err(invalid("LF-middle requires the Langevin thermostat"));
            }
        } else if self.constraints == ConstraintModel::HBonds
            && (self.solvent != SolventModel::Implicit
                || self.langevin_discretization != LangevinDiscretization::LfMiddle)
        {
            return Err(invalid(
                "h-bonds constraints require implicit LF-middle; use settle for explicit water",
            ));
        }
        Ok(())
    }
}
/// Transactional BAOAB: an error leaves the committed state and RNG untouched.
pub fn step_with<F>(state: &mut SimulationState, masses: &[f64], mut evaluate: F) -> Result<()>
where
    F: FnMut(&[Vec3]) -> Result<(f64, Vec<Vec3>)>,
{
    state.protocol.validate()?;
    if state.protocol.langevin_discretization != LangevinDiscretization::Baoab {
        return Err(invalid(
            "step_with implements legacy BAOAB only; use the matching LF-middle driver",
        ));
    }
    if masses.len() != state.coordinates.len()
        || state.velocities.len() != masses.len()
        || state.gradient.len() != masses.len()
        || masses.iter().any(|m| !m.is_finite() || *m <= 0.)
    {
        return Err(invalid("invalid masses or state dimensions"));
    }
    if let Some(rng) = &state.resident_rng {
        rng.validate(masses.len())?;
    }
    let mut next = state.clone();
    let dt = next.protocol.timestep_fs * 0.001;
    let decay = (-next.protocol.friction_per_ps * dt).exp();
    for (i, mass) in masses.iter().enumerate() {
        next.velocities[i] = add(
            next.velocities[i],
            scale(next.gradient[i], -0.5 * dt * ACCEL / mass),
        );
        next.coordinates[i] = add(next.coordinates[i], scale(next.velocities[i], 0.5 * dt));
        let sigma = ((1. - decay * decay) * KB * next.protocol.temperature_k * ACCEL / mass).sqrt();
        next.velocities[i] = add(
            scale(next.velocities[i], decay),
            if let Some(rng) = &mut next.resident_rng {
                scale(rng.normal3(i), sigma)
            } else {
                random_velocity(&mut next.rng_state, sigma)
            },
        );
        next.coordinates[i] = add(next.coordinates[i], scale(next.velocities[i], 0.5 * dt));
    }
    let (energy, gradient) = evaluate(&next.coordinates)?;
    if !energy.is_finite() || gradient.len() != masses.len() || gradient.iter().any(|g| !finite(g))
    {
        return Err(invalid(
            "nonfinite energy or gradient; previous checkpoint retained",
        ));
    }
    for (i, mass) in masses.iter().enumerate() {
        next.velocities[i] = add(
            next.velocities[i],
            scale(gradient[i], -0.5 * dt * ACCEL / mass),
        );
        let displacement = add(next.coordinates[i], scale(state.coordinates[i], -1.));
        if !finite(&next.coordinates[i]) || !finite(&next.velocities[i]) || norm2(displacement) > 1.
        {
            return Err(invalid(
                "unstable integration (>1 Å per step); previous checkpoint retained",
            ));
        }
    }
    next.gradient = gradient;
    next.potential_energy = energy;
    next.step += 1;
    *state = next;
    Ok(())
}

/// Transactional constrained OpenMM-style LF-middle NVT step. `evaluate`
/// returns the potential and force gradient at the supplied coordinates.
pub fn step_lf_middle_with<F>(
    state: &mut SimulationState,
    masses: &[f64],
    constraints: Option<&SettleWaters>,
    mut evaluate: F,
) -> Result<()>
where
    F: FnMut(&[Vec3]) -> Result<(f64, Vec<Vec3>)>,
{
    step_lf_middle_impl(state, masses, constraints, None, |coordinates| {
        evaluate(coordinates).map(|(energy, gradient)| (Some(energy), gradient))
    })
}

fn step_lf_middle_forces_with<F>(
    state: &mut SimulationState,
    masses: &[f64],
    constraints: Option<&SettleWaters>,
    mut evaluate_gradient: F,
) -> Result<()>
where
    F: FnMut(&[Vec3]) -> Result<Vec<Vec3>>,
{
    step_lf_middle_impl(state, masses, constraints, None, |coordinates| {
        evaluate_gradient(coordinates).map(|gradient| (None, gradient))
    })
}

#[cfg(test)]
fn step_lf_middle_with_supplied_noise<F>(
    state: &mut SimulationState,
    masses: &[f64],
    constraints: Option<&SettleWaters>,
    standard_normal_noise: &[Vec3],
    mut evaluate: F,
) -> Result<()>
where
    F: FnMut(&[Vec3]) -> Result<(f64, Vec<Vec3>)>,
{
    step_lf_middle_impl(
        state,
        masses,
        constraints,
        Some(standard_normal_noise),
        |coordinates| evaluate(coordinates).map(|(energy, gradient)| (Some(energy), gradient)),
    )
}

fn step_lf_middle_impl<F>(
    state: &mut SimulationState,
    masses: &[f64],
    constraints: Option<&SettleWaters>,
    supplied_noise: Option<&[Vec3]>,
    mut evaluate: F,
) -> Result<()>
where
    F: FnMut(&[Vec3]) -> Result<(Option<f64>, Vec<Vec3>)>,
{
    state.protocol.validate()?;
    if state.protocol.langevin_discretization != LangevinDiscretization::LfMiddle
        || masses.len() != state.coordinates.len()
        || state.velocities.len() != masses.len()
        || state.gradient.len() != masses.len()
        || masses.iter().any(|m| !m.is_finite() || *m <= 0.)
        || supplied_noise.is_some_and(|noise| noise.len() != masses.len())
        || state.velocity_convention != VelocityConvention::LfMiddleCentered
    {
        return Err(invalid(
            "invalid LF-middle protocol, velocity convention, or state dimensions",
        ));
    }
    if let Some(rng) = &state.resident_rng {
        rng.validate(masses.len())?;
    }
    let mut next = state.clone();
    let dt = next.protocol.timestep_fs * 0.001;
    let decay = (-next.protocol.friction_per_ps * dt).exp();
    let old_coordinates = next.coordinates.clone();

    // Full kick, then velocity projection on the old constraint manifold.
    for (i, mass) in masses.iter().enumerate() {
        next.velocities[i] = add(
            next.velocities[i],
            scale(next.gradient[i], -dt * ACCEL / mass),
        );
    }
    if let Some(constraints) = constraints {
        constraints.constrain_velocities(&old_coordinates, &mut next.velocities)?;
    }

    // LF-middle's two half drifts bracket the exact OU update.
    for i in 0..next.coordinates.len() {
        next.coordinates[i] = add(next.coordinates[i], scale(next.velocities[i], 0.5 * dt));
    }
    for (i, mass) in masses.iter().enumerate() {
        let sigma = ((1. - decay * decay) * KB * next.protocol.temperature_k * ACCEL / mass).sqrt();
        let noise = if let Some(supplied_noise) = supplied_noise {
            scale(supplied_noise[i], sigma)
        } else if let Some(rng) = &mut next.resident_rng {
            scale(rng.normal3(i), sigma)
        } else {
            random_velocity(&mut next.rng_state, sigma)
        };
        next.velocities[i] = add(scale(next.velocities[i], decay), noise);
        next.coordinates[i] = add(next.coordinates[i], scale(next.velocities[i], 0.5 * dt));
    }

    let trial_coordinates = next.coordinates.clone();
    if let Some(constraints) = constraints {
        constraints.settle_positions(
            &old_coordinates,
            &trial_coordinates,
            &mut next.coordinates,
            masses,
        )?;
        constraints.shake_solute_positions_from_old(&old_coordinates, &mut next.coordinates)?;
        #[allow(clippy::needless_range_loop)] // three arrays indexed by atom
        for i in 0..next.velocities.len() {
            next.velocities[i] = add(
                next.velocities[i],
                scale(
                    add(next.coordinates[i], scale(trial_coordinates[i], -1.)),
                    1. / dt,
                ),
            );
        }
    }

    let (energy, gradient) = evaluate(&next.coordinates)?;
    if energy.is_some_and(|value| !value.is_finite())
        || gradient.len() != masses.len()
        || gradient.iter().any(|g| !finite(g))
    {
        return Err(invalid(
            "nonfinite energy or gradient; previous checkpoint retained",
        ));
    }
    #[allow(clippy::needless_range_loop)] // three arrays indexed by atom
    for i in 0..masses.len() {
        let displacement = add(next.coordinates[i], scale(old_coordinates[i], -1.));
        if !finite(&next.coordinates[i]) || !finite(&next.velocities[i]) || norm2(displacement) > 1.
        {
            return Err(invalid(
                "unstable LF-middle integration (>1 Å per step); previous checkpoint retained",
            ));
        }
    }
    next.gradient = gradient;
    if let Some(energy) = energy {
        next.potential_energy = energy;
    }
    next.step += 1;
    *state = next;
    Ok(())
}

fn implicit_hydrogen_bonds(system: &ParameterizedSystem) -> Vec<(usize, usize, f64)> {
    system
        .bonds()
        .iter()
        .filter_map(|bond| {
            let [a, b] = bond.atoms();
            (system.atoms()[a].element() == 1 || system.atoms()[b].element() == 1).then_some((
                a,
                b,
                bond.length(),
            ))
        })
        .collect()
}

fn implicit_constraints(
    system: &ParameterizedSystem,
    protocol: &SimulationProtocol,
    masses: &[f64],
) -> Result<Option<SettleWaters>> {
    if protocol.langevin_discretization != LangevinDiscretization::LfMiddle {
        return Ok(None);
    }
    let topology = SettleWaters::from_equilibrium(
        Vec::new(),
        Vec::new(),
        implicit_hydrogen_bonds(system),
        masses,
        system.atom_count(),
    )?;
    Ok(Some(topology))
}

/// The f32 implicit engine unless `GLYSYS_CPU_REFERENCE_PAIRS` requests the
/// f64 reference forces (validation runs).
fn implicit_engine(
    evaluator: &EnergyEvaluator<'_>,
) -> Result<Option<glysys_energy::implicit_cluster::ImplicitPairEngine>> {
    #[cfg(not(target_arch = "wasm32"))]
    if std::env::var_os("GLYSYS_CPU_REFERENCE_PAIRS").is_some() {
        return Ok(None);
    }
    Ok(evaluator.implicit_pair_engine()?)
}

pub struct CpuSimulation<'a> {
    evaluator: EnergyEvaluator<'a>,
    /// Single-precision nonbonded/OBC2 forces for integration steps whose
    /// energies are not observed; `None` keeps the f64 evaluator.
    implicit_engine: Option<glysys_energy::implicit_cluster::ImplicitPairEngine>,
    masses: Vec<f64>,
    constraints: Option<SettleWaters>,
    degrees_of_freedom: usize,
    pub state: SimulationState,
}
impl<'a> CpuSimulation<'a> {
    pub fn into_owned(self) -> CpuSimulation<'static> {
        CpuSimulation {
            evaluator: self.evaluator.into_owned(),
            implicit_engine: self.implicit_engine,
            masses: self.masses,
            constraints: self.constraints,
            degrees_of_freedom: self.degrees_of_freedom,
            state: self.state,
        }
    }

    pub fn new(system: &'a ParameterizedSystem, protocol: SimulationProtocol) -> Result<Self> {
        Self::new_with_progress(system, protocol, |_, _, _, _, _| {})
    }

    /// Construct the implicit-solvent driver with the same progress contract
    /// as the explicit path.  This keeps the browser status useful for the
    /// default OBC2 workflow while preserving the compatibility constructor.
    pub fn new_with_progress<F>(
        system: &'a ParameterizedSystem,
        protocol: SimulationProtocol,
        progress: F,
    ) -> Result<Self>
    where
        F: FnMut(&str, usize, usize, f64, f64),
    {
        Self::construct(system, protocol, None, progress)
    }
    /// Finalize the same physical state after an external evaluator has
    /// completed the shared preparation minimizer. Constraint initialization
    /// and thermal velocities remain identical to the synchronous constructor.
    pub fn from_minimized(
        system: &'a ParameterizedSystem,
        protocol: SimulationProtocol,
        coordinates: Vec<Vec3>,
    ) -> Result<Self> {
        Self::construct(system, protocol, Some(coordinates), |_, _, _, _, _| {})
    }
    fn construct<F>(
        system: &'a ParameterizedSystem,
        protocol: SimulationProtocol,
        minimized: Option<Vec<Vec3>>,
        mut progress: F,
    ) -> Result<Self>
    where
        F: FnMut(&str, usize, usize, f64, f64),
    {
        protocol.validate()?;
        if let Some(reason) = system.export_only_reason() {
            return Err(invalid(reason));
        }
        check_mass_repartitioning(system, &protocol)?;
        if system.atoms().is_empty()
            || system
                .atoms()
                .iter()
                .any(|a| !a.mass().is_finite() || a.mass() <= 0.)
        {
            return Err(invalid("finite positive masses required"));
        }
        if system.atoms().iter().any(|a| {
            matches!(
                system.residues()[a.residue_index()].name(),
                "HOH" | "WAT" | "TIP3"
            )
        }) {
            return Err(invalid(
                "initial dynamics supports implicit solvent, without explicit waters",
            ));
        }
        let evaluator = EnergyEvaluator::new(
            system,
            EnergyOptions {
                obc2: Some(Obc2Options::default()),
                ..Default::default()
            },
        )?;
        progress("parameterize", 1, 1, 0., 0.);
        let masses: Vec<_> = system.atoms().iter().map(|a| a.mass()).collect();
        let constraints = implicit_constraints(system, &protocol, &masses)?;
        let externally_minimized = minimized.is_some();
        let mut coordinates = minimized.unwrap_or_else(|| system.coordinates());
        if coordinates.len() != system.atom_count()
            || coordinates
                .iter()
                .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
        {
            return Err(invalid("invalid minimized coordinates"));
        }
        if protocol.minimization_iterations > 0 && !externally_minimized {
            let flat: Vec<_> = coordinates.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
            let mut optimizer = minimization::PreparationMinimizer::new(
                &flat,
                protocol.minimization_iterations,
                false,
            )?;
            while let Some(p) = optimizer.request() {
                let coords: Vec<_> = p
                    .chunks_exact(3)
                    .map(|p| Vec3 {
                        x: p[0],
                        y: p[1],
                        z: p[2],
                    })
                    .collect();
                let energy = evaluator.energy_and_gradient(&coords)?;
                let value = energy.total();
                let gradient = energy
                    .gradients
                    .unwrap()
                    .iter()
                    .flat_map(|p| [p.x, p.y, p.z])
                    .collect();
                let submitted = optimizer.submit(value, gradient)?;
                for event in submitted {
                    progress(
                        event.stage,
                        event.completed,
                        event.total,
                        event.energy,
                        event.max_gradient,
                    );
                }
            }
            let outcome = optimizer
                .outcome()
                .ok_or_else(|| invalid("L-BFGS stopped without a completed optimization state"))?;
            coordinates = outcome
                .chunks_exact(3)
                .map(|p| Vec3 {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                })
                .collect();
        }
        if let Some(constraints) = &constraints {
            constraints.shake_solute_positions(&mut coordinates)?;
        }
        let e = evaluator.energy_and_gradient(&coordinates)?;
        let potential_energy = e.total();
        let mut rng = protocol.seed;
        let mut velocities: Vec<_> = masses
            .iter()
            .map(|m| random_velocity(&mut rng, (KB * protocol.temperature_k * ACCEL / m).sqrt()))
            .collect();
        if let Some(constraints) = &constraints {
            constraints.constrain_velocities(&coordinates, &mut velocities)?;
        }
        let degrees_of_freedom = (3 * system.atom_count())
            .saturating_sub(
                constraints
                    .as_ref()
                    .map_or(0, SettleWaters::constraint_count),
            )
            .max(1);
        let resident_rng = Some(resident_rng::ResidentThermostatRng::seeded(
            protocol.seed,
            masses.len(),
        ));
        let state = SimulationState {
            schema_version: 1,
            model_version: implicit_model_version(&protocol).into(),
            velocity_convention: VelocityConvention::for_protocol(&protocol),
            degrees_of_freedom,
            system_fingerprint: fingerprint(system),
            protocol,
            step: 0,
            reference_coordinates: coordinates.clone(),
            coordinates,
            velocities,
            gradient: e.gradients.unwrap(),
            potential_energy,
            rng_state: rng,
            resident_rng,
            integrator_phase: "ready".into(),
            box_angstrom: [0., 0., 0.],
            virial_kcal_mol: 0.,
            pressure_bar: 0.,
            pressure_estimator: default_pressure_estimator(),
            barostat_rng: 0,
            barostat_volume_width: 0.,
            barostat_attempts: 0,
            barostat_accepts: 0,
            barostat_window_attempts: 0,
            barostat_window_accepts: 0,
            barostat_step_counter: 0,
            barostat_frozen: false,
            water_occupancy: None,
            coupling: None,
        };
        let implicit_engine = implicit_engine(&evaluator)?;
        Ok(Self {
            evaluator,
            implicit_engine,
            masses,
            constraints,
            degrees_of_freedom,
            state,
        })
    }
    pub fn restore(system: &'a ParameterizedSystem, state: SimulationState) -> Result<Self> {
        state.protocol.validate()?;
        check_mass_repartitioning(system, &state.protocol)?;
        if let Some(rng) = &state.resident_rng {
            rng.validate(system.atom_count())?;
        }
        if state.schema_version != 1
            || state.model_version != implicit_model_version(&state.protocol)
            || state.velocity_convention != VelocityConvention::for_protocol(&state.protocol)
            || state.system_fingerprint != fingerprint(system)
            || state.integrator_phase != "ready"
            || state
                .coordinates
                .iter()
                .chain(&state.velocities)
                .chain(&state.gradient)
                .any(|v| !finite(v))
            || !state.potential_energy.is_finite()
            || state.reference_coordinates.len() != system.atom_count()
            || state.reference_coordinates.iter().any(|v| !finite(v))
            || state.coordinates.len() != system.atom_count()
            || state.velocities.len() != system.atom_count()
            || state.gradient.len() != system.atom_count()
            || state.step > state.protocol.total_steps()
        {
            return Err(invalid("incompatible or invalid simulation checkpoint"));
        }
        let evaluator = EnergyEvaluator::new(
            system,
            EnergyOptions {
                obc2: Some(Obc2Options::default()),
                ..Default::default()
            },
        )?;
        let masses: Vec<_> = system.atoms().iter().map(|a| a.mass()).collect();
        let constraints = implicit_constraints(system, &state.protocol, &masses)?;
        let degrees_of_freedom = (3 * system.atom_count())
            .saturating_sub(
                constraints
                    .as_ref()
                    .map_or(0, SettleWaters::constraint_count),
            )
            .max(1);
        if state.degrees_of_freedom != 0 && state.degrees_of_freedom != degrees_of_freedom {
            return Err(invalid(
                "checkpoint constraint degrees of freedom do not match topology",
            ));
        }
        let reference = evaluator.energy_and_gradient(&state.coordinates)?;
        // Checkpoints written by the resident GPU path carry single-precision
        // forces: individual atoms differ from the f64 reference by ~1e-3
        // kcal/mol/A (bond stretches on f32 positions), as with OpenMM mixed
        // precision. Bound each atom loosely and the whole-system normalized
        // RMS tightly; a chemistry mismatch fails both by orders of magnitude.
        let (mut error2, mut reference2, mut outlier) = (0.0, 0.0, false);
        for (a, b) in reference
            .gradients
            .as_ref()
            .unwrap()
            .iter()
            .zip(&state.gradient)
        {
            let delta = norm2(add(*a, scale(*b, -1.)));
            let magnitude = norm2(*a);
            error2 += delta;
            reference2 += magnitude;
            outlier |= delta.sqrt() > 1e-2 + 1e-3 * magnitude.sqrt();
        }
        if (reference.total() - state.potential_energy).abs()
            > 1e-3 + 1e-4 * reference.total().abs()
            || outlier
            || error2 > 1e-6 * reference2.max(1e-30)
        {
            return Err(invalid("checkpoint forces do not match prepared chemistry"));
        }
        let implicit_engine = implicit_engine(&evaluator)?;
        Ok(Self {
            evaluator,
            implicit_engine,
            masses,
            constraints,
            degrees_of_freedom,
            state,
        })
    }
    pub fn advance(&mut self, steps: usize) -> Result<TrajectoryChunk> {
        let first_step = self.state.step;
        let end = (self.state.step + steps.min(100)).min(self.state.protocol.total_steps());
        let mut frames = Vec::new();
        while self.state.step < end {
            if self.state.protocol.langevin_discretization == LangevinDiscretization::LfMiddle {
                let next_step = self.state.step + 1;
                let need_energy = next_step == end
                    || next_step.is_multiple_of(self.state.protocol.save_every)
                    || self.state.protocol.is_stage_boundary(next_step)
                    || next_step == self.state.protocol.total_steps();
                if need_energy {
                    step_lf_middle_with(
                        &mut self.state,
                        &self.masses,
                        self.constraints.as_ref(),
                        |coordinates| {
                            let result = self.evaluator.energy_and_gradient(coordinates)?;
                            Ok((result.total(), result.gradients.unwrap()))
                        },
                    )?;
                } else {
                    step_lf_middle_forces_with(
                        &mut self.state,
                        &self.masses,
                        self.constraints.as_ref(),
                        |coordinates| match &self.implicit_engine {
                            Some(engine) => {
                                let mut gradient = self.evaluator.bonded_gradient(coordinates)?;
                                engine.gradient_into(coordinates, &mut gradient)?;
                                Ok(gradient)
                            }
                            None => Ok(self.evaluator.gradient_parallel(coordinates)?),
                        },
                    )?;
                }
            } else {
                let evaluate = |p: &[Vec3]| {
                    let e = self.evaluator.energy_and_gradient(p)?;
                    Ok((e.total(), e.gradients.unwrap()))
                };
                step_with(&mut self.state, &self.masses, evaluate)?;
            }
            if self
                .state
                .step
                .is_multiple_of(self.state.protocol.save_every)
                || self.state.protocol.is_stage_boundary(self.state.step)
                || self.state.step == self.state.protocol.total_steps()
            {
                frames.push(self.frame());
            }
        }
        Ok(TrajectoryChunk {
            first_step,
            last_step: self.state.step,
            frames,
        })
    }
    /// Kinetic energy behind the reported temperature, kcal/mol: for a state
    /// a BAOAB step produced, that of the velocities of the middle of the
    /// step (see [`middle_kinetic_energy`]), otherwise that of the stored
    /// velocities.
    pub fn reported_kinetic_energy(&self) -> f64 {
        middle_kinetic_energy(&self.state, &self.masses)
            .unwrap_or_else(|| frame_from_state(&self.state, &self.masses).kinetic_energy)
    }
    pub fn frame(&self) -> TrajectoryFrame {
        let mut frame = frame_from_state(&self.state, &self.masses);
        if let Some(kinetic) = middle_kinetic_energy(&self.state, &self.masses) {
            frame.temperature_k *= kinetic / frame.kinetic_energy.max(f64::MIN_POSITIVE);
            frame.kinetic_energy = kinetic;
        }
        frame
    }
}

/// Kinetic energy of the velocities of the middle of the implicit-solvent
/// BAOAB step that produced `state`, kcal/mol: its closing half kick undone,
/// `v + Δt/2 · ∇U/m`. The stored velocities follow that kick; for a harmonic
/// mode of angular frequency ω their mean kinetic energy is low by the factor
/// 1 - (ω Δt/2)², while the mid-step velocities, after the thermostat,
/// sample the target temperature, as the explicit engine reports them
/// (`ExplicitSimulation::reported_kinetic_energy`). `None` for a state
/// another integrator, an NVE stage or the initial draw produced. The
/// implicit BAOAB step is unconstrained, so no projection is needed.
pub fn middle_kinetic_energy(state: &SimulationState, masses: &[f64]) -> Option<f64> {
    let step = state.step;
    if step == 0
        || state.velocity_convention != VelocityConvention::LegacyFullStep
        || state.protocol.solvent != SolventModel::Implicit
        || state.protocol.constraints != ConstraintModel::None
        || state.protocol.stage_info(step - 1).2 == Ensemble::Nve
        || state.gradient.len() != masses.len()
        || state.velocities.len() != masses.len()
    {
        return None;
    }
    let half_dt = 0.5 * state.protocol.timestep_fs * 0.001;
    Some(
        masses
            .iter()
            .zip(&state.velocities)
            .zip(&state.gradient)
            .map(|((mass, velocity), gradient)| {
                let middle = add(*velocity, scale(*gradient, half_dt * ACCEL / mass));
                mass * norm2(middle) / (2. * ACCEL)
            })
            .sum(),
    )
}
pub fn frame_from_state(state: &SimulationState, masses: &[f64]) -> TrajectoryFrame {
    let kinetic_energy = masses
        .iter()
        .zip(&state.velocities)
        .map(|(m, v)| m * norm2(*v) / (2. * ACCEL))
        .sum::<f64>();
    TrajectoryFrame {
        step: state.step,
        time_ps: state.step as f64 * state.protocol.timestep_fs * 0.001,
        segment: state.protocol.stage_info(state.step).1,
        potential_energy: state.potential_energy,
        kinetic_energy,
        temperature_k: 2. * kinetic_energy
            / (if state.degrees_of_freedom == 0 {
                3 * masses.len()
            } else {
                state.degrees_of_freedom
            } as f64
                * KB),
        coordinates: state.coordinates.clone(),
        box_angstrom: state.box_angstrom,
        pressure_bar: state.pressure_bar,
        pressure_estimator: state.pressure_estimator.clone(),
        density_g_ml: 0.,
    }
}

/// Materialize a periodic trajectory frame in the primary box while keeping
/// each covalent molecule intact.  Simulation coordinates remain unwrapped so
/// bonded terms and constraint solvers never see an artificial box split; this
/// conversion is only for viewers, exports, and frame-level analysis.
pub fn frame_from_state_wrapped(
    state: &SimulationState,
    masses: &[f64],
    molecules: &[Vec<usize>],
) -> TrajectoryFrame {
    let mut frame = frame_from_state(state, masses);
    if state
        .box_angstrom
        .iter()
        .all(|length| length.is_finite() && *length > 0.0)
        && let Ok(box_vectors) = glysys_energy::pbc::BoxVectors::new(
            state.box_angstrom[0],
            state.box_angstrom[1],
            state.box_angstrom[2],
        )
    {
        frame.coordinates = box_vectors.wrap_molecules(&frame.coordinates, molecules);
    }
    frame
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_protocol_json_defaults_new_capability_metadata() {
        let protocol: SimulationProtocol = serde_json::from_str("{}").unwrap();
        assert_eq!(
            protocol.langevin_discretization,
            LangevinDiscretization::Baoab
        );
        assert_eq!(protocol.electrostatics, ElectrostaticsModel::ReactionField);
        assert_eq!(protocol.pressure_coupling, PressureCoupling::MonteCarlo);
        assert!(protocol.thermostat_groups.is_empty());
        assert!(protocol.pressure_tau_ps.is_none());
        assert!(protocol.com_mode.is_none());
        protocol.validate().unwrap();
    }

    #[test]
    fn lf_middle_protocol_is_explicit_and_hbond_label_is_stable() {
        let encoded = serde_json::to_string(&ConstraintModel::HBonds).unwrap();
        assert_eq!(encoded, "\"h-bonds\"");
        let mut protocol = SimulationProtocol {
            solvent: SolventModel::Implicit,
            constraints: ConstraintModel::HBonds,
            thermostat: Thermostat::Langevin,
            langevin_discretization: LangevinDiscretization::LfMiddle,
            timestep_fs: 2.0,
            ..Default::default()
        };
        protocol.validate().unwrap();
        protocol.production_ensemble = Ensemble::Nve;
        assert!(protocol.validate().is_err());
    }

    #[test]
    fn checked_in_lf_middle_qualification_protocols_validate() {
        let explicit: SimulationProtocol = serde_json::from_str(include_str!(
            "../../../benchmarks/dynamics/1crn-explicit-lf-middle-2fs-qualification.json"
        ))
        .unwrap();
        let implicit: SimulationProtocol = serde_json::from_str(include_str!(
            "../../../benchmarks/dynamics/1crn-implicit-lf-middle-2fs-qualification.json"
        ))
        .unwrap();
        explicit.validate().unwrap();
        implicit.validate().unwrap();
        assert_eq!(explicit.total_steps(), 154_000);
        assert_eq!(implicit.total_steps(), 154_000);
    }

    #[test]
    fn lf_middle_checkpoint_velocity_convention_is_not_legacy() {
        let mut state = toy();
        state.protocol.constraints = ConstraintModel::HBonds;
        state.protocol.thermostat = Thermostat::Langevin;
        state.protocol.langevin_discretization = LangevinDiscretization::LfMiddle;
        state.protocol.timestep_fs = 2.0;
        state.velocity_convention = VelocityConvention::LfMiddleCentered;
        state.model_version = IMPLICIT_LF_MIDDLE_MODEL_VERSION.into();
        let json = serde_json::to_string(&state).unwrap();
        let decoded: SimulationState = serde_json::from_str(&json).unwrap();
        assert_eq!(
            decoded.velocity_convention,
            VelocityConvention::LfMiddleCentered
        );
        let mut legacy = state;
        legacy.velocity_convention = VelocityConvention::LegacyFullStep;
        assert!(
            step_lf_middle_with(&mut legacy, &[12.], None, |_| {
                Ok((
                    0.,
                    vec![Vec3 {
                        x: 0.,
                        y: 0.,
                        z: 0.,
                    }],
                ))
            })
            .is_err()
        );
    }

    #[test]
    fn supplied_noise_lf_middle_matches_the_declared_operator_order() {
        let mut state = toy();
        state.protocol.constraints = ConstraintModel::HBonds;
        state.protocol.thermostat = Thermostat::Langevin;
        state.protocol.langevin_discretization = LangevinDiscretization::LfMiddle;
        state.protocol.timestep_fs = 2.0;
        state.protocol.friction_per_ps = 1.0;
        state.velocity_convention = VelocityConvention::LfMiddleCentered;
        state.model_version = IMPLICIT_LF_MIDDLE_MODEL_VERSION.into();
        state.coordinates[0] = Vec3 {
            x: 2.0,
            y: -1.0,
            z: 0.5,
        };
        state.velocities[0] = Vec3 {
            x: 0.2,
            y: -0.1,
            z: 0.05,
        };
        state.gradient[0] = Vec3 {
            x: 0.4,
            y: -0.2,
            z: 0.1,
        };

        let dt: f64 = 0.002;
        let mass = 12.0;
        let decay = (-dt).exp();
        let sigma =
            ((1.0 - decay * decay) * KB * state.protocol.temperature_k * ACCEL / mass).sqrt();
        let standard_noise = [Vec3 {
            x: 0.5,
            y: -1.0,
            z: 0.25,
        }];
        let kicked = add(
            state.velocities[0],
            scale(state.gradient[0], -dt * ACCEL / mass),
        );
        let thermostatted = add(scale(kicked, decay), scale(standard_noise[0], sigma));
        let expected_position = add(
            state.coordinates[0],
            scale(add(kicked, thermostatted), 0.5 * dt),
        );

        step_lf_middle_with_supplied_noise(&mut state, &[mass], None, &standard_noise, |_| {
            Ok((
                1.0,
                vec![Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                }],
            ))
        })
        .unwrap();
        assert_eq!(state.step, 1);
        assert!((state.coordinates[0].x - expected_position.x).abs() < 1e-12);
        assert!((state.coordinates[0].y - expected_position.y).abs() < 1e-12);
        assert!((state.coordinates[0].z - expected_position.z).abs() < 1e-12);
        assert!((state.velocities[0].x - thermostatted.x).abs() < 1e-12);
        assert!((state.velocities[0].y - thermostatted.y).abs() < 1e-12);
        assert!((state.velocities[0].z - thermostatted.z).abs() < 1e-12);
        assert_eq!(
            state.rng_state, 0,
            "supplied noise must not consume RNG state"
        );
    }

    #[test]
    fn constrained_lf_middle_thermostat_preserves_solute_temperature() {
        let masses = [12.0, 1.008, 1.008, 1.008];
        let coordinates = vec![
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
                x: -1.0 / 3.0,
                y: 2.0_f64.sqrt() / 3.0,
                z: 0.0,
            },
            Vec3 {
                x: -1.0 / 3.0,
                y: -2.0_f64.sqrt() / 3.0,
                z: (2.0 / 3.0_f64).sqrt(),
            },
        ];
        let bonds = [(0, 1), (0, 2), (0, 3)];
        let constraints =
            SettleWaters::with_solute_bonds(vec![], bonds.to_vec(), &coordinates, &masses).unwrap();
        let mut state = toy();
        state.model_version = IMPLICIT_LF_MIDDLE_MODEL_VERSION.into();
        state.velocity_convention = VelocityConvention::LfMiddleCentered;
        state.protocol.solvent = SolventModel::Implicit;
        state.protocol.constraints = ConstraintModel::HBonds;
        state.protocol.thermostat = Thermostat::Langevin;
        state.protocol.langevin_discretization = LangevinDiscretization::LfMiddle;
        state.protocol.timestep_fs = 2.0;
        state.protocol.temperature_k = 300.0;
        state.protocol.friction_per_ps = 1.0;
        state.coordinates = coordinates.clone();
        state.reference_coordinates = coordinates;
        state.velocities = vec![
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0
            };
            masses.len()
        ];
        state.gradient = state.velocities.clone();
        state.degrees_of_freedom = 3 * masses.len() - bonds.len();
        state.resident_rng = Some(resident_rng::ResidentThermostatRng::seeded(
            20260925,
            masses.len(),
        ));

        let mut temperature_sum = 0.0;
        let mut samples = 0usize;
        for step in 0..200_000 {
            step_lf_middle_forces_with(&mut state, &masses, Some(&constraints), |_| {
                Ok(vec![
                    Vec3 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0
                    };
                    masses.len()
                ])
            })
            .unwrap();
            if step >= 10_000 {
                let kinetic = explicit::kinetic_energy(&masses, &state.velocities);
                temperature_sum += explicit::kinetic_temperature(kinetic, state.degrees_of_freedom);
                samples += 1;
            }
        }
        let mean_temperature = temperature_sum / samples as f64;
        assert!(
            (275.0..=325.0).contains(&mean_temperature),
            "constrained solute thermostat mean {mean_temperature:.2} K is outside the broad 300 K sampling bound"
        );
    }

    #[test]
    fn solute_velocity_projection_alone_samples_target_temperature() {
        let masses = [12.0, 1.008, 1.008, 1.008];
        let coordinates = vec![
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
                x: -1.0 / 3.0,
                y: 2.0_f64.sqrt() / 3.0,
                z: 0.0,
            },
            Vec3 {
                x: -1.0 / 3.0,
                y: -2.0_f64.sqrt() / 3.0,
                z: (2.0 / 3.0_f64).sqrt(),
            },
        ];
        let constraints = SettleWaters::with_solute_bonds(
            vec![],
            vec![(0, 1), (0, 2), (0, 3)],
            &coordinates,
            &masses,
        )
        .unwrap();
        let mut velocities = vec![
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0
            };
            masses.len()
        ];
        let mut rng = resident_rng::ResidentThermostatRng::seeded(20260925, masses.len());
        let dt = 0.002_f64;
        let decay = (-dt).exp();
        let mut sum = 0.0;
        let mut samples = 0usize;
        for step in 0..200_000 {
            for (i, mass) in masses.iter().enumerate() {
                let sigma = ((1.0 - decay * decay) * KB * 300.0 * ACCEL / mass).sqrt();
                let noise = rng.normal3(i);
                velocities[i] = add(scale(velocities[i], decay), scale(noise, sigma));
            }
            constraints
                .constrain_velocities(&coordinates, &mut velocities)
                .unwrap();
            if step >= 10_000 {
                sum += explicit::kinetic_temperature(
                    explicit::kinetic_energy(&masses, &velocities),
                    3 * masses.len() - 3,
                );
                samples += 1;
            }
        }
        let mean_temperature = sum / samples as f64;
        assert!(
            (275.0..=325.0).contains(&mean_temperature),
            "velocity projection alone sampled {mean_temperature:.2} K"
        );
    }

    #[test]
    fn native_schedule_bound_allows_long_runs_but_browser_bound_does_not() {
        let mut protocol = SimulationProtocol {
            equilibration_steps: 0,
            production_steps: MAX_BROWSER_STEPS + 1,
            ..Default::default()
        };
        protocol.validate().unwrap();
        assert!(protocol.validate_for_browser().is_err());
        protocol.production_steps = MAX_NATIVE_STEPS + 1;
        assert!(protocol.validate().is_err());
    }

    fn toy() -> SimulationState {
        SimulationState {
            schema_version: 1,
            model_version: MODEL_VERSION.into(),
            velocity_convention: VelocityConvention::LegacyFullStep,
            degrees_of_freedom: 3,
            system_fingerprint: "toy".into(),
            protocol: SimulationProtocol {
                friction_per_ps: 0.,
                minimization_iterations: 0,
                ..Default::default()
            },
            step: 0,
            coordinates: vec![Vec3 {
                x: 0.1,
                y: 0.,
                z: 0.,
            }],
            reference_coordinates: vec![Vec3 {
                x: 0.1,
                y: 0.,
                z: 0.,
            }],
            velocities: vec![Vec3 {
                x: 0.,
                y: 0.,
                z: 0.,
            }],
            gradient: vec![Vec3 {
                x: 0.1,
                y: 0.,
                z: 0.,
            }],
            potential_energy: 0.005,
            rng_state: 0,
            resident_rng: None,
            integrator_phase: "ready".into(),
            box_angstrom: [0., 0., 0.],
            virial_kcal_mol: 0.,
            pressure_bar: 0.,
            pressure_estimator: default_pressure_estimator(),
            barostat_rng: 0,
            barostat_volume_width: 0.,
            barostat_attempts: 0,
            barostat_accepts: 0,
            barostat_window_attempts: 0,
            barostat_window_accepts: 0,
            barostat_step_counter: 0,
            barostat_frozen: false,
            water_occupancy: None,
            coupling: None,
        }
    }
    #[test]
    fn harmonic_nve_energy_and_checkpoint_replay() {
        let mut s = toy();
        let force = |p: &[Vec3]| Ok((0.5 * norm2(p[0]), vec![p[0]]));
        for _ in 0..10000 {
            step_with(&mut s, &[12.], force).unwrap();
            let total = s.potential_energy + 12. * norm2(s.velocities[0]) / (2. * ACCEL);
            assert!((total - 0.005).abs() < 1e-7);
        }
        let mut restored: SimulationState =
            serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        for _ in 0..50 {
            step_with(&mut s, &[12.], force).unwrap();
            step_with(&mut restored, &[12.], force).unwrap();
        }
        assert_eq!(s.coordinates, restored.coordinates);
        assert_eq!(s.velocities, restored.velocities);
    }
    #[test]
    fn failed_step_preserves_rng_and_coordinates() {
        let mut s = toy();
        let before = serde_json::to_string(&s).unwrap();
        assert!(step_with(&mut s, &[12.], |_| Err(invalid("device failure"))).is_err());
        assert_eq!(before, serde_json::to_string(&s).unwrap());
    }

    #[test]
    fn periodic_frame_wraps_a_whole_molecule() {
        let mut s = toy();
        s.box_angstrom = [10., 10., 10.];
        s.coordinates = vec![
            Vec3 {
                x: 10.2,
                y: -0.2,
                z: 5.,
            },
            Vec3 {
                x: 10.9,
                y: -0.1,
                z: 5.,
            },
        ];
        s.velocities.push(Vec3 {
            x: 0.,
            y: 0.,
            z: 0.,
        });
        s.gradient.push(Vec3 {
            x: 0.,
            y: 0.,
            z: 0.,
        });
        let frame = frame_from_state_wrapped(&s, &[12., 1.], &[vec![0, 1]]);
        assert!((frame.coordinates[0].x - 0.2).abs() < 1e-12);
        assert!((frame.coordinates[0].y - 9.8).abs() < 1e-12);
        // Both atoms receive the same translation; bonded geometry does not
        // get split at the periodic boundary.
        assert!((frame.coordinates[1].x - 0.9).abs() < 1e-12);
        assert!((frame.coordinates[1].y - 9.9).abs() < 1e-12);
    }

    #[test]
    fn implicit_baoab_reports_the_temperature_of_the_middle_of_its_step() {
        // One atom in a stiff harmonic well, omega dt / 2 = 0.3: BAOAB's
        // stored (end-of-step) velocities read 1 - 0.3^2 = 0.91 of the bath
        // temperature, the velocities of the middle of the step the bath's.
        let mass = 12.;
        let omega: f64 = 600.; // 1/ps; dt = 1 fs
        let stiffness = omega * omega * mass / ACCEL;
        let mut s = toy();
        s.protocol.solvent = SolventModel::Implicit;
        s.protocol.timestep_fs = 1.;
        s.protocol.friction_per_ps = 10.;
        s.protocol.production_steps = 500_000;
        let origin = s.coordinates[0];
        let gradient = |p: &[Vec3]| scale(add(p[0], scale(origin, -1.)), stiffness);
        s.gradient = vec![gradient(&s.coordinates)];
        let (mut stored, mut middle, mut samples) = (0., 0., 0.);
        for i in 0..400_000 {
            step_with(&mut s, &[mass], |p| {
                let g = gradient(p);
                Ok((0.5 * norm2(g) / stiffness, vec![g]))
            })
            .unwrap();
            if i >= 10_000 {
                stored += mass * norm2(s.velocities[0]) / (3. * ACCEL * KB);
                middle += 2. * middle_kinetic_energy(&s, &[mass]).unwrap() / (3. * KB);
                samples += 1.;
            }
        }
        let (stored, middle) = (stored / samples, middle / samples);
        eprintln!("stored velocities {stored:.1} K, middle of the step {middle:.1} K");
        assert!((middle - 300.).abs() < 12., "middle {middle} K");
        assert!((stored / middle - 0.91).abs() < 0.01, "{stored} / {middle}");
    }

    #[test]
    fn thermostat_recovers_kinetic_temperature() {
        let mut s = toy();
        s.protocol.friction_per_ps = 10.;
        s.gradient[0] = Vec3 {
            x: 0.,
            y: 0.,
            z: 0.,
        };
        let mut sum = 0.;
        for i in 0..200000 {
            step_with(&mut s, &[12.], |_| {
                Ok((
                    0.,
                    vec![Vec3 {
                        x: 0.,
                        y: 0.,
                        z: 0.,
                    }],
                ))
            })
            .unwrap();
            if i >= 10000 {
                sum += 12. * norm2(s.velocities[0]) / (3. * ACCEL * KB);
            }
        }
        assert!((sum / 190000. - 300.).abs() < 20.);
    }
}
