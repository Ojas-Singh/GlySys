use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use glysys::ParameterizedSystem;
use glysys_dynamics::{Ensemble, SimulationProtocol, SolventModel};
use glysys_runtime::{
    AdvanceRequest, BackendPreference, ExecutionDiagnostics, ExecutionOptions, ExecutionSession,
    MemoryPolicy, RuntimeCheckpoint,
};

mod bundle;
mod gromacs;
mod output;
mod replicas;
mod trajectory;

use output::RunOutput;
#[cfg(test)]
use output::checkpoint_due_at;

use trajectory::{TrajectoryAtoms, TrajectoryFormat};

const NATIVE_GPU_EXPLICIT_BATCH_STEPS: usize = 2500;
const NATIVE_GPU_IMPLICIT_BATCH_STEPS: usize = 2500;
const NATIVE_CPU_BATCH_STEPS: usize = 100;

#[derive(Debug, Clone, Copy, ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Backend {
    Auto,
    Cpu,
    Vulkan,
}

/// How `--replicas` runs its replicas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum ReplicaExecution {
    /// Batched when the protocol has a batched GPU form, sessions otherwise.
    Auto,
    /// One GPU evaluator for all replicas (or as many as the device takes in
    /// one), every dispatch covering all of them.
    Batched,
    /// One session per replica, sharing one device and queue, one thread
    /// each (their kernels still run one after another).
    Sessions,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MemoryMode {
    /// Size resident allocations from the workload and the adapter limits.
    Adaptive,
    /// Retain the historical 256 MiB aggregate cap.
    LowMemory,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ImplicitGpuLanes {
    #[value(name = "4")]
    Four,
    #[value(name = "8")]
    Eight,
    #[value(name = "16")]
    Sixteen,
    #[value(name = "32")]
    ThirtyTwo,
    #[value(name = "64")]
    SixtyFour,
    #[value(name = "128")]
    OneTwentyEight,
}

impl ImplicitGpuLanes {
    fn count(self) -> usize {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
            Self::Sixteen => 16,
            Self::ThirtyTwo => 32,
            Self::SixtyFour => 64,
            Self::OneTwentyEight => 128,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ImplicitGpuPacketSteps {
    #[value(name = "8")]
    Eight,
    #[value(name = "16")]
    Sixteen,
    #[value(name = "32")]
    ThirtyTwo,
    #[value(name = "64")]
    SixtyFour,
    #[value(name = "128")]
    OneTwentyEight,
}

impl ImplicitGpuPacketSteps {
    fn count(self) -> usize {
        match self {
            Self::Eight => 8,
            Self::Sixteen => 16,
            Self::ThirtyTwo => 32,
            Self::SixtyFour => 64,
            Self::OneTwentyEight => 128,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "glysys-md",
    version,
    about = "Run reproducible GlySys molecular dynamics"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run a prepared snapshot from step zero.
    Run(RunArgs),
    /// Resume a run from its JSON checkpoint.
    Resume(ResumeArgs),
    /// Print a small timing record for a prepared snapshot.
    Benchmark(BenchmarkArgs),
    /// List native adapters visible to wgpu.
    Devices,
    /// Resolve a supported GROMACS .mdp into a versioned GlySys protocol.
    ResolveMdp(ResolveMdpArgs),
    /// Verify a generated GROMACS .gro/.top pair against a lossless snapshot.
    VerifyGromacs(VerifyGromacsArgs),
}

#[derive(Debug, Args, Clone)]
struct ResolveMdpArgs {
    /// Supported GOTW .mdp file.
    #[arg(long)]
    mdp: PathBuf,
    /// Optional path for the resolved protocol JSON. stdout is always a
    /// machine-readable audit record.
    #[arg(long)]
    protocol_out: Option<PathBuf>,
}

#[derive(Debug, Args, Clone)]
struct VerifyGromacsArgs {
    /// Prepared directory or system.snapshot.json file.
    #[arg(short, long)]
    input: PathBuf,
    /// GROMACS topology; defaults to input/system.top for a directory.
    #[arg(long)]
    topology: Option<PathBuf>,
    /// GROMACS coordinates; defaults to input/system.gro for a directory.
    #[arg(long)]
    coordinates: Option<PathBuf>,
}

#[derive(Debug, Args, Clone)]
struct CommonArgs {
    /// Prepared directory or `system.snapshot.json` file.
    #[arg(short, long)]
    input: PathBuf,
    /// JSON SimulationProtocol. If omitted, an explicit protocol is inferred
    /// for a solvated snapshot and an implicit protocol for a dry snapshot.
    #[arg(long)]
    protocol: Option<PathBuf>,
    /// Take the protocol from GROMACS .mdp files of the GOTW recipe. Give
    /// the option once per file, in the order the files run: an optional
    /// energy minimisation first, then one stage per dynamics file (for
    /// example NVT equilibration, NPT equilibration, production).
    #[arg(long, conflicts_with = "protocol")]
    gromacs_mdp: Vec<PathBuf>,
    /// Execution backend. Auto prefers a compatible native resident GPU and
    /// falls back to CPU, printing the reason (also recorded in run.json);
    /// vulkan refuses a protocol or device the GPU engine cannot run.
    #[arg(long, value_enum, default_value_t = Backend::Auto)]
    backend: Backend,
    /// Rayon worker count for this process. Use one disjoint process per
    /// replica in Slurm rather than a shared whole-node pool.
    #[arg(long)]
    threads: Option<usize>,
    /// Implicit GPU all-pairs tile size (lanes cooperating per target atom).
    // Native default selected from the RX 7800 XT 1CRN lane sweep; the shared
    // runtime/browser default remains unchanged.
    #[arg(long, value_enum, default_value_t = ImplicitGpuLanes::Sixteen)]
    implicit_gpu_lanes_per_target: ImplicitGpuLanes,
    /// Implicit GPU LF-middle steps encoded in one bounded packet.
    // 32 steps had the best median among the measured 8/16/32/64/128 packets.
    #[arg(long, value_enum, default_value_t = ImplicitGpuPacketSteps::ThirtyTwo)]
    implicit_gpu_packet_steps: ImplicitGpuPacketSteps,
    /// Opt in to cooperative 64-lane explicit pair evaluation with a bounded
    /// fixed-stride native neighbor layout. This keeps the established CSR
    /// path available for browser compatibility checks and side-by-side runs.
    #[arg(long)]
    explicit_gpu_tiled_nonbonded: bool,
    /// Explicit GPU Verlet skin in angstroms. Skin changes neighbor-list
    /// rebuild frequency only; it does not change the physical cutoff.
    #[arg(long, default_value_t = 1.5)]
    explicit_gpu_neighbor_skin_angstrom: f64,
    /// Workgroups sharing one atom block's tiles in the explicit GPU pair
    /// kernel; 0 chooses from the number of blocks (of all replicas of a
    /// batch). Changes the order of the f32 pair-force sums only; give the
    /// same number to compare a batched replica with a single run bitwise.
    #[arg(long, default_value_t = 0)]
    explicit_gpu_pair_splits: u32,
    /// Override preparation minimization iterations for a short benchmark or
    /// a deliberately minimized production setup.
    #[arg(long)]
    minimization_iterations: Option<usize>,
    /// Override the protocol seed for independent HPC replicas. A resume
    /// always uses the checkpoint's persisted random streams.
    #[arg(long)]
    seed: Option<u64>,
    /// Hydrogen mass repartitioning for this run: every hydrogen carries
    /// FACTOR x 1.008 Da, taken from its heavy atom (default 3: 3.024 Da,
    /// which allows a 4 fs time step), on a box prepared without it. The
    /// water is repartitioned too for the leap-frog Nose-Hoover integrator
    /// above 2 fs (GROMACS' rule) and left alone otherwise (ParmEd's rule,
    /// as `prepare --hmr`); --hmr-water decides it explicitly. A resume keeps
    /// the checkpoint's masses.
    #[arg(long, value_name = "FACTOR", num_args = 0..=1, default_missing_value = "3")]
    hmr: Option<f64>,
    /// Repartition the water hydrogens too (true), or leave them at 1.008 Da
    /// (false), whatever the integrator. Without it the integrator and time
    /// step decide (see --hmr).
    #[arg(long, requires = "hmr", value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
    hmr_water: Option<bool>,
    /// Time step in fs, replacing the protocol's (for example 4 with --hmr).
    #[arg(long)]
    timestep_fs: Option<f64>,
    /// GPU allocation policy. Adaptive is the default and does not impose a
    /// synthetic 256 MiB cap; device limits and allocation failures still
    /// control the usable size.
    #[arg(long, value_enum, default_value_t = MemoryMode::Adaptive)]
    gpu_memory: MemoryMode,
    /// Optional explicit aggregate GPU budget in MiB. It is useful for a
    /// reproducible benchmark or a known shared-device allocation.
    #[arg(long, conflicts_with = "gpu_memory")]
    gpu_memory_mib: Option<u64>,
}

#[derive(Debug, Args, Clone)]
struct RunArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Output directory for checkpoint, trajectory, and run metadata.
    #[arg(short, long)]
    output: PathBuf,
    /// Override the normalized protocol's total step count for a short test.
    #[arg(long)]
    steps: Option<usize>,
    /// Write scalar observables to observables.jsonl at this step interval,
    /// without generating additional coordinate frames.
    #[arg(long)]
    observables_every: Option<usize>,
    /// Independent replicas of the system in this process. Replica r,
    /// counted from 1, uses the seed plus r - 1 and writes to
    /// OUTPUT/replica-NNN (each directory resumable alone). On the GPU they
    /// run batched in one evaluator when the protocol allows it (see
    /// --replica-execution).
    #[arg(long, default_value_t = 1)]
    replicas: usize,
    /// How the replicas run: batched in one GPU evaluator, every dispatch
    /// covering all of them (explicit-solvent GPU protocols), or as
    /// sessions sharing one device; auto picks batched when it can and
    /// says which it chose.
    #[arg(long, value_enum, default_value_t = ReplicaExecution::Auto)]
    replica_execution: ReplicaExecution,
    #[command(flatten)]
    trajectory: TrajectoryArgs,
}

#[derive(Debug, Args, Clone, Copy)]
struct TrajectoryArgs {
    /// Trajectory format: `jsonl` holds every coordinate as text (short
    /// validation runs); `dcd` is binary and comes with `trajectory.pdb` and
    /// `frames.jsonl` (energies, temperature, pressure and box per frame).
    #[arg(long = "trajectory", value_enum, default_value_t = TrajectoryFormat::Jsonl)]
    format: TrajectoryFormat,
    /// Atoms written to the trajectory. `solute` leaves out the water and
    /// ions and also writes the dry solute's Amber and GROMACS files to
    /// `solute/`.
    #[arg(long = "trajectory-atoms", value_enum, default_value_t = TrajectoryAtoms::All)]
    atoms: TrajectoryAtoms,
    /// Simulated time between restart checkpoints, in ps. A checkpoint is a
    /// few megabytes; long production runs can space them further apart.
    #[arg(long, default_value_t = 5.0)]
    checkpoint_ps: f64,
}

#[derive(Debug, Args, Clone)]
struct ResumeArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Existing run directory containing `checkpoint.json`.
    #[arg(short, long)]
    output: PathBuf,
    /// Write scalar observables to observables.jsonl at this step interval.
    #[arg(long)]
    observables_every: Option<usize>,
    /// Resume the replicas of a `run --replicas N`: OUTPUT is the directory
    /// that holds replica-001 ... replica-NNN, which must be at one step;
    /// they run batched on the GPU. (A single replica directory resumes as
    /// any run does.)
    #[arg(long, default_value_t = 1)]
    replicas: usize,
    /// The same trajectory options as the run being resumed.
    #[command(flatten)]
    trajectory: TrajectoryArgs,
}

#[derive(Debug, Args, Clone)]
struct BenchmarkArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Fixed-step production window (mutually exclusive with --seconds).
    #[arg(long, conflicts_with = "seconds")]
    steps: Option<usize>,
    /// Wall-clock production duration per repeat; GPU work is synchronized by
    /// the completed advance/readback before this timer is stopped.
    #[arg(long, conflicts_with = "steps")]
    seconds: Option<f64>,
    /// Completed warmup steps excluded from the measured window.
    #[arg(long, default_value_t = 0)]
    warmup_steps: usize,
    #[arg(long, default_value_t = 1)]
    repeats: usize,
    #[arg(long, value_enum, default_value_t = BenchmarkTiming::Off)]
    profile_timing: BenchmarkTiming,
    /// Canonical runtime checkpoint used to seed each repeat.
    #[arg(long)]
    starting_checkpoint: Option<PathBuf>,
    /// Optional final runtime checkpoint (requires exactly one repeat).
    #[arg(long)]
    ending_checkpoint: Option<PathBuf>,
    /// Optional JSON result destination; stdout always receives the result.
    #[arg(long)]
    json_output: Option<PathBuf>,
    /// Time this many copies of the starting state at once; reports every
    /// replica and their aggregate. Replica r > 1 has every molecule's
    /// velocities scaled by its own factor within 1%, so the replicas'
    /// trajectories (and pair-list rebuilds) decorrelate during the warmup.
    #[arg(long, default_value_t = 1)]
    replicas: usize,
    /// Batched in one GPU evaluator, or sessions sharing one device (see
    /// `run --replica-execution`).
    #[arg(long, value_enum, default_value_t = ReplicaExecution::Auto)]
    replica_execution: ReplicaExecution,
}

#[derive(Debug, Clone, Copy, ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum BenchmarkTiming {
    Off,
    Host,
    Gpu,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Devices => devices(),
        Command::Run(args) => run(args),
        Command::Resume(args) => resume(args),
        Command::Benchmark(args) => benchmark(args),
        Command::ResolveMdp(args) => resolve_mdp(args),
        Command::VerifyGromacs(args) => verify_gromacs(args),
    }
}

fn resolve_mdp(args: ResolveMdpArgs) -> Result<()> {
    let resolved = gromacs::parse(&args.mdp)?;
    let protocol = resolved.to_protocol()?;
    let audit = serde_json::json!({
        "resolved": resolved,
        "protocol": protocol,
    });
    let bytes = serde_json::to_vec_pretty(&audit)?;
    if let Some(path) = args.protocol_out {
        fs::write(path, serde_json::to_vec_pretty(&audit["protocol"])?)?;
    }
    println!("{}", String::from_utf8(bytes).expect("serde JSON is UTF-8"));
    Ok(())
}

fn verify_gromacs(args: VerifyGromacsArgs) -> Result<()> {
    let system = load_system(&args.input)?;
    let directory = args
        .input
        .is_dir()
        .then(|| args.input.clone())
        .or_else(|| args.input.parent().map(Path::to_path_buf));
    let topology = args.topology.unwrap_or_else(|| {
        directory
            .as_ref()
            .map(|dir| dir.join("system.top"))
            .unwrap_or_else(|| PathBuf::from("system.top"))
    });
    let coordinates = args.coordinates.unwrap_or_else(|| {
        directory
            .as_ref()
            .map(|dir| dir.join("system.gro"))
            .unwrap_or_else(|| PathBuf::from("system.gro"))
    });
    let report = bundle::verify_bundle(&system, &topology, &coordinates)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn devices() -> Result<()> {
    let adapters = glysys_gpu::adapter_report();
    if adapters.is_empty() {
        println!("[]");
    } else {
        println!("{}", serde_json::to_string_pretty(&adapters)?);
    }
    Ok(())
}

fn snapshot_path(input: &Path) -> PathBuf {
    if input.is_dir() {
        input.join("system.snapshot.json")
    } else {
        input.to_path_buf()
    }
}

fn load_system(input: &Path) -> Result<ParameterizedSystem> {
    let path = snapshot_path(input);
    let json = fs::read_to_string(&path)
        .with_context(|| format!("reading prepared snapshot {}", path.display()))?;
    let system = ParameterizedSystem::from_snapshot_json(&json)
        .map_err(|e| anyhow::anyhow!(e.to_string()))
        .with_context(|| format!("validating prepared snapshot {}", path.display()))?;
    if let Some(reason) = system.export_only_reason() {
        anyhow::bail!("{}: {reason}", path.display());
    }
    Ok(system)
}

fn default_protocol(system: &ParameterizedSystem) -> SimulationProtocol {
    let explicit = system.report().waters > 0 && system.box_angstrom().iter().all(|v| *v > 0.0);
    SimulationProtocol {
        solvent: if explicit {
            SolventModel::Explicit
        } else {
            SolventModel::Implicit
        },
        constraints: if explicit {
            glysys_dynamics::ConstraintModel::Settle
        } else {
            glysys_dynamics::ConstraintModel::None
        },
        timestep_fs: if explicit { 2.0 } else { 1.0 },
        cutoff_angstrom: explicit.then_some(9.0),
        rf_dielectric: explicit.then_some(78.5),
        thermostat: if explicit {
            glysys_dynamics::Thermostat::Langevin
        } else {
            glysys_dynamics::Thermostat::VRescale
        },
        electrostatics: glysys_dynamics::ElectrostaticsModel::ReactionField,
        pressure_coupling: glysys_dynamics::PressureCoupling::MonteCarlo,
        equilibration_ensemble: Ensemble::Nvt,
        production_ensemble: Ensemble::Nvt,
        ..SimulationProtocol::default()
    }
}

/// The files of a GROMACS recipe, resolved.
struct Recipe {
    minimization: Option<gromacs::Minimization>,
    stages: Vec<gromacs::ResolvedMdp>,
}

impl Recipe {
    fn read(files: &[PathBuf]) -> Result<Self> {
        let mut minimization = None;
        let mut stages = Vec::new();
        for (index, path) in files.iter().enumerate() {
            if path.extension().and_then(|s| s.to_str()) != Some("mdp") {
                bail!("--gromacs-mdp must point to a .mdp file");
            }
            if gromacs::is_minimization(path)? {
                if index != 0 {
                    bail!("an energy-minimisation .mdp has to come first");
                }
                minimization = Some(gromacs::parse_minimization(path)?);
            } else {
                stages.push(gromacs::parse(path)?);
            }
        }
        Ok(Self {
            minimization,
            stages,
        })
    }

    fn protocol(&self) -> Result<SimulationProtocol> {
        gromacs::recipe(&self.stages, self.minimization.as_ref())
    }
}

fn load_protocol(
    path: Option<&Path>,
    gromacs_mdp: &[PathBuf],
    system: &ParameterizedSystem,
) -> Result<SimulationProtocol> {
    if !gromacs_mdp.is_empty() {
        let recipe = Recipe::read(gromacs_mdp)?;
        for stage in &recipe.stages {
            eprintln!(
                "resolved {}: coulombtype={} tcoupl={} pcoupl={} cutoff={:.3} A steps={}",
                stage.source,
                stage.coulomb_type,
                stage.thermostat,
                stage.pressure_coupling,
                stage.cutoff_angstrom,
                stage.steps
            );
        }
        return recipe.protocol();
    }
    let Some(path) = path else {
        return Ok(default_protocol(system));
    };
    let json =
        fs::read_to_string(path).with_context(|| format!("reading protocol {}", path.display()))?;
    let protocol: SimulationProtocol = serde_json::from_str(&json)
        .with_context(|| format!("parsing protocol {}", path.display()))?;
    protocol
        .validate()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(protocol)
}

fn memory_policy(mode: MemoryMode, mib: Option<u64>) -> Result<(MemoryPolicy, Option<u64>)> {
    if let Some(mib) = mib {
        let bytes = mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| anyhow::anyhow!("--gpu-memory-mib is too large"))?;
        if bytes == 0 {
            bail!("--gpu-memory-mib must be positive");
        }
        return Ok((MemoryPolicy::Explicit, Some(bytes)));
    }
    Ok((
        match mode {
            MemoryMode::Adaptive => MemoryPolicy::Adaptive,
            MemoryMode::LowMemory => MemoryPolicy::LowMemory,
        },
        None,
    ))
}

fn apply_cli_overrides(
    mut protocol: SimulationProtocol,
    common: &CommonArgs,
) -> Result<SimulationProtocol> {
    if let Some(iterations) = common.minimization_iterations {
        protocol.minimization_iterations = iterations;
    }
    if let Some(seed) = common.seed {
        protocol.seed = seed;
    }
    if let Some(timestep_fs) = common.timestep_fs {
        protocol.timestep_fs = timestep_fs;
    }
    // after the time step: the water rule depends on it
    if let Some(factor) = common.hmr {
        protocol.set_mass_repartitioning(factor, common.hmr_water);
    }
    protocol
        .validate()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(protocol)
}

/// The leap-frog Nose-Hoover integrator holds the kinetic energy of the
/// half-step velocities at the target; at 4 fs that energy overstates the
/// fast librations of water whose hydrogens keep 1.008 Da, so water
/// translation runs cold and the box dense (README, hydrogen mass
/// repartitioning). Repartitioning the water too removes the difference.
fn note_light_water(system: &ParameterizedSystem, protocol: &SimulationProtocol) {
    if !protocol.uses_leapfrog() || protocol.timestep_fs <= 2.0 {
        return;
    }
    let light = glysys_energy::pbc::classify_waters(system)
        .iter()
        .flat_map(|water| [water[1], water[2]])
        .any(|hydrogen| {
            system.atoms()[hydrogen].mass() < glysys_dynamics::explicit::REPARTITIONED_HYDROGEN_AMU
        });
    if light {
        eprintln!(
            "note: leap-frog Nose-Hoover at {} fs with 1.008 Da water hydrogens runs water translation cold and the box dense; repartition the water too (--hmr does for this integrator unless --hmr-water false; or mass-repartition-factor in the .mdp, as GROMACS does)",
            protocol.timestep_fs
        );
    }
}

/// A resume continues the checkpoint's model: options that would change it
/// are refused rather than ignored.
fn refuse_model_overrides_on_resume(common: &CommonArgs) -> Result<()> {
    if common.hmr.is_some() || common.timestep_fs.is_some() {
        bail!(
            "--hmr and --timestep-fs set up a new run; a resume keeps the checkpoint's masses and time step"
        );
    }
    Ok(())
}

fn configure_threads(threads: Option<usize>) -> Result<usize> {
    let requested = threads.unwrap_or_else(rayon::current_num_threads);
    if requested == 0 {
        bail!("--threads must be positive");
    }
    if threads.is_some() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(requested)
            .build_global()
            .map_err(|e| anyhow::anyhow!("initializing Rayon thread pool: {e}"))?;
    }
    Ok(rayon::current_num_threads())
}

fn choose_backend(requested: Backend, _protocol: &SimulationProtocol) -> Result<&'static str> {
    match requested {
        Backend::Cpu => Ok("cpu"),
        Backend::Auto => Ok("auto"),
        Backend::Vulkan => Ok("vulkan"),
    }
}

fn execution_options(
    backend: Backend,
    memory: MemoryPolicy,
    threads: usize,
    implicit_gpu_lanes_per_target: usize,
    implicit_gpu_packet_steps: usize,
    explicit_gpu_tiled_nonbonded: bool,
    explicit_gpu_neighbor_skin_angstrom: f64,
) -> ExecutionOptions {
    ExecutionOptions {
        backend: match backend {
            Backend::Auto => BackendPreference::Auto,
            Backend::Cpu => BackendPreference::Cpu,
            Backend::Vulkan => BackendPreference::Gpu,
        },
        memory_policy: memory,
        cpu_thread_limit: Some(threads),
        // Native GPU runs are split at checkpoint/frame boundaries below.
        // Permit a full explicit 5 ps checkpoint interval in one resident
        // session advance; the GPU adapter bounds actual encoded work.
        max_submission_steps: NATIVE_GPU_EXPLICIT_BATCH_STEPS,
        implicit_gpu_lanes_per_target,
        implicit_gpu_packet_steps,
        explicit_gpu_tiled_nonbonded,
        explicit_gpu_neighbor_skin_angstrom,
        ..ExecutionOptions::default()
    }
}

fn preferred_batch_steps(session: &ExecutionSession) -> usize {
    if session.diagnostics().actual_backend != "GPU" {
        return NATIVE_CPU_BATCH_STEPS;
    }
    match session.state().protocol.solvent {
        SolventModel::Explicit => NATIVE_GPU_EXPLICIT_BATCH_STEPS,
        SolventModel::Implicit
            if session.state().protocol.langevin_discretization
                == glysys_dynamics::LangevinDiscretization::LfMiddle =>
        {
            NATIVE_GPU_IMPLICIT_BATCH_STEPS
        }
        SolventModel::Implicit => glysys_gpu::dynamics::MAX_STEPS,
    }
}

fn timed_benchmark_batch_steps(
    preferred: usize,
    elapsed_seconds: f64,
    duration_seconds: f64,
    measured_steps_per_second: Option<f64>,
) -> usize {
    let remaining_seconds = (duration_seconds - elapsed_seconds).max(0.0);
    let target = measured_steps_per_second
        .filter(|rate| rate.is_finite() && *rate > 0.0)
        .map(|rate| (rate * remaining_seconds * 0.9).floor() as usize)
        // Use a deliberately small first packet: a CPU explicit step can be
        // hundreds of milliseconds on this system, so a fixed 64-step probe
        // would make a nominal 5-second window overshoot by 10+ seconds.
        .unwrap_or(8);
    target.max(1).min(preferred.max(1))
}

fn scheduled_advance_limit(
    protocol: &SimulationProtocol,
    current_step: usize,
    preferred_steps: usize,
    checkpoint_interval: usize,
    observables_every: Option<usize>,
) -> usize {
    let remaining = protocol.total_steps().saturating_sub(current_step);
    if remaining == 0 {
        return 0;
    }
    let save_every = protocol.save_every.max(1);
    let checkpoint_interval = checkpoint_interval.max(1);
    let until_frame = save_every - current_step % save_every;
    let until_checkpoint = checkpoint_interval - current_step % checkpoint_interval;
    let until_observable = observables_every
        .filter(|interval| *interval > 0)
        .map(|interval| interval - current_step % interval)
        .unwrap_or(remaining);
    let mut stage_end = 0usize;
    let until_stage = protocol
        .execution_stages()
        .iter()
        .filter_map(|stage| {
            stage_end = stage_end.saturating_add(stage.steps);
            if stage_end > current_step {
                Some(stage_end - current_step)
            } else {
                None
            }
        })
        .min()
        .unwrap_or(remaining);
    preferred_steps
        .max(1)
        .min(remaining)
        .min(until_frame)
        .min(until_checkpoint)
        .min(until_observable)
        .min(until_stage)
}

fn construct(
    system: ParameterizedSystem,
    protocol: SimulationProtocol,
    options: ExecutionOptions,
) -> Result<ExecutionSession> {
    pollster::block_on(ExecutionSession::new_simulation(system, protocol, options))
        .map_err(|e| anyhow::anyhow!(e.to_string()))
}

/// What `run.json` reports about a run's integration, beside its state and
/// diagnostics.
struct RunTimes {
    started: Instant,
    simulation_seconds: f64,
    simulation_ns: f64,
    setup_and_minimization_seconds: f64,
    file_output_seconds: f64,
}

#[allow(clippy::too_many_arguments)]
fn write_metadata(
    output: &Path,
    threads: usize,
    state: &glysys_dynamics::SimulationState,
    diagnostics: &ExecutionDiagnostics,
    times: RunTimes,
    observables_every: Option<usize>,
    checkpoint_write_count: u64,
    extra: Option<serde_json::Value>,
) -> Result<()> {
    let RunTimes {
        started,
        simulation_seconds,
        simulation_ns,
        setup_and_minimization_seconds,
        file_output_seconds,
    } = times;
    let mut diagnostics = diagnostics.clone();
    diagnostics.checkpoint_write_count = checkpoint_write_count;
    diagnostics
        .stage_timings_ms
        .insert("fileOutput".into(), file_output_seconds * 1000.0);
    diagnostics.stage_timings_ms.insert(
        "setupAndMinimization".into(),
        setup_and_minimization_seconds * 1000.0,
    );
    let mut metadata = serde_json::json!({
        "schemaVersion": glysys_runtime::RUNTIME_SCHEMA_VERSION,
        "runtimeSchemaVersion": glysys_runtime::RUNTIME_SCHEMA_VERSION,
        "checkpointSchemaVersion": glysys_runtime::CHECKPOINT_SCHEMA_VERSION,
        "workerProtocolVersion": glysys_runtime::WORKER_PROTOCOL_VERSION,
        "backend": diagnostics.actual_backend,
        "requestedBackend": diagnostics.requested_backend,
        "adapter": diagnostics.adapter_identity,
        "allocationBudgetBytes": diagnostics.allocation_budget_bytes,
        "peakAllocationBytes": diagnostics.peak_allocation_bytes,
        "validationMode": diagnostics.validation_mode,
        "referenceCallCount": diagnostics.reference_call_count,
        "threads": threads,
        "steps": state.step,
        "totalSteps": state.protocol.total_steps(),
        "simulatedPs": state.step as f64 * state.protocol.timestep_fs * 0.001,
        "wallSeconds": started.elapsed().as_secs_f64(),
        "simulationSeconds": simulation_seconds,
        "setupAndMinimizationSeconds": setup_and_minimization_seconds,
        "productionIntegrationAndQueueWaitSeconds": diagnostics.stage_timings_ms.get("productionIntegrationAndQueueWait").copied().unwrap_or(0.0) / 1000.0,
        "readbackAndDecodeSeconds": diagnostics.stage_timings_ms.get("readbackAndDecode").copied().unwrap_or(0.0) / 1000.0,
        "fileOutputSeconds": file_output_seconds,
        "simulationNs": simulation_ns,
        "nsPerDay": simulation_ns / simulation_seconds.max(f64::MIN_POSITIVE) * 86400.0,
        "modelVersion": state.model_version,
        "velocityConvention": state.velocity_convention,
        "observablesEvery": observables_every,
        "protocol": state.protocol,
        "fallbackReason": diagnostics.fallback_reason,
        "diagnostics": diagnostics,
    });
    if let (Some(object), Some(serde_json::Value::Object(extra))) =
        (metadata.as_object_mut(), extra)
    {
        object.extend(extra);
    }
    fs::write(
        output.join("run.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok(())
}

fn run_loop(
    mut session: ExecutionSession,
    system: &ParameterizedSystem,
    output: &Path,
    threads: usize,
    started: Instant,
    requested_backend: &str,
    observables_every: Option<usize>,
    trajectory: TrajectoryArgs,
) -> Result<()> {
    // `--backend vulkan` refuses what the GPU cannot run; `auto` falls back
    // and says so once (run.json keeps the reason too).
    if requested_backend == "auto"
        && let Some(reason) = &session.diagnostics().fallback_reason
    {
        eprintln!(
            "backend auto -> {}: {reason}",
            session.diagnostics().actual_backend
        );
    }
    let mut out = RunOutput::open(
        output,
        system,
        &session.state().protocol,
        trajectory,
        observables_every,
        session
            .checkpoint()
            .map_err(|e| anyhow::anyhow!(e.to_string()))?,
    )?;
    let checkpoint_interval = out.checkpoint_interval;
    let masses: Vec<_> = system.atoms().iter().map(|atom| atom.mass()).collect();
    let starting_step = session.current_step();
    let simulation_started = Instant::now();
    let mut last_progress = simulation_started;
    while session.current_step() < session.state().protocol.total_steps() {
        let current_step = session.current_step();
        // Ask for no more than the next observable/checkpoint/stage boundary.
        // A backend may return a partial advance; all decisions below use the
        // committed endpoint rather than this requested endpoint.
        let requested_steps = scheduled_advance_limit(
            &session.state().protocol,
            current_step,
            preferred_batch_steps(&session),
            checkpoint_interval,
            observables_every,
        );
        let expected_endpoint = current_step.saturating_add(requested_steps);
        let observable_target = observables_every.is_some_and(|interval| {
            expected_endpoint.is_multiple_of(interval)
                || expected_endpoint == session.state().protocol.total_steps()
        });
        let full_state_target = expected_endpoint
            .is_multiple_of(session.state().protocol.save_every.max(1))
            || expected_endpoint.is_multiple_of(checkpoint_interval)
            || session
                .state()
                .protocol
                .is_stage_boundary(expected_endpoint)
            || expected_endpoint == session.state().protocol.total_steps();
        let scalar_only = observable_target && !full_state_target;
        let (completed_step, frames, scalar_observation) = if scalar_only {
            let observation = match pollster::block_on(
                session.advance_with_scalar_observation(requested_steps),
            ) {
                Ok(observation) => observation,
                Err(error) if requested_backend == "auto" && error.cpu_fallback_valid => {
                    session
                        .fallback_to_cpu(error.to_string())
                        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                    continue;
                }
                Err(error) => return Err(anyhow::anyhow!(error.to_string())),
            };
            (observation.step, Vec::new(), Some(observation))
        } else {
            let result = match pollster::block_on(session.advance(AdvanceRequest {
                steps: requested_steps,
                include_checkpoint: false,
                max_frames: None,
            })) {
                Ok(result) => result,
                Err(error) if requested_backend == "auto" && error.cpu_fallback_valid => {
                    session
                        .fallback_to_cpu(error.to_string())
                        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                    continue;
                }
                Err(error) => return Err(anyhow::anyhow!(error.to_string())),
            };
            (result.chunk.last_step, result.chunk.frames, None)
        };
        out.write_frames(&frames)?;
        out.observe(
            &session.state().protocol,
            current_step,
            completed_step,
            || {
                scalar_observation.map_or_else(
                    || {
                        // the kinetic energy the frames report (for BAOAB, of
                        // the velocities of the middle of the step)
                        let kinetic = session.reported_kinetic_energy();
                        let dof = if session.state().degrees_of_freedom == 0 {
                            3 * masses.len()
                        } else {
                            session.state().degrees_of_freedom
                        };
                        (
                            session.state().potential_energy,
                            kinetic,
                            glysys_dynamics::explicit::kinetic_temperature(kinetic, dof),
                        )
                    },
                    |observation| {
                        (
                            observation.potential_energy_kcal_mol,
                            observation.kinetic_energy_kcal_mol,
                            observation.temperature_k,
                        )
                    },
                )
            },
            &session.diagnostics().actual_backend,
            session.diagnostics().fallback_reason.as_ref(),
        )?;
        let checkpoint_due = out.checkpoint_if_due(
            &session.state().protocol,
            current_step,
            completed_step,
            || {
                session
                    .checkpoint()
                    .map_err(|e| anyhow::anyhow!(e.to_string()))
            },
        )?;
        if checkpoint_due || last_progress.elapsed() >= std::time::Duration::from_secs(1) {
            eprintln!(
                "step={}/{} backend={} threads={threads}",
                session.current_step(),
                session.state().protocol.total_steps(),
                session.diagnostics().actual_backend
            );
            last_progress = Instant::now();
        }
    }
    let simulation_seconds = simulation_started.elapsed().as_secs_f64();
    let simulation_ns = (session.state().step - starting_step) as f64
        * session.state().protocol.timestep_fs
        * 1.0e-6;
    write_metadata(
        output,
        threads,
        session.state(),
        session.diagnostics(),
        RunTimes {
            started,
            simulation_seconds,
            simulation_ns,
            setup_and_minimization_seconds: (simulation_started
                .duration_since(started)
                .as_secs_f64()
                - out.initial_file_output_seconds)
                .max(0.0),
            file_output_seconds: out.file_output_seconds,
        },
        observables_every,
        out.checkpoint_write_count,
        None,
    )?;
    Ok(())
}

fn run(args: RunArgs) -> Result<()> {
    if args.output.join("checkpoint.json").exists()
        || trajectory::TRAJECTORY_FILES
            .iter()
            .any(|name| args.output.join(name).exists())
        || args
            .output
            .join("step-zero-reference-checkpoint.json")
            .exists()
    {
        bail!(
            "output directory {} already contains a run; use 'resume' or choose a new directory",
            args.output.display()
        );
    }
    let system = load_system(&args.common.input)?;
    let mut protocol = apply_cli_overrides(
        load_protocol(
            args.common.protocol.as_deref(),
            &args.common.gromacs_mdp,
            &system,
        )?,
        &args.common,
    )?;
    if let Some(steps) = args.steps {
        protocol.production_steps = steps;
        protocol.equilibration_steps = 0;
        protocol.stages = None;
    }
    if !args.common.gromacs_mdp.is_empty() {
        let recipe = Recipe::read(&args.common.gromacs_mdp)?;
        let audit = serde_json::json!({
            "minimization": recipe.minimization,
            "stages": recipe.stages,
            "protocol": protocol,
        });
        fs::create_dir_all(&args.output)?;
        fs::write(
            args.output.join("resolved-mdp.json"),
            serde_json::to_vec_pretty(&audit)?,
        )?;
    }
    let _selection = choose_backend(args.common.backend, &protocol)?;
    let threads = configure_threads(args.common.threads)?;
    let (memory, budget) = memory_policy(args.common.gpu_memory, args.common.gpu_memory_mib)?;
    let mut options = execution_options(
        args.common.backend,
        memory,
        threads,
        args.common.implicit_gpu_lanes_per_target.count(),
        args.common.implicit_gpu_packet_steps.count(),
        args.common.explicit_gpu_tiled_nonbonded,
        args.common.explicit_gpu_neighbor_skin_angstrom,
    );
    options.memory_budget_bytes = budget;
    options.explicit_gpu_pair_splits = args.common.explicit_gpu_pair_splits;
    let requested_backend = match args.common.backend {
        Backend::Auto => "auto",
        Backend::Cpu => "cpu",
        Backend::Vulkan => "vulkan",
    };
    if args.replicas > 1 {
        if batched_replicas(args.replica_execution, &protocol, &options, args.replicas)? {
            return replicas::run_batched(
                &args.output,
                args.replicas,
                system,
                protocol,
                options,
                threads,
                args.observables_every,
                args.trajectory,
            );
        }
        return run_replicas(&args, system, protocol, options, threads, requested_backend);
    }
    if args.replicas == 0 {
        bail!("--replicas must be positive");
    }
    let started = Instant::now();
    let session = construct(system, protocol, options)?;
    // The session's system carries the masses the run integrates (after any
    // hydrogen mass repartitioning of the protocol).
    let system = session.system().clone();
    note_light_water(&system, &session.state().protocol);
    run_loop(
        session,
        &system,
        &args.output,
        threads,
        started,
        requested_backend,
        args.observables_every,
        args.trajectory,
    )
}

/// Whether `--replicas` runs batched, with a line saying how the replicas
/// run and, for sessions under auto, why.
fn batched_replicas(
    mode: ReplicaExecution,
    protocol: &SimulationProtocol,
    options: &ExecutionOptions,
    replicas: usize,
) -> Result<bool> {
    let reason = glysys_runtime::batch_unsupported_reason(protocol, options);
    match (mode, reason) {
        (ReplicaExecution::Sessions, _) => {
            eprintln!(
                "replicas: {replicas} sessions sharing one device (--replica-execution sessions)"
            );
            Ok(false)
        }
        (ReplicaExecution::Auto, Some(reason)) => {
            eprintln!("replicas: {replicas} sessions sharing one device; not batched: {reason}");
            Ok(false)
        }
        (ReplicaExecution::Batched, Some(reason)) => {
            bail!("--replica-execution batched: {reason}")
        }
        (_, None) => Ok(true),
    }
}

/// The GPU context replicas share, or none for a CPU run (each CPU session
/// works alone) or when no adapter is available (each session then makes
/// its own choice and records it).
fn shared_replica_context(options: &ExecutionOptions) -> Option<glysys_gpu::GpuContext> {
    if options.backend == BackendPreference::Cpu {
        return None;
    }
    pollster::block_on(glysys_gpu::GpuContext::new(
        options.context_options("GlySys replicas"),
    ))
    .ok()
}

fn replica_directory(output: &Path, replica: usize) -> PathBuf {
    output.join(format!("replica-{:03}", replica + 1))
}

/// `run --replicas N`: N sessions of one system with seeds seed, seed + 1,
/// ..., each in its own thread and output directory, all on one GPU context.
fn run_replicas(
    args: &RunArgs,
    system: ParameterizedSystem,
    protocol: SimulationProtocol,
    options: ExecutionOptions,
    threads: usize,
    requested_backend: &'static str,
) -> Result<()> {
    for replica in 0..args.replicas {
        let output = replica_directory(&args.output, replica);
        if output.join("checkpoint.json").exists() {
            bail!(
                "replica directory {} already contains a run; use 'resume' on it or choose a new output",
                output.display()
            );
        }
    }
    let context = shared_replica_context(&options);
    let started = Instant::now();
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..args.replicas)
            .map(|replica| {
                let system = system.clone();
                let mut protocol = protocol.clone();
                protocol.seed = protocol.seed.wrapping_add(replica as u64);
                let options = options.clone();
                let context = context.clone();
                let output = replica_directory(&args.output, replica);
                let observables_every = args.observables_every;
                let trajectory = args.trajectory;
                scope.spawn(move || -> Result<()> {
                    let session =
                        pollster::block_on(ExecutionSession::new_simulation_with_context(
                            system, protocol, options, context,
                        ))
                        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                    // The masses the replica integrates (after any hydrogen
                    // mass repartitioning of the protocol), as for one run.
                    let system = session.system().clone();
                    if replica == 0 {
                        note_light_water(&system, &session.state().protocol);
                    }
                    run_loop(
                        session,
                        &system,
                        &output,
                        threads,
                        started,
                        requested_backend,
                        observables_every,
                        trajectory,
                    )
                    .with_context(|| format!("replica {}", replica + 1))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("replica thread panicked")))
            })
            .collect()
    });
    for result in results {
        result?;
    }
    Ok(())
}

fn resume(args: ResumeArgs) -> Result<()> {
    if args.replicas == 0 {
        bail!("--replicas must be positive");
    }
    if args.replicas > 1 {
        return resume_replicas(args);
    }
    if !args.output.join("checkpoint.json").is_file() {
        bail!(
            "resume output directory has no checkpoint.json: {}",
            args.output.display()
        );
    }
    refuse_model_overrides_on_resume(&args.common)?;
    let system = load_system(&args.common.input)?;
    let checkpoint = fs::read_to_string(args.output.join("checkpoint.json"))
        .with_context(|| format!("reading checkpoint in {}", args.output.display()))?;
    let runtime_checkpoint =
        RuntimeCheckpoint::decode(&checkpoint).map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let state = runtime_checkpoint.state.clone();
    let _selection = choose_backend(args.common.backend, &state.protocol)?;
    let threads = configure_threads(args.common.threads)?;
    let (memory, budget) = memory_policy(args.common.gpu_memory, args.common.gpu_memory_mib)?;
    let mut options = execution_options(
        args.common.backend,
        memory,
        threads,
        args.common.implicit_gpu_lanes_per_target.count(),
        args.common.implicit_gpu_packet_steps.count(),
        args.common.explicit_gpu_tiled_nonbonded,
        args.common.explicit_gpu_neighbor_skin_angstrom,
    );
    options.memory_budget_bytes = budget;
    options.explicit_gpu_pair_splits = args.common.explicit_gpu_pair_splits;
    let started = Instant::now();
    let session = pollster::block_on(ExecutionSession::from_checkpoint(
        system,
        runtime_checkpoint,
        options,
    ))
    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let system = session.system().clone();
    run_loop(
        session,
        &system,
        &args.output,
        threads,
        started,
        match args.common.backend {
            Backend::Auto => "auto",
            Backend::Cpu => "cpu",
            Backend::Vulkan => "vulkan",
        },
        args.observables_every,
        args.trajectory,
    )
}

/// `resume --replicas N`: the replica directories of a batched run, batched
/// again.
fn resume_replicas(args: ResumeArgs) -> Result<()> {
    refuse_model_overrides_on_resume(&args.common)?;
    let system = load_system(&args.common.input)?;
    let checkpoints = replicas::replica_checkpoints(&args.output, args.replicas)?;
    let protocol = &checkpoints[0].state.protocol;
    let _selection = choose_backend(args.common.backend, protocol)?;
    let threads = configure_threads(args.common.threads)?;
    let (memory, budget) = memory_policy(args.common.gpu_memory, args.common.gpu_memory_mib)?;
    let mut options = execution_options(
        args.common.backend,
        memory,
        threads,
        args.common.implicit_gpu_lanes_per_target.count(),
        args.common.implicit_gpu_packet_steps.count(),
        args.common.explicit_gpu_tiled_nonbonded,
        args.common.explicit_gpu_neighbor_skin_angstrom,
    );
    options.memory_budget_bytes = budget;
    options.explicit_gpu_pair_splits = args.common.explicit_gpu_pair_splits;
    if let Some(reason) = glysys_runtime::batch_unsupported_reason(protocol, &options) {
        bail!(
            "--replicas {}: the replicas cannot run batched ({reason}); resume each replica directory alone",
            args.replicas
        );
    }
    replicas::resume_batched(
        &args.output,
        checkpoints,
        system,
        options,
        threads,
        args.observables_every,
        args.trajectory,
    )
}

fn extend_benchmark_schedule(protocol: &mut SimulationProtocol) -> Result<()> {
    protocol.save_every = usize::MAX;
    if let Some(stages) = &mut protocol.stages {
        if stages.is_empty() {
            bail!("benchmark protocol has an empty explicit stage list");
        }
        let prefix_steps = stages[..stages.len() - 1]
            .iter()
            .try_fold(0usize, |sum, stage| sum.checked_add(stage.steps))
            .ok_or_else(|| anyhow::anyhow!("benchmark stage count overflow"))?;
        if prefix_steps >= glysys_dynamics::MAX_NATIVE_STEPS {
            bail!("benchmark warmup stages leave no room for a timed production stage");
        }
        stages.last_mut().unwrap().steps = glysys_dynamics::MAX_NATIVE_STEPS - prefix_steps;
    } else {
        if protocol.equilibration_steps >= glysys_dynamics::MAX_NATIVE_STEPS {
            bail!("benchmark equilibration leaves no room for production steps");
        }
        protocol.production_steps =
            glysys_dynamics::MAX_NATIVE_STEPS - protocol.equilibration_steps;
    }
    protocol
        .validate_for_native()
        .map_err(|e| anyhow::anyhow!(e.to_string()))
}

fn advance_exact_steps(session: &mut ExecutionSession, requested: usize) -> Result<usize> {
    let mut remaining = requested;
    let mut completed = 0usize;
    while remaining > 0 {
        let before = session.state().step;
        if before >= session.state().protocol.total_steps() {
            bail!("benchmark schedule ended before completing its requested window");
        }
        let count = remaining
            .min(preferred_batch_steps(session))
            .min(session.state().protocol.total_steps() - before);
        let result = pollster::block_on(session.advance(AdvanceRequest {
            steps: count,
            include_checkpoint: false,
            max_frames: Some(0),
        }))
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let advanced = result.chunk.last_step.saturating_sub(before);
        if advanced == 0 {
            bail!("benchmark session made no progress at step {before}");
        }
        completed += advanced;
        remaining = remaining.saturating_sub(advanced);
    }
    Ok(completed)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    if values.is_empty() {
        return 0.0;
    }
    if values.len().is_multiple_of(2) {
        (values[values.len() / 2 - 1] + values[values.len() / 2]) * 0.5
    } else {
        values[values.len() / 2]
    }
}

fn diagnostics_between(
    after: &ExecutionDiagnostics,
    before: &ExecutionDiagnostics,
) -> ExecutionDiagnostics {
    let mut delta = after.clone();
    for (name, value) in &mut delta.stage_timings_ms {
        *value = (*value - before.stage_timings_ms.get(name).copied().unwrap_or(0.0)).max(0.0);
    }
    delta.submission_count = after
        .submission_count
        .saturating_sub(before.submission_count);
    delta.full_state_readback_count = after
        .full_state_readback_count
        .saturating_sub(before.full_state_readback_count);
    delta.full_state_readback_bytes = after
        .full_state_readback_bytes
        .saturating_sub(before.full_state_readback_bytes);
    delta.scalar_readback_count = after
        .scalar_readback_count
        .saturating_sub(before.scalar_readback_count);
    delta.scalar_readback_bytes = after
        .scalar_readback_bytes
        .saturating_sub(before.scalar_readback_bytes);
    delta.checkpoint_write_count = after
        .checkpoint_write_count
        .saturating_sub(before.checkpoint_write_count);
    delta.reference_call_count = after
        .reference_call_count
        .saturating_sub(before.reference_call_count);
    delta.neighbor_rebuild_count =
        match (after.neighbor_rebuild_count, before.neighbor_rebuild_count) {
            (Some(after), Some(before)) => Some(after.saturating_sub(before)),
            (after, None) => after,
            (None, _) => None,
        };
    delta
}

fn benchmark(args: BenchmarkArgs) -> Result<()> {
    if args.repeats == 0 {
        bail!("--repeats must be positive");
    }
    if args.ending_checkpoint.is_some() && args.repeats != 1 {
        bail!("--ending-checkpoint requires --repeats 1");
    }
    if args
        .seconds
        .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
    {
        bail!("--seconds must be finite and positive");
    }
    if args.steps == Some(0) {
        bail!("--steps must be positive");
    }
    let system = load_system(&args.common.input)?;
    let mut checkpoint = args
        .starting_checkpoint
        .as_ref()
        .map(|path| {
            let json = fs::read_to_string(path)
                .with_context(|| format!("reading starting checkpoint {}", path.display()))?;
            RuntimeCheckpoint::decode(&json).map_err(|e| anyhow::anyhow!(e.to_string()))
        })
        .transpose()?;
    let mut protocol = if let Some(checkpoint) = &checkpoint {
        refuse_model_overrides_on_resume(&args.common)?;
        checkpoint.state.protocol.clone()
    } else {
        apply_cli_overrides(
            load_protocol(
                args.common.protocol.as_deref(),
                &args.common.gromacs_mdp,
                &system,
            )?,
            &args.common,
        )?
    };
    extend_benchmark_schedule(&mut protocol)?;
    if let Some(checkpoint) = &mut checkpoint {
        // Keep the caller's canonical coordinates, velocities, RNG and
        // model identity, but extend only this in-memory schedule so warmup
        // and timed windows cannot be truncated by a short source protocol.
        // The explicit models that hash their stage list (leap-frog, staged
        // NPT) check the checkpoint against its own schedule and re-sign it.
        if protocol.solvent == SolventModel::Explicit {
            let mut integrated = system.clone();
            glysys_dynamics::apply_mass_repartitioning(&mut integrated, &protocol)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            glysys_dynamics::explicit::reschedule(&integrated, &mut checkpoint.state, &protocol)
                .map_err(|e| anyhow::anyhow!("starting checkpoint: {e}"))?;
        } else {
            checkpoint.state.protocol = protocol.clone();
        }
    }
    let _selection = choose_backend(args.common.backend, &protocol)?;
    let threads = configure_threads(args.common.threads)?;
    let (memory, budget) = memory_policy(args.common.gpu_memory, args.common.gpu_memory_mib)?;
    let mut options = execution_options(
        args.common.backend,
        memory,
        threads,
        args.common.implicit_gpu_lanes_per_target.count(),
        args.common.implicit_gpu_packet_steps.count(),
        args.common.explicit_gpu_tiled_nonbonded,
        args.common.explicit_gpu_neighbor_skin_angstrom,
    );
    options.memory_budget_bytes = budget;
    options.explicit_gpu_pair_splits = args.common.explicit_gpu_pair_splits;
    options.profile_gpu_timing = matches!(args.profile_timing, BenchmarkTiming::Gpu);

    let initial_setup = Instant::now();
    let canonical = if let Some(checkpoint) = checkpoint {
        checkpoint
    } else {
        let initial = construct(system.clone(), protocol, options.clone())?;
        initial
            .checkpoint()
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
    };
    let initial_setup_seconds = initial_setup.elapsed().as_secs_f64();
    if args.replicas == 0 {
        bail!("--replicas must be positive");
    }
    if args.replicas > 1 {
        if args.repeats != 1 || args.ending_checkpoint.is_some() {
            bail!("--replicas takes one repeat and no ending checkpoint");
        }
        let protocol = canonical.state.protocol.clone();
        if batched_replicas(args.replica_execution, &protocol, &options, args.replicas)? {
            let copies = replicas::benchmark_copies(&system, &canonical, args.replicas);
            let mut result = replicas::benchmark_batched(
                &system,
                copies,
                options,
                args.warmup_steps,
                args.seconds.map(std::time::Duration::from_secs_f64),
                args.steps.unwrap_or(100),
            )?;
            if let Some(object) = result.as_object_mut() {
                object.extend([
                    ("schemaVersion".into(), serde_json::json!(1)),
                    ("atoms".into(), serde_json::json!(system.atom_count())),
                    ("threads".into(), serde_json::json!(threads)),
                    ("requestedBackend".into(), serde_json::json!(args.common.backend)),
                    ("durationSeconds".into(), serde_json::json!(args.seconds)),
                    ("initialSetupSeconds".into(), serde_json::json!(initial_setup_seconds)),
                    ("protocol".into(), serde_json::json!(protocol)),
                    ("modelVersion".into(), serde_json::json!(canonical.state.model_version)),
                    (
                        "outputPolicy".into(),
                        serde_json::json!("coordinate frames suppressed; full-state synchronization of every replica at each native advance boundary"),
                    ),
                ]);
            }
            let json = serde_json::to_vec_pretty(&result)?;
            if let Some(path) = &args.json_output {
                fs::write(path, &json)
                    .with_context(|| format!("writing benchmark JSON {}", path.display()))?;
            }
            println!("{}", String::from_utf8(json).expect("JSON is UTF-8"));
            return Ok(());
        }
        return benchmark_replicas(
            &args,
            &system,
            canonical,
            options,
            threads,
            initial_setup_seconds,
        );
    }
    let fixed_steps = args.steps.unwrap_or(100);
    let mut records = Vec::with_capacity(args.repeats);
    let mut total_restore_seconds = 0.0;
    for repeat in 0..args.repeats {
        let restore_started = Instant::now();
        let mut session = pollster::block_on(ExecutionSession::from_checkpoint(
            system.clone(),
            canonical.clone(),
            options.clone(),
        ))
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let restore_seconds = restore_started.elapsed().as_secs_f64();
        total_restore_seconds += restore_seconds;
        let warmup_completed = advance_exact_steps(&mut session, args.warmup_steps)?;
        let diagnostics_before_measurement = session.diagnostics().clone();
        let initial_step = session.state().step;
        let simulation_started = Instant::now();
        let measured_steps = if let Some(seconds) = args.seconds {
            let duration = std::time::Duration::from_secs_f64(seconds);
            let mut completed = 0usize;
            let mut measured_steps_per_second = None;
            while simulation_started.elapsed() < duration {
                let before = session.state().step;
                if before >= session.state().protocol.total_steps() {
                    bail!("starting checkpoint schedule ended during timed benchmark");
                }
                let elapsed_seconds = simulation_started.elapsed().as_secs_f64();
                let count = timed_benchmark_batch_steps(
                    preferred_batch_steps(&session)
                        .min(session.state().protocol.total_steps() - before),
                    elapsed_seconds,
                    args.seconds.unwrap_or_default(),
                    measured_steps_per_second,
                );
                let packet_started = Instant::now();
                let result = pollster::block_on(session.advance(AdvanceRequest {
                    steps: count,
                    include_checkpoint: false,
                    max_frames: Some(0),
                }))
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                let advanced = result.chunk.last_step.saturating_sub(before);
                if advanced == 0 {
                    bail!("timed benchmark made no progress at step {before}");
                }
                completed += advanced;
                let packet_seconds = packet_started.elapsed().as_secs_f64();
                if packet_seconds > 0.0 {
                    let observed = advanced as f64 / packet_seconds;
                    measured_steps_per_second = Some(match measured_steps_per_second {
                        Some(previous) => 0.5 * previous + 0.5 * observed,
                        None => observed,
                    });
                }
            }
            completed
        } else {
            advance_exact_steps(&mut session, fixed_steps)?
        };
        if let Some(path) = args.ending_checkpoint.as_ref() {
            let checkpoint = session
                .checkpoint()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, serde_json::to_vec(&checkpoint)?)?;
        }
        let simulation_seconds = simulation_started.elapsed().as_secs_f64();
        let simulated_ps = measured_steps as f64 * session.state().protocol.timestep_fs * 0.001;
        let measured_diagnostics =
            diagnostics_between(session.diagnostics(), &diagnostics_before_measurement);
        records.push(serde_json::json!({
            "repeat": repeat + 1,
            "backend": session.diagnostics().actual_backend,
            "fallbackReason": session.diagnostics().fallback_reason,
            "startStep": initial_step,
            "warmupSteps": warmup_completed,
            "steps": measured_steps,
            "timestepFs": session.state().protocol.timestep_fs,
            "simulatedPs": simulated_ps,
            "restoreSeconds": restore_seconds,
            "simulationSeconds": simulation_seconds,
            "stepsPerSecond": measured_steps as f64 / simulation_seconds.max(f64::MIN_POSITIVE),
            "psPerDay": simulated_ps / simulation_seconds.max(f64::MIN_POSITIVE) * 86400.0,
            "nsPerDay": simulated_ps / 1000.0 / simulation_seconds.max(f64::MIN_POSITIVE) * 86400.0,
            "diagnostics": measured_diagnostics,
        }));
    }
    let mut rates: Vec<f64> = records
        .iter()
        .filter_map(|record| record["nsPerDay"].as_f64())
        .collect();
    let median_ns_per_day = median(&mut rates);
    let result = serde_json::json!({
        "schemaVersion": 1,
        "atoms": system.atom_count(),
        "threads": threads,
        "requestedBackend": args.common.backend,
        "warmupSteps": args.warmup_steps,
        "fixedSteps": args.steps,
        "durationSeconds": args.seconds,
        "repeats": records,
        "medianNsPerDay": median_ns_per_day,
        "initialSetupSeconds": initial_setup_seconds,
        "meanRestoreSeconds": total_restore_seconds / args.repeats as f64,
        "profileTiming": args.profile_timing,
        "gpuStageTimingStatus": records.iter().find_map(|record| {
            record["diagnostics"]["gpuStageTimingStatus"].as_str()
        }).unwrap_or("not-requested"),
        "startingCheckpoint": args.starting_checkpoint,
        "protocol": canonical.state.protocol,
        "modelVersion": canonical.state.model_version,
        "velocityConvention": canonical.state.velocity_convention,
        "outputPolicy": "coordinate frames suppressed; full-state synchronization occurs at each native advance boundary",
    });
    let json = serde_json::to_vec_pretty(&result)?;
    if let Some(path) = args.json_output {
        fs::write(&path, &json)
            .with_context(|| format!("writing benchmark JSON {}", path.display()))?;
    }
    println!("{}", String::from_utf8(json).expect("JSON is UTF-8"));
    Ok(())
}

/// `benchmark --replicas N`: N sessions restored from the same starting
/// state on one GPU context, one thread each. After its warmup every thread
/// waits for the others, then all advance through the same wall-clock window
/// (or the same number of steps); the aggregate is the simulated time of all
/// replicas over the time from the common start to the last finish.
fn benchmark_replicas(
    args: &BenchmarkArgs,
    system: &ParameterizedSystem,
    canonical: RuntimeCheckpoint,
    options: ExecutionOptions,
    threads: usize,
    initial_setup_seconds: f64,
) -> Result<()> {
    if args.repeats != 1 || args.ending_checkpoint.is_some() {
        bail!("--replicas takes one repeat and no ending checkpoint");
    }
    let replicas = args.replicas;
    let context = shared_replica_context(&options);
    let restore_started = Instant::now();
    let mut sessions = Vec::with_capacity(replicas);
    for copy in replicas::benchmark_copies(system, &canonical, replicas) {
        sessions.push(
            pollster::block_on(ExecutionSession::from_checkpoint_with_context(
                system.clone(),
                copy,
                options.clone(),
                context.clone(),
            ))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?,
        );
    }
    let restore_seconds = restore_started.elapsed().as_secs_f64();
    let barrier = std::sync::Barrier::new(replicas);
    let window = args.seconds.map(std::time::Duration::from_secs_f64);
    let fixed_steps = args.steps.unwrap_or(100);
    let common_start = std::sync::OnceLock::<Instant>::new();
    let records: Vec<Result<serde_json::Value>> = std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .into_iter()
            .enumerate()
            .map(|(replica, mut session)| {
                let barrier = &barrier;
                let common_start = &common_start;
                scope.spawn(move || -> Result<serde_json::Value> {
                    let warmup = advance_exact_steps(&mut session, args.warmup_steps);
                    // Every thread reaches the barrier, also after a failed
                    // warmup, so that no other thread waits forever.
                    barrier.wait();
                    let warmup = warmup?;
                    let start = *common_start.get_or_init(Instant::now);
                    let initial_step = session.state().step;
                    let steps = if let Some(window) = window {
                        // Batches sized to end near the window, as for one
                        // replica.
                        let mut completed = 0usize;
                        let mut rate = None;
                        while start.elapsed() < window {
                            let elapsed = start.elapsed().as_secs_f64();
                            let batch = timed_benchmark_batch_steps(
                                preferred_batch_steps(&session),
                                elapsed,
                                window.as_secs_f64(),
                                rate,
                            );
                            let packet = Instant::now();
                            let advanced = advance_exact_steps(&mut session, batch)?;
                            completed += advanced;
                            let observed =
                                advanced as f64 / packet.elapsed().as_secs_f64().max(1e-9);
                            rate = Some(rate.map_or(observed, |r: f64| 0.5 * r + 0.5 * observed));
                        }
                        completed
                    } else {
                        advance_exact_steps(&mut session, fixed_steps)?
                    };
                    let seconds = start.elapsed().as_secs_f64();
                    let simulated_ps =
                        steps as f64 * session.state().protocol.timestep_fs * 0.001;
                    Ok(serde_json::json!({
                        "replica": replica + 1,
                        "backend": session.diagnostics().actual_backend,
                        "fallbackReason": session.diagnostics().fallback_reason,
                        "startStep": initial_step,
                        "warmupSteps": warmup,
                        "steps": steps,
                        "simulatedPs": simulated_ps,
                        "secondsFromCommonStart": seconds,
                        "nsPerDay": simulated_ps / 1000.0 / seconds.max(f64::MIN_POSITIVE) * 86400.0,
                    }))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("replica thread panicked")))
            })
            .collect()
    });
    let records: Vec<serde_json::Value> = records.into_iter().collect::<Result<_>>()?;
    let total_ps: f64 = records
        .iter()
        .filter_map(|record| record["simulatedPs"].as_f64())
        .sum();
    let wall = records
        .iter()
        .filter_map(|record| record["secondsFromCommonStart"].as_f64())
        .fold(0.0, f64::max);
    let mut rates: Vec<f64> = records
        .iter()
        .filter_map(|record| record["nsPerDay"].as_f64())
        .collect();
    let result = serde_json::json!({
        "schemaVersion": 1,
        "atoms": system.atom_count(),
        "threads": threads,
        "replicas": replicas,
        "replicaExecution": "one GPU context (device and queue) shared by all replicas; one host thread per replica, each submitting its own command buffers",
        "requestedBackend": args.common.backend,
        "warmupSteps": args.warmup_steps,
        "fixedSteps": args.steps,
        "durationSeconds": args.seconds,
        "replicaRecords": records,
        "aggregateNsPerDay": total_ps / 1000.0 / wall.max(f64::MIN_POSITIVE) * 86400.0,
        "medianReplicaNsPerDay": median(&mut rates),
        "initialSetupSeconds": initial_setup_seconds,
        "restoreSeconds": restore_seconds,
        "protocol": canonical.state.protocol,
        "modelVersion": canonical.state.model_version,
        "outputPolicy": "coordinate frames suppressed; full-state synchronization occurs at each native advance boundary",
    });
    let json = serde_json::to_vec_pretty(&result)?;
    if let Some(path) = &args.json_output {
        fs::write(path, &json)
            .with_context(|| format!("writing benchmark JSON {}", path.display()))?;
    }
    println!("{}", String::from_utf8(json).expect("JSON is UTF-8"));
    Ok(())
}

#[cfg(test)]
mod hmr_cli_tests {
    use super::*;
    use glysys_dynamics::{
        ConstraintModel, ElectrostaticsModel, Ensemble, PressureCoupling, Thermostat,
        ThermostatGroup,
    };

    fn common(extra: &[&str]) -> CommonArgs {
        let mut args = vec!["glysys-md", "run", "--input", "in", "--output", "out"];
        args.extend_from_slice(extra);
        let Command::Run(run) = Cli::try_parse_from(args).unwrap().command else {
            panic!("parsed as another command");
        };
        run.common
    }

    fn langevin() -> SimulationProtocol {
        SimulationProtocol {
            solvent: glysys_dynamics::SolventModel::Explicit,
            constraints: ConstraintModel::Settle,
            thermostat: Thermostat::Langevin,
            cutoff_angstrom: Some(9.0),
            rf_dielectric: Some(78.5),
            ..Default::default()
        }
    }

    /// The GOTW recipe's integrator: leap-frog with Nose-Hoover and
    /// Parrinello-Rahman.
    fn leapfrog() -> SimulationProtocol {
        let group = |name: &str| ThermostatGroup {
            name: name.into(),
            tau_ps: 1.0,
            reference_temperature_k: 300.0,
        };
        SimulationProtocol {
            thermostat: Thermostat::NoseHoover,
            electrostatics: ElectrostaticsModel::Pme,
            equilibration_ensemble: Ensemble::Nvt,
            production_ensemble: Ensemble::Npt,
            pressure_coupling: PressureCoupling::ParrinelloRahman,
            pressure_tau_ps: Some(5.0),
            pressure_compressibility_bar_inverse: vec![4.5e-5],
            thermostat_groups: vec![group("WAT"), group("System_&_!WAT")],
            com_mode: Some("linear".into()),
            com_groups: vec!["WAT".into(), "System_&_!WAT".into()],
            dispersion_correction: true,
            rf_dielectric: None,
            ..langevin()
        }
    }

    /// `--hmr` follows GROMACS' rule (water too) for the leap-frog
    /// integrator above 2 fs and ParmEd's otherwise; `--hmr-water` decides
    /// it either way.
    #[test]
    fn run_time_repartitioning_takes_the_water_for_leapfrog_above_2_fs() {
        let resolved = |protocol: SimulationProtocol, extra: &[&str]| {
            let protocol = apply_cli_overrides(protocol, &common(extra)).unwrap();
            (
                protocol.mass_repartition_factor,
                protocol.mass_repartition_water,
            )
        };
        let four = ["--hmr", "--timestep-fs", "4"];
        assert_eq!(resolved(leapfrog(), &four), (Some(3.0), true));
        assert_eq!(resolved(leapfrog(), &["--hmr"]), (Some(3.0), false));
        assert_eq!(resolved(langevin(), &four), (Some(3.0), false));
        let mut lf_middle = langevin();
        lf_middle.langevin_discretization = glysys_dynamics::LangevinDiscretization::LfMiddle;
        assert_eq!(resolved(lf_middle, &four), (Some(3.0), false));
        // the explicit choice wins, in both directions
        let mut off = four.to_vec();
        off.extend(["--hmr-water", "false"]);
        assert_eq!(resolved(leapfrog(), &off), (Some(3.0), false));
        assert_eq!(
            resolved(langevin(), &["--hmr", "--timestep-fs", "4", "--hmr-water"]),
            (Some(3.0), true)
        );
        assert_eq!(
            resolved(leapfrog(), &["--hmr", "2.5", "--timestep-fs", "4"]),
            (Some(2.5), true)
        );
        // without --hmr nothing is repartitioned, and --hmr-water needs it
        assert_eq!(resolved(leapfrog(), &["--timestep-fs", "2"]), (None, false));
        let mut args = vec!["glysys-md", "run", "--input", "in", "--output", "out"];
        args.extend(["--hmr-water"]);
        assert!(Cli::try_parse_from(args).is_err());
    }
}

#[cfg(test)]
mod replica_tests {
    use super::*;

    /// `run --replicas 2` on the CPU: one directory per replica, seeds
    /// counted up from the protocol's, independent trajectories.
    #[test]
    fn replicas_run_in_their_own_directories_with_consecutive_seeds() {
        let system = glysys::SystemBuilder::new(glysys::BuildOptions {
            add_water: false,
            add_ions: false,
            ..Default::default()
        })
        .unwrap()
        .prepare_pdb_str(include_str!("../../../tests/fixtures/dipeptide.pdb"))
        .unwrap();
        let input = tempfile::tempdir().unwrap();
        system.write_bundle(input.path()).unwrap();
        let output = tempfile::tempdir().unwrap();
        let out = output.path().join("replicas");
        let cli = Cli::try_parse_from([
            "glysys-md",
            "run",
            "--input",
            input.path().to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
            "--backend",
            "cpu",
            "--threads",
            "1",
            "--minimization-iterations",
            "0",
            "--steps",
            "20",
            "--seed",
            "41",
            "--replicas",
            "2",
        ])
        .unwrap();
        let Command::Run(args) = cli.command else {
            panic!("parsed as another command");
        };
        run(args).unwrap();
        let read = |replica: &str| -> RuntimeCheckpoint {
            let json = fs::read_to_string(out.join(replica).join("checkpoint.json")).unwrap();
            RuntimeCheckpoint::decode(&json).unwrap()
        };
        let (first, second) = (read("replica-001"), read("replica-002"));
        assert_eq!(first.state.step, 20);
        assert_eq!(second.state.step, 20);
        assert_eq!(first.state.protocol.seed, 41);
        assert_eq!(second.state.protocol.seed, 42);
        assert_ne!(first.state.velocities, second.state.velocities);
        assert_eq!(replica_directory(&out, 9), out.join("replica-010"));
    }
}

#[cfg(test)]
mod scheduling_tests {
    use super::*;

    #[test]
    fn duration_benchmark_uses_a_short_probe_then_adapts_to_remaining_time() {
        assert_eq!(timed_benchmark_batch_steps(2500, 0.0, 5.0, None), 8);
        assert_eq!(
            timed_benchmark_batch_steps(2500, 0.0, 5.0, Some(100.0)),
            450
        );
        assert_eq!(
            timed_benchmark_batch_steps(2500, 4.5, 5.0, Some(1000.0)),
            450
        );
        assert_eq!(
            timed_benchmark_batch_steps(128, 4.5, 5.0, Some(1000.0)),
            128
        );
        assert_eq!(timed_benchmark_batch_steps(2500, 4.5, 5.0, Some(0.0)), 8);
    }

    #[test]
    fn artificial_128_step_backend_hits_exact_checkpoint_and_frame_steps() {
        let protocol = SimulationProtocol {
            equilibration_steps: 0,
            production_steps: 5000,
            save_every: 2500,
            ..Default::default()
        };
        let mut step = 0usize;
        let mut checkpoints = Vec::new();
        while step < protocol.total_steps() {
            let request = scheduled_advance_limit(&protocol, step, 128, 2500, None);
            assert!(request <= 128, "artificial backend cap must be respected");
            step += request;
            if checkpoint_due_at(&protocol, step, 2500) {
                checkpoints.push(step);
            }
        }
        assert_eq!(checkpoints, [2500, 5000]);
    }

    #[test]
    fn partial_backend_advances_do_not_checkpoint_before_actual_boundary() {
        let protocol = SimulationProtocol {
            equilibration_steps: 0,
            production_steps: 2600,
            save_every: 500,
            ..Default::default()
        };
        assert_eq!(scheduled_advance_limit(&protocol, 2499, 128, 2500, None), 1);
        assert!(!checkpoint_due_at(&protocol, 2499, 2500));
        assert!(checkpoint_due_at(&protocol, 2500, 2500));
        assert!(checkpoint_due_at(&protocol, 2600, 2500));

        let mut step = 2464usize;
        let mut reached = Vec::new();
        while step < 2600 {
            let requested = scheduled_advance_limit(&protocol, step, 128, 2500, None);
            // Simulate a backend that may return a shorter committed chunk.
            step += requested.min(17);
            if checkpoint_due_at(&protocol, step, 2500) {
                reached.push(step);
            }
        }
        assert_eq!(reached, [2500, 2600]);
    }

    #[test]
    fn stage_boundary_limits_scheduling_and_resume_before_boundary() {
        let protocol = SimulationProtocol {
            equilibration_steps: 0,
            production_steps: 3000,
            save_every: 1000,
            stages: Some(vec![
                glysys_dynamics::SimulationStage {
                    id: "stage-a".into(),
                    ensemble: Ensemble::Nvt,
                    steps: 127,
                    barostat_adaptation: false,
                },
                glysys_dynamics::SimulationStage {
                    id: "stage-b".into(),
                    ensemble: Ensemble::Nvt,
                    steps: 2873,
                    barostat_adaptation: false,
                },
            ]),
            ..Default::default()
        };
        assert_eq!(scheduled_advance_limit(&protocol, 126, 128, 2500, None), 1);
        assert!(checkpoint_due_at(&protocol, 127, 2500));
        assert_eq!(scheduled_advance_limit(&protocol, 2999, 128, 2500, None), 1);
        assert!(checkpoint_due_at(&protocol, 3000, 2500));
    }

    #[test]
    fn scalar_observable_interval_is_an_exact_advance_boundary() {
        let protocol = SimulationProtocol {
            equilibration_steps: 0,
            production_steps: 2600,
            save_every: 2500,
            ..Default::default()
        };
        assert_eq!(
            scheduled_advance_limit(&protocol, 95, 128, 2500, Some(100)),
            5
        );
        assert_eq!(
            scheduled_advance_limit(&protocol, 100, 128, 2500, Some(100)),
            100
        );
    }

    #[test]
    fn benchmark_schedule_extends_only_the_in_memory_production_window() {
        let mut protocol = SimulationProtocol {
            solvent: SolventModel::Implicit,
            constraints: glysys_dynamics::ConstraintModel::HBonds,
            thermostat: glysys_dynamics::Thermostat::Langevin,
            langevin_discretization: glysys_dynamics::LangevinDiscretization::LfMiddle,
            timestep_fs: 2.0,
            equilibration_steps: 4000,
            production_steps: 150_000,
            save_every: 2500,
            ..Default::default()
        };
        let saved = protocol.clone();
        extend_benchmark_schedule(&mut protocol).unwrap();
        assert_eq!(protocol.equilibration_steps, 4000);
        assert_eq!(
            protocol.production_steps,
            glysys_dynamics::MAX_NATIVE_STEPS - 4000
        );
        assert_eq!(protocol.save_every, usize::MAX);
        assert_eq!(saved.production_steps, 150_000);
        assert_eq!(saved.save_every, 2500);
    }
}
