//! Molecular-mechanics energies and gradients for parameterized GlySys systems.

pub mod alchemical;
pub mod cmap;
pub mod geometry;
pub mod grid;
pub mod hydration;
pub mod implicit_cluster;
mod obc2;
pub mod pbc;
pub mod pbc_cluster;
pub mod pme;
pub mod prior;
pub mod scoring;

/// Number of workers available to the shared CPU evaluator. Native builds
/// use the Rayon pool; portable browser WASM reports one unless the caller
/// initializes a shared-memory Rayon pool explicitly.
pub fn cpu_thread_count() -> usize {
    rayon::current_num_threads()
}

use std::collections::{BTreeMap, HashMap};

use glysys::{Atom, ParameterizedSystem, Vec3};
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

const COULOMB_KCAL_ANGSTROM: f64 = 332.063_713_299;

pub type Result<T> = std::result::Result<T, EnergyError>;

#[derive(Debug, thiserror::Error)]
pub enum EnergyError {
    #[error("expected {expected} coordinates, received {received}")]
    CoordinateCount { expected: usize, received: usize },
    #[error("coordinates contain a non-finite value")]
    NonFiniteCoordinate,
    #[error("invalid energy configuration: {0}")]
    InvalidConfiguration(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EnergyComponents {
    pub bonds: f64,
    pub angles: f64,
    pub proper_torsions: f64,
    pub improper_torsions: f64,
    pub van_der_waals: f64,
    pub electrostatics: f64,
    pub generalized_born: f64,
    pub surface_area: f64,
    pub restraints: f64,
    /// Homogeneous long-range Lennard-Jones correction used by periodic
    /// constant-pressure protocols. It is kept separate so reports can
    /// distinguish the cutoff energy from its volume-dependent correction.
    #[serde(default)]
    pub dispersion_correction: f64,
    /// ff19SB's CMAP corrections of the backbone torsions (absent from the
    /// serialized form when zero, as for every system without CMAP terms).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cmap: f64,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

/// The energy quantity used by a structure-selection workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyScoringMode {
    /// All bonded, nonbonded, restraint, and optional implicit-solvent terms.
    Full,
    /// Protein--glycan cross Lennard-Jones and Coulomb terms only.
    ProteinGlycanInteraction,
}

/// Cross nonbonded terms between two disjoint atom groups, in kcal/mol.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InteractionEnergyComponents {
    pub van_der_waals: f64,
    pub electrostatics: f64,
}

/// One parameterized torsion contribution, retained for downstream
/// per-linkage diagnostics. Multiple Fourier terms on the same four atoms
/// are returned separately and must be summed by the caller when desired.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TorsionEnergyContribution {
    pub atoms: [usize; 4],
    pub energy: f64,
    pub improper: bool,
}

impl InteractionEnergyComponents {
    pub fn total(self) -> f64 {
        self.van_der_waals + self.electrostatics
    }
}

/// A reusable atom-group mask for energy decomposition and fixed/movable
/// selections. Masks are deliberately topology-bound and cannot be resized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomGroupMask {
    members: Vec<bool>,
}

impl AtomGroupMask {
    pub fn none(atom_count: usize) -> Self {
        Self {
            members: vec![false; atom_count],
        }
    }

    pub fn from_indices(atom_count: usize, indices: impl IntoIterator<Item = usize>) -> Self {
        let mut result = Self::none(atom_count);
        for index in indices {
            if let Some(member) = result.members.get_mut(index) {
                *member = true;
            }
        }
        result
    }

    pub fn contains(&self, atom: usize) -> bool {
        self.members.get(atom).copied().unwrap_or(false)
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        !self.members.iter().any(|member| *member)
    }

    pub fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.members
            .iter()
            .enumerate()
            .filter_map(|(index, member)| member.then_some(index))
    }
}

impl EnergyComponents {
    pub fn total(self) -> f64 {
        self.bonds
            + self.angles
            + self.proper_torsions
            + self.improper_torsions
            + self.van_der_waals
            + self.electrostatics
            + self.generalized_born
            + self.surface_area
            + self.restraints
            + self.dispersion_correction
            + self.cmap
    }
}

#[derive(Debug, Clone)]
pub struct EnergyResult {
    pub components: EnergyComponents,
    pub gradients: Option<Vec<Vec3>>,
}

impl EnergyResult {
    pub fn total(&self) -> f64 {
        self.components.total()
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HarmonicRestraint {
    pub atom: usize,
    pub reference: Vec3,
    pub force: f64,
}

/// Interface for implicit-solvent energy models.
pub trait SolventModel: Send + Sync {
    fn components(&self, atoms: &[Atom], coordinates: &[Vec3]) -> (f64, f64);
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Obc2Options {
    pub solute_dielectric: f64,
    pub solvent_dielectric: f64,
    pub probe_radius: f64,
    pub surface_tension: f64,
}

impl Default for Obc2Options {
    fn default() -> Self {
        Self {
            solute_dielectric: 1.0,
            solvent_dielectric: 78.5,
            probe_radius: 1.4,
            surface_tension: 0.00542,
        }
    }
}

impl SolventModel for Obc2Options {
    fn components(&self, atoms: &[Atom], coordinates: &[Vec3]) -> (f64, f64) {
        let born = obc2_born_radii(atoms, coordinates);
        let dielectric = 1.0 / self.solute_dielectric - 1.0 / self.solvent_dielectric;
        let (polar, surface) = if atoms.len() >= 128 {
            let polar_rows: Vec<f64> = (0..atoms.len())
                .into_par_iter()
                .map(|first| {
                    let mut row = 0.0;
                    for second in first..atoms.len() {
                        let distance2 = if first == second {
                            0.0
                        } else {
                            squared_distance(coordinates[first], coordinates[second])
                        };
                        let denominator = (distance2
                            + born[first]
                                * born[second]
                                * (-distance2 / (4.0 * born[first] * born[second])).exp())
                        .sqrt()
                        .max(1.0e-8);
                        let factor = if first == second { 0.5 } else { 1.0 };
                        row -= factor
                            * COULOMB_KCAL_ANGSTROM
                            * dielectric
                            * atoms[first].charge()
                            * atoms[second].charge()
                            / denominator;
                    }
                    row
                })
                .collect();
            let surface_rows: Vec<f64> = atoms
                .par_iter()
                .zip(&born)
                .map(|(atom, born)| {
                    let radius = atom.gb_radius();
                    4.0 * std::f64::consts::PI
                        * self.surface_tension
                        * (radius + self.probe_radius).powi(2)
                        * (radius / born).powi(6)
                })
                .collect();
            (polar_rows.into_iter().sum(), surface_rows.into_iter().sum())
        } else {
            let mut polar = 0.0;
            for first in 0..atoms.len() {
                for second in first..atoms.len() {
                    let distance2 = if first == second {
                        0.0
                    } else {
                        squared_distance(coordinates[first], coordinates[second])
                    };
                    let denominator = (distance2
                        + born[first]
                            * born[second]
                            * (-distance2 / (4.0 * born[first] * born[second])).exp())
                    .sqrt()
                    .max(1.0e-8);
                    let factor = if first == second { 0.5 } else { 1.0 };
                    polar -= factor
                        * COULOMB_KCAL_ANGSTROM
                        * dielectric
                        * atoms[first].charge()
                        * atoms[second].charge()
                        / denominator;
                }
            }
            let surface = atoms
                .iter()
                .zip(&born)
                .map(|(atom, born)| {
                    let radius = atom.gb_radius();
                    4.0 * std::f64::consts::PI
                        * self.surface_tension
                        * (radius + self.probe_radius).powi(2)
                        * (radius / born).powi(6)
                })
                .sum();
            (polar, surface)
        };
        (polar, surface)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct EnergyOptions {
    pub cutoff: Option<f64>,
    pub dielectric: f64,
    pub obc2: Option<Obc2Options>,
    pub gradient_step: f64,
    pub restraints: Vec<HarmonicRestraint>,
}

impl Default for EnergyOptions {
    fn default() -> Self {
        Self {
            cutoff: None,
            dielectric: 1.0,
            obc2: Some(Obc2Options::default()),
            gradient_step: 1.0e-5,
            restraints: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomSelection {
    movable: Vec<bool>,
}

impl AtomSelection {
    pub fn all(atom_count: usize) -> Self {
        Self {
            movable: vec![true; atom_count],
        }
    }

    pub fn none(atom_count: usize) -> Self {
        Self {
            movable: vec![false; atom_count],
        }
    }

    pub fn from_indices(atom_count: usize, indices: impl IntoIterator<Item = usize>) -> Self {
        let mut selection = Self::none(atom_count);
        for index in indices {
            if let Some(value) = selection.movable.get_mut(index) {
                *value = true;
            }
        }
        selection
    }

    pub fn is_movable(&self, atom: usize) -> bool {
        self.movable.get(atom).copied().unwrap_or(false)
    }

    pub fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.movable
            .iter()
            .enumerate()
            .filter_map(|(index, movable)| movable.then_some(index))
    }
}

/// Reusable evaluator with immutable topology and configurable movable atoms.
/// Whether the torsion energy takes its angle from the gradient formulation instead of computing it
/// again (`GLYSYS_FUSED_TORSION_ANGLE`). Off by default: it changes the last bits of every torsion.
fn fused_torsion_angle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GLYSYS_FUSED_TORSION_ANGLE").is_some())
}

/// Largest system whose cutoff-free pairs and their constants are kept between
/// calls (64 bytes a pair, 256 MB here). A docking search evaluates one glycan
/// millions of times; a 12,000-atom glycoprotein is evaluated once, and its
/// list ran a WebAssembly module out of its 4 GiB.
const CACHED_PAIR_ATOMS: usize = 2_900;

fn caches_pairs(atoms: usize) -> bool {
    atoms <= CACHED_PAIR_ATOMS
}

/// The non-bonded constants of one atom pair: fixed by the two atoms' parameters, so they are
/// computed once per pair rather than on every energy call.
#[derive(Clone, Copy)]
struct PairConstants {
    scee: f64,
    scnb: f64,
    sigma: f64,
    epsilon: f64,
    charges: f64,
}

pub struct EnergyEvaluator<'a> {
    system: std::borrow::Cow<'a, ParameterizedSystem>,
    options: EnergyOptions,
    selection: AtomSelection,
    one_four: HashMap<(usize, usize), (f64, f64)>,
    active_terms_only: bool,
    /// CMAP grids of an ff19SB system.
    cmap: Option<cmap::CmapTables>,
    /// The non-bonded pair list of the cutoff-free path, which depends only on the topology.
    /// Rebuilding it per call cost a docking search more than the interactions themselves.
    pairs: std::sync::OnceLock<Vec<(u32, u32, f64, f64)>>,
    /// The same list for the selected-atoms path without a cutoff, where the visited pairs likewise
    /// depend only on the topology and the selection (see `active_pair_list`).
    active_pairs: std::sync::OnceLock<Vec<(u32, u32, f64, f64)>>,
    /// Per-pair constants of `pairs`, in the same order (see `PairConstants`).
    pair_constants: std::sync::OnceLock<Vec<PairConstants>>,
    /// `pairs` and their constants laid out column by column when every pair is uncharged (`None`
    /// otherwise), for the vectorised loop of `total_and_gradient_into` (see `NeutralPairs`).
    neutral_pairs: std::sync::OnceLock<Option<NeutralPairs>>,
    /// Rigid fragments of a search that moves only rigid bodies and torsions (`with_rigid_fragments`).
    rigid: Option<RigidFragments>,
}

/// See [`EnergyEvaluator::with_rigid_fragments`].
struct RigidFragments {
    /// fragment of every atom: atoms of one fragment never move relative to each other
    fragment: Vec<u32>,
    /// the terms left out, at the system's own coordinates
    constant: f64,
}

/// The cutoff-free pair list of an evaluator whose pairs all have a zero charge product (the neutral
/// glycan a grid search scores), as columns: the atoms, and the three constants the Lennard-Jones term
/// reads. Columns let the per-pair arithmetic run two pairs per SIMD instruction, which a list of
/// structs with an atom lookup in the middle does not.
struct NeutralPairs {
    first: Vec<u32>,
    second: Vec<u32>,
    sigma: Vec<f64>,
    epsilon: Vec<f64>,
    scnb: Vec<f64>,
    /// Every `scnb` is 1 (GLYCAM scales no 1-4 Lennard-Jones term): dividing by it and multiplying by
    /// it are then exact identities, so the loop skips both and gives the same bits.
    unit_scnb: bool,
}

/// Pairs per block of the vectorised pair loop: the block's columns stay in the first-level cache
/// between its three passes.
const PAIR_BLOCK: usize = 256;

/// Per-thread columns of one block of the vectorised pair loop.
struct PairBlock {
    dx: [f64; PAIR_BLOCK],
    dy: [f64; PAIR_BLOCK],
    dz: [f64; PAIR_BLOCK],
    energy: [f64; PAIR_BLOCK],
    scale: [f64; PAIR_BLOCK],
}

struct InteractionKernel<'a> {
    radii2: &'a [f64],
    sigmas: &'a [f64],
    epsilons: &'a [f64],
    charges: &'a [f64],
}

impl WithSimd for InteractionKernel<'_> {
    type Output = InteractionEnergyComponents;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (radii, radii_tail) = S::as_simd_f64s(self.radii2);
        let (sigmas, sigmas_tail) = S::as_simd_f64s(self.sigmas);
        let (epsilons, epsilons_tail) = S::as_simd_f64s(self.epsilons);
        let (charges, charges_tail) = S::as_simd_f64s(self.charges);
        let mut vdw = simd.splat_f64s(0.0);
        let mut coulomb = simd.splat_f64s(0.0);
        let two = simd.splat_f64s(2.0);
        for (((radius2, sigma), epsilon), charge) in
            radii.iter().zip(sigmas).zip(epsilons).zip(charges)
        {
            let radius = simd.sqrt_f64s(*radius2);
            let ratio = simd.div_f64s(*sigma, radius);
            let ratio2 = simd.mul_f64s(ratio, ratio);
            let ratio6 = simd.mul_f64s(simd.mul_f64s(ratio2, ratio2), ratio2);
            let shape = simd.sub_f64s(simd.mul_f64s(ratio6, ratio6), simd.mul_f64s(two, ratio6));
            vdw = simd.add_f64s(vdw, simd.mul_f64s(*epsilon, shape));
            coulomb = simd.add_f64s(coulomb, simd.div_f64s(*charge, radius));
        }
        let mut result = InteractionEnergyComponents {
            van_der_waals: simd.reduce_sum_f64s(vdw),
            electrostatics: simd.reduce_sum_f64s(coulomb),
        };
        for (((radius2, sigma), epsilon), charge) in radii_tail
            .iter()
            .zip(sigmas_tail)
            .zip(epsilons_tail)
            .zip(charges_tail)
        {
            let radius = radius2.sqrt();
            let ratio6 = (sigma / radius).powi(6);
            result.van_der_waals += epsilon * (ratio6 * ratio6 - 2.0 * ratio6);
            result.electrostatics += charge / radius;
        }
        result
    }
}

impl<'a> EnergyEvaluator<'a> {
    pub fn new(system: &'a ParameterizedSystem, options: EnergyOptions) -> Result<Self> {
        if options.dielectric <= 0.0
            || options.cutoff.is_some_and(|cutoff| cutoff <= 0.0)
            || options.gradient_step <= 0.0
        {
            return Err(EnergyError::InvalidConfiguration(
                "dielectric, cutoff, and gradient step must be positive".into(),
            ));
        }
        let one_four = system
            .one_four_pairs()
            .into_iter()
            .map(|(pair, scee, scnb)| (ordered(pair[0], pair[1]), (scee, scnb)))
            .collect::<HashMap<_, _>>();
        Ok(Self {
            system: std::borrow::Cow::Borrowed(system),
            options,
            selection: AtomSelection::all(system.atom_count()),
            one_four,
            active_terms_only: false,
            cmap: cmap::CmapTables::new(system),
            pairs: std::sync::OnceLock::new(),
            active_pairs: std::sync::OnceLock::new(),
            pair_constants: std::sync::OnceLock::new(),
            neutral_pairs: std::sync::OnceLock::new(),
            rigid: None,
        })
    }

    /// Retain prepared topology and lookup tables for a long-lived job.
    /// A borrowed topology is cloned once; subsequent evaluations reuse it.
    pub fn into_owned(self) -> EnergyEvaluator<'static> {
        EnergyEvaluator {
            system: std::borrow::Cow::Owned(self.system.into_owned()),
            options: self.options,
            selection: self.selection,
            one_four: self.one_four,
            active_terms_only: self.active_terms_only,
            cmap: self.cmap,
            pairs: std::sync::OnceLock::new(),
            active_pairs: std::sync::OnceLock::new(),
            pair_constants: std::sync::OnceLock::new(),
            neutral_pairs: std::sync::OnceLock::new(),
            rigid: self.rigid,
        }
    }

    /// Whether a CMAP term (five atoms) is evaluated under the selection.
    fn cmap_active(&self, atoms: &[usize; 5]) -> bool {
        !self.active_terms_only || atoms.iter().any(|atom| self.selection.is_movable(*atom))
    }

    /// Spread the gradient on virtual sites to their atoms (the site itself
    /// is not a degree of freedom) and clear what fixed atoms received.
    fn finish_gradient(&self, gradient: &mut [Vec3]) {
        if self.system.virtual_sites().is_empty() {
            return;
        }
        cmap::spread_virtual_site_gradient(&self.system, gradient);
        for (index, value) in gradient.iter_mut().enumerate() {
            if !self.selection.is_movable(index) {
                *value = Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                };
            }
        }
    }

    pub fn with_selection(mut self, selection: AtomSelection) -> Result<Self> {
        if selection.movable.len() != self.system.atom_count() {
            return Err(EnergyError::CoordinateCount {
                expected: self.system.atom_count(),
                received: selection.movable.len(),
            });
        }
        self.selection = selection;
        Ok(self)
    }

    /// Restrict both values and gradients to terms touching selected atoms.
    /// Fixed-only contributions are constant during local minimization and
    /// can be omitted without changing its trajectory.
    pub fn with_active_terms(mut self, selection: AtomSelection) -> Result<Self> {
        self = self.with_selection(selection)?;
        self.active_terms_only = true;
        Ok(self)
    }

    /// For a search that moves the system only as rigid fragments joined by rotatable bonds (`fragment[i]`
    /// is atom i's fragment; a bond between two fragments is a rotatable bond): `total_and_gradient_into`
    /// leaves out every term such moves cannot change - bonds, angles, improper torsions, proper torsions
    /// about a bond inside a fragment, and non-bonded pairs inside a fragment - and adds their value at the
    /// system's own coordinates instead. The value is the same function up to rounding (the terms left out
    /// are constant only in exact arithmetic), and its gradient projected on rigid-body and torsion moves
    /// is the same; the Cartesian gradient is not. Every other path (`components`, `gradient_only`) is
    /// unchanged. Needs the cutoff-free path without term selection.
    pub fn with_rigid_fragments(mut self, fragment: Vec<u32>) -> Result<Self> {
        let n = self.system.atom_count();
        if fragment.len() != n {
            return Err(EnergyError::CoordinateCount {
                expected: n,
                received: fragment.len(),
            });
        }
        if self.options.cutoff.is_some() || self.active_terms_only || self.options.obc2.is_some() {
            return Err(EnergyError::InvalidConfiguration(
                "rigid fragments need the cutoff-free path without term selection or OBC2".into(),
            ));
        }
        if self.neutral_pairs.get().is_some() {
            return Err(EnergyError::InvalidConfiguration(
                "rigid fragments must be set before the first evaluation".into(),
            ));
        }
        self.rigid = Some(RigidFragments {
            fragment,
            constant: 0.0,
        });
        let coordinates = self.system.coordinates();
        let full = self.components(&coordinates)?.total();
        let mut gradient = vec![
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0
            };
            n
        ];
        let moving = self.total_and_gradient_into(&coordinates, &mut gradient)?;
        if let Some(rigid) = self.rigid.as_mut() {
            rigid.constant = full - moving;
        }
        Ok(self)
    }

    pub fn selection(&self) -> &AtomSelection {
        &self.selection
    }

    fn nonbonded_pairs(&self, coordinates: &[Vec3]) -> Vec<(usize, usize)> {
        if self.active_terms_only {
            selected_nonbonded_pairs(coordinates, self.options.cutoff, &self.selection)
        } else {
            nonbonded_pairs(coordinates, self.options.cutoff)
        }
    }

    /// Visit interacting nonbonded pairs in ascending (first, second) order
    /// with their (scee, scnb) 1-4 scale factors; excluded pairs that are not
    /// 1-4 pairs are skipped. Without a cutoff every pair is a candidate: walk
    /// the upper triangle directly, since allocating it (N²/2 pairs) exhausts
    /// memory for large systems, notably under wasm32, and classify pairs by
    /// marking each row's exclusions instead of per-pair set lookups.
    fn for_each_nonbonded_pair(
        &self,
        coordinates: &[Vec3],
        mut visit: impl FnMut(usize, usize, (f64, f64)),
    ) {
        let exclusions = self.system.exclusions();
        // Without a cutoff the selected-atoms path visits a sequence fixed by the topology and the
        // selection, yet it was rebuilt, sorted and de-duplicated on every call, with a hash lookup
        // and an exclusion-set probe per pair. A docking search makes millions of these calls.
        if self.active_terms_only && self.options.cutoff.is_none() {
            for &(first, second, scee, scnb) in self.active_pair_list(coordinates.len()) {
                visit(first as usize, second as usize, (scee, scnb));
            }
            return;
        }
        if self.options.cutoff.is_some() || self.active_terms_only {
            for (first, second) in self.nonbonded_pairs(coordinates) {
                let scale = self.one_four.get(&ordered(first, second)).copied();
                if exclusions[first].contains(&second) && scale.is_none() {
                    continue;
                }
                visit(first, second, scale.unwrap_or((1.0, 1.0)));
            }
            return;
        }
        let n = coordinates.len();
        if caches_pairs(n) {
            for &(first, second, scee, scnb) in self.pair_list(n) {
                visit(first as usize, second as usize, (scee, scnb));
            }
        } else {
            self.walk_pairs(n, |first, second, scale| {
                visit(first as usize, second as usize, scale)
            });
        }
    }

    /// The non-bonded constants of one pair. They depend only on the two atoms' parameters, yet the
    /// inner loop recomputed them - including a square root - on every one of the millions of calls
    /// a docking search makes. Caching them is exact: each value is the same expression over the
    /// same operands, evaluated once instead of repeatedly.
    fn constants_of(&self, first: usize, second: usize, scee: f64, scnb: f64) -> PairConstants {
        let atoms = self.system.atoms();
        let (a, b) = (&atoms[first], &atoms[second]);
        PairConstants {
            scee,
            scnb,
            sigma: a.lennard_jones_radius() + b.lennard_jones_radius(),
            epsilon: (a.lennard_jones_epsilon() * b.lennard_jones_epsilon()).sqrt(),
            charges: COULOMB_KCAL_ANGSTROM * a.charge() * b.charge(),
        }
    }

    /// `for_each_nonbonded_pair` carrying each pair's constants, cached on the cutoff-free path that
    /// a grid search runs in and computed per pair on the others, so every path sees the same values.
    fn for_each_nonbonded_pair_with_constants(
        &self,
        coordinates: &[Vec3],
        mut visit: impl FnMut(usize, usize, PairConstants),
    ) {
        let n = coordinates.len();
        if !self.active_terms_only && self.options.cutoff.is_none() && caches_pairs(n) {
            let pairs = self.pair_list(n);
            let constants = self.pair_constants.get_or_init(|| {
                pairs
                    .iter()
                    .map(|&(first, second, scee, scnb)| {
                        self.constants_of(first as usize, second as usize, scee, scnb)
                    })
                    .collect()
            });
            for (&(first, second, _, _), &c) in pairs.iter().zip(constants) {
                visit(first as usize, second as usize, c);
            }
            return;
        }
        self.for_each_nonbonded_pair(coordinates, |first, second, (scee, scnb)| {
            visit(first, second, self.constants_of(first, second, scee, scnb));
        });
    }

    /// The cutoff-free pair list as columns, when no pair is charged (see `NeutralPairs`).
    fn neutral_pair_list(&self, n: usize) -> Option<&NeutralPairs> {
        self.neutral_pairs
            .get_or_init(|| {
                let pairs = self.pair_list(n);
                let constants: Vec<PairConstants> = pairs
                    .iter()
                    .map(|&(first, second, scee, scnb)| {
                        self.constants_of(first as usize, second as usize, scee, scnb)
                    })
                    .collect();
                if constants.iter().any(|c| c.charges != 0.0) {
                    return None;
                }
                // with rigid fragments, only the pairs that span two fragments
                let keep: Vec<usize> = (0..pairs.len())
                    .filter(|&k| {
                        self.rigid.as_ref().is_none_or(|r| {
                            r.fragment[pairs[k].0 as usize] != r.fragment[pairs[k].1 as usize]
                        })
                    })
                    .collect();
                Some(NeutralPairs {
                    first: keep.iter().map(|&k| pairs[k].0).collect(),
                    second: keep.iter().map(|&k| pairs[k].1).collect(),
                    sigma: keep.iter().map(|&k| constants[k].sigma).collect(),
                    epsilon: keep.iter().map(|&k| constants[k].epsilon).collect(),
                    scnb: keep.iter().map(|&k| constants[k].scnb).collect(),
                    unit_scnb: keep.iter().all(|&k| constants[k].scnb == 1.0),
                })
            })
            .as_ref()
    }

    /// The Lennard-Jones energy of `pairs` (all uncharged), with its gradient added to `gradient`:
    /// exactly what the scalar loop of `total_and_gradient_into` computes for such pairs, to the last
    /// bit. Each block of pairs is done in three passes: the pair vectors are gathered, the per-pair
    /// energy and force scale are computed (independent pairs, so the compiler runs two per SIMD
    /// instruction - every lane operation is the same IEEE operation as the scalar one), and the
    /// energies and forces are then added in pair order, as the scalar loop adds them.
    fn neutral_pair_terms(
        pairs: &NeutralPairs,
        coordinates: &[Vec3],
        gradient: &mut [Vec3],
    ) -> f64 {
        PAIR_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let block = guard.get_or_insert_with(|| {
                Box::new(PairBlock {
                    dx: [0.0; PAIR_BLOCK],
                    dy: [0.0; PAIR_BLOCK],
                    dz: [0.0; PAIR_BLOCK],
                    energy: [0.0; PAIR_BLOCK],
                    scale: [0.0; PAIR_BLOCK],
                })
            });
            let mut van_der_waals = 0.0;
            let count = pairs.first.len();
            let mut start = 0;
            while start < count {
                let m = PAIR_BLOCK.min(count - start);
                let end = start + m;
                let (first, second) = (&pairs.first[start..end], &pairs.second[start..end]);
                for k in 0..m {
                    let vector = subtract(
                        coordinates[first[k] as usize],
                        coordinates[second[k] as usize],
                    );
                    block.dx[k] = vector.x;
                    block.dy[k] = vector.y;
                    block.dz[k] = vector.z;
                }
                neutral_pair_block(
                    &block.dx[..m],
                    &block.dy[..m],
                    &block.dz[..m],
                    &pairs.sigma[start..end],
                    &pairs.epsilon[start..end],
                    &pairs.scnb[start..end],
                    pairs.unit_scnb,
                    &mut block.energy[..m],
                    &mut block.scale[..m],
                );
                // The pairs of one `first` atom are consecutive and every `second` is larger than it,
                // so no other pair touches `gradient[first]` while its run lasts: its sum is kept in a
                // register and written back when the run ends, with the additions in the same order.
                let mut k = 0;
                while k < m {
                    let atom = first[k];
                    let mut own = gradient[atom as usize];
                    while k < m && first[k] == atom {
                        van_der_waals += block.energy[k];
                        let vector = Vec3 {
                            x: block.dx[k],
                            y: block.dy[k],
                            z: block.dz[k],
                        };
                        add_scaled(&mut own, vector, block.scale[k]);
                        add_scaled(&mut gradient[second[k] as usize], vector, -block.scale[k]);
                        k += 1;
                    }
                    gradient[atom as usize] = own;
                }
                start = end;
            }
            van_der_waals
        })
    }

    /// The pairs the cutoff-free selected-atoms path visits, in its exact order, built once. It
    /// reproduces `selected_nonbonded_pairs(.., None, selection)` followed by the exclusion filter,
    /// so the visit sequence - and therefore the order the energies are summed in - is unchanged.
    fn active_pair_list(&self, n: usize) -> &[(u32, u32, f64, f64)] {
        self.active_pairs.get_or_init(|| {
            let exclusions = self.system.exclusions();
            let mut pairs = Vec::new();
            for first in self.selection.indices() {
                for second in 0..n {
                    if first != second {
                        pairs.push(ordered(first, second));
                    }
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            let mut out = Vec::with_capacity(pairs.len());
            for (first, second) in pairs {
                let scale = self.one_four.get(&ordered(first, second)).copied();
                if exclusions[first].contains(&second) && scale.is_none() {
                    continue;
                }
                let (scee, scnb) = scale.unwrap_or((1.0, 1.0));
                out.push((first as u32, second as u32, scee, scnb));
            }
            out
        })
    }

    /// The cutoff-free non-bonded pairs with their 1-4 scaling, built once: the topology does not
    /// change between calls, and a docking search makes millions of them.
    fn pair_list(&self, n: usize) -> &[(u32, u32, f64, f64)] {
        self.pairs.get_or_init(|| {
            let mut out = Vec::new();
            self.walk_pairs(n, |first, second, (scee, scnb)| {
                out.push((first, second, scee, scnb));
            });
            out
        })
    }

    /// Those pairs one after another, with nothing stored.
    fn walk_pairs(&self, n: usize, mut visit: impl FnMut(u32, u32, (f64, f64))) {
        let exclusions = self.system.exclusions();
        let mut rows = vec![Vec::new(); n];
        for (&(first, second), &scale) in &self.one_four {
            rows[first].push((second, scale));
        }
        const EXCLUDED: u8 = 1;
        const SCALED: u8 = 2;
        let mut marks = vec![0u8; n];
        let mut scales = vec![(1.0, 1.0); n];
        for first in 0..n {
            for &second in exclusions[first].range(first + 1..) {
                marks[second] = EXCLUDED;
            }
            for &(second, scale) in &rows[first] {
                marks[second] = SCALED;
                scales[second] = scale;
            }
            for second in first + 1..n {
                match marks[second] {
                    0 => visit(first as u32, second as u32, (1.0, 1.0)),
                    SCALED => visit(first as u32, second as u32, scales[second]),
                    _ => {}
                }
            }
            for &second in exclusions[first].range(first + 1..) {
                marks[second] = 0;
            }
            for &(second, _) in &rows[first] {
                marks[second] = 0;
            }
        }
    }

    /// Calculate only cross nonbonded interactions between two disjoint atom
    /// groups. This mirrors the Cookbook interaction objective: bonded,
    /// internal, restraint, and implicit-solvent terms are intentionally not
    /// part of the result.
    pub fn interaction_energy(
        &self,
        coordinates: &[Vec3],
        first_group: &AtomGroupMask,
        second_group: &AtomGroupMask,
    ) -> Result<InteractionEnergyComponents> {
        self.interaction_energy_with_pair_count(coordinates, first_group, second_group)
            .map(|(energy, _)| energy)
    }

    /// Cross interaction energy together with the number of force-field
    /// pairs that survived cutoff and exclusions.
    pub fn interaction_energy_with_pair_count(
        &self,
        coordinates: &[Vec3],
        first_group: &AtomGroupMask,
        second_group: &AtomGroupMask,
    ) -> Result<(InteractionEnergyComponents, usize)> {
        validate_coordinates(self.system.atom_count(), coordinates)?;
        if first_group.len() != self.system.atom_count()
            || second_group.len() != self.system.atom_count()
            || first_group
                .indices()
                .any(|index| second_group.contains(index))
        {
            return Err(EnergyError::InvalidConfiguration(
                "interaction groups must be disjoint masks matching the system atom count".into(),
            ));
        }
        let exclusions = self.system.exclusions();
        let mut radii2 = Vec::new();
        let mut sigmas = Vec::new();
        let mut epsilons = Vec::new();
        let mut charges = Vec::new();
        for (first, second) in
            cross_nonbonded_pairs(coordinates, self.options.cutoff, first_group, second_group)
        {
            let pair = ordered(first, second);
            let scale = self.one_four.get(&pair).copied();
            if exclusions[first].contains(&second) && scale.is_none() {
                continue;
            }
            let (scee, scnb) = scale.unwrap_or((1.0, 1.0));
            let first_atom = &self.system.atoms()[first];
            let second_atom = &self.system.atoms()[second];
            let sigma = first_atom.lennard_jones_radius() + second_atom.lennard_jones_radius();
            let epsilon =
                (first_atom.lennard_jones_epsilon() * second_atom.lennard_jones_epsilon()).sqrt();
            radii2.push(squared_distance(coordinates[first], coordinates[second]).max(1.0e-16));
            sigmas.push(sigma);
            epsilons.push(epsilon / scnb);
            charges.push(
                COULOMB_KCAL_ANGSTROM * first_atom.charge() * second_atom.charge()
                    / (self.options.dielectric * scee),
            );
        }
        let pair_count = radii2.len();
        Ok((
            Arch::new().dispatch(InteractionKernel {
                radii2: &radii2,
                sigmas: &sigmas,
                epsilons: &epsilons,
                charges: &charges,
            }),
            pair_count,
        ))
    }

    pub fn energy(&self, coordinates: &[Vec3]) -> Result<EnergyResult> {
        Ok(EnergyResult {
            components: self.components(coordinates)?,
            gradients: None,
        })
    }

    /// Evaluate energy and Cartesian derivatives.
    ///
    /// Bonds, angles, nonbonded interactions, and restraints use closed-form
    /// Cartesian derivatives. Periodic torsions and OBC2 descreening use
    /// forward automatic differentiation.
    pub fn energy_and_gradient(&self, coordinates: &[Vec3]) -> Result<EnergyResult> {
        let components = self.components(coordinates)?;
        let gradients = self.gradient_only(coordinates)?;
        Ok(EnergyResult {
            components,
            gradients: Some(gradients),
        })
    }

    /// Total energy and Cartesian gradient in a single traversal, into a caller-owned buffer.
    ///
    /// [`Self::energy_and_gradient`] walks every term twice - once in [`Self::components`] for the
    /// scalar and once in [`Self::gradient_only`] for the derivative - recomputing the same bond,
    /// angle and non-bonded geometry both times. A docking search calls this millions of times on a
    /// small movable subsystem, where that second pass is most of the cost, so this fuses them.
    ///
    /// Each term's energy is accumulated per category in the order and under the skip rules of
    /// [`Self::components`], then summed as [`EnergyComponents::total`] does, and the gradient is
    /// accumulated exactly as [`Self::gradient_only`] does at unit weights, so both match those
    /// functions. Torsions keep both formulations - the energy's `dihedral` and the gradient's
    /// Blondel-Karplus form are not the same arithmetic - so only their loop is shared. Implicit
    /// solvent falls back to the two-pass path, which OBC2's own all-pairs passes need, and so do
    /// CMAP terms and virtual sites.
    pub fn total_and_gradient_into(
        &self,
        coordinates: &[Vec3],
        gradient: &mut [Vec3],
    ) -> Result<f64> {
        validate_coordinates(self.system.atom_count(), coordinates)?;
        if gradient.len() != coordinates.len() {
            return Err(EnergyError::CoordinateCount {
                expected: coordinates.len(),
                received: gradient.len(),
            });
        }
        if self.options.obc2.is_some()
            || self.cmap.is_some()
            || !self.system.virtual_sites().is_empty()
        {
            let energy = self.components(coordinates)?.total();
            for (slot, value) in gradient.iter_mut().zip(self.gradient_only(coordinates)?) {
                *slot = value;
            }
            return Ok(energy);
        }
        const ZERO: Vec3 = Vec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        gradient.fill(ZERO);
        let mut result = EnergyComponents::default();
        let rigid = self.rigid.as_ref();
        // rigid fragments: no bond or angle can change (see `with_rigid_fragments`)
        let bonded: &[_] = if rigid.is_some() {
            &[]
        } else {
            self.system.bonds()
        };
        for bond in bonded {
            let [first, second] = bond.atoms();
            if self.active_terms_only
                && !self.selection.is_movable(first)
                && !self.selection.is_movable(second)
            {
                continue;
            }
            let vector = subtract(coordinates[first], coordinates[second]);
            let raw = norm(vector);
            let delta = raw - bond.length();
            result.bonds += bond.force() * delta * delta;
            let derivative = 2.0 * bond.force() * delta / raw.max(1.0e-12);
            add_scaled(&mut gradient[first], vector, derivative);
            add_scaled(&mut gradient[second], vector, -derivative);
        }
        let angles: &[_] = if rigid.is_some() {
            &[]
        } else {
            self.system.angles()
        };
        for angle in angles {
            let [first, center, third] = angle.atoms();
            if self.active_terms_only
                && ![first, center, third]
                    .into_iter()
                    .any(|atom| self.selection.is_movable(atom))
            {
                continue;
            }
            let left = subtract(coordinates[first], coordinates[center]);
            let right = subtract(coordinates[third], coordinates[center]);
            let left_norm = norm(left).max(1.0e-12);
            let right_norm = norm(right).max(1.0e-12);
            let cosine = (dot(left, right) / (left_norm * right_norm)).clamp(-1.0, 1.0);
            let theta = cosine.acos();
            let delta = theta - angle.radians();
            result.angles += angle.force() * delta * delta;
            let sine = (1.0 - cosine * cosine).sqrt().max(1.0e-12);
            let factor = 2.0 * angle.force() * delta / sine;
            let first_derivative = subtract(
                scale(left, cosine / (left_norm * left_norm)),
                scale(right, 1.0 / (left_norm * right_norm)),
            );
            let third_derivative = subtract(
                scale(right, cosine / (right_norm * right_norm)),
                scale(left, 1.0 / (left_norm * right_norm)),
            );
            add_scaled(&mut gradient[first], first_derivative, factor);
            add_scaled(&mut gradient[third], third_derivative, factor);
            add_scaled(&mut gradient[center], first_derivative, -factor);
            add_scaled(&mut gradient[center], third_derivative, -factor);
        }
        let dielectric = self.options.dielectric;
        let active_only = self.active_terms_only;
        let selection = &self.selection;
        let mut van_der_waals = 0.0;
        let mut electrostatics = 0.0;
        let pair_gradient = &mut *gradient;
        let neutral = if !active_only && self.options.cutoff.is_none() {
            self.neutral_pair_list(coordinates.len())
        } else {
            None
        };
        if let Some(pairs) = neutral {
            // every charge product is zero: the scalar loop below would add only Lennard-Jones terms
            van_der_waals = Self::neutral_pair_terms(pairs, coordinates, pair_gradient);
        } else {
            self.for_each_nonbonded_pair_with_constants(coordinates, |first, second, c| {
                if rigid.is_some_and(|r| r.fragment[first] == r.fragment[second]) {
                    return;
                }
                let vector = subtract(coordinates[first], coordinates[second]);
                let radius = norm(vector).max(1.0e-8);
                let ratio6 = (c.sigma / radius).powi(6);
                van_der_waals += c.epsilon * (ratio6 * ratio6 - 2.0 * ratio6) / c.scnb;
                // With a neutral subsystem - what a grid search scores the glycan with - every charge is
                // zero, so the three divisions below produce nothing. Adding or subtracting an exact zero
                // leaves a finite value unchanged, so skipping them is exact, not an approximation.
                if c.charges != 0.0 {
                    electrostatics += c.charges / (dielectric * radius * c.scee);
                }
                if active_only && !selection.is_movable(first) && !selection.is_movable(second) {
                    return;
                }
                let mut derivative =
                    12.0 * c.epsilon * (ratio6 - ratio6 * ratio6) / (c.scnb * radius);
                if c.charges != 0.0 {
                    let coulomb = c.charges / (dielectric * c.scee * radius);
                    derivative -= coulomb / radius;
                }
                add_scaled(&mut pair_gradient[first], vector, derivative / radius);
                add_scaled(&mut pair_gradient[second], vector, -derivative / radius);
            });
        }
        result.van_der_waals = van_der_waals;
        result.electrostatics = electrostatics;
        for restraint in &self.options.restraints {
            if let Some(position) = coordinates.get(restraint.atom) {
                result.restraints +=
                    restraint.force * squared_distance(*position, restraint.reference);
                let vector = subtract(*position, restraint.reference);
                add_scaled(&mut gradient[restraint.atom], vector, 2.0 * restraint.force);
            }
        }
        for (index, value) in gradient.iter_mut().enumerate() {
            if !self.selection.is_movable(index) {
                *value = ZERO;
            }
        }
        // Torsions accumulate in their own buffer and are added once at the end, as
        // `gradient_only` adds `residual_gradient`: summing them into the running total instead
        // would reassociate the additions and move the last bits of the gradient.
        TORSION_SCRATCH.with(|cell| {
            let mut torsions = cell.borrow_mut();
            let result = &mut result;
            torsions.clear();
            torsions.resize(coordinates.len(), ZERO);
            // A torsion with several Fourier terms is listed once per term, the terms one after
            // another: their geometry (the angle twice and its gradient) is the same function of the
            // same four positions, so it is computed for the first term and reused, bit for bit.
            let mut geometry: Option<([usize; 4], f64, f64, [Vec3; 4])> = None;
            for torsion in self.system.dihedrals() {
                let quad = torsion.atoms();
                if self.active_terms_only
                    && !quad.into_iter().any(|atom| self.selection.is_movable(atom))
                {
                    continue;
                }
                // A term without a barrier adds +0 to the energy and a zero-scaled vector to the
                // gradient (the angle's gradient is finite, see `dihedral_with_gradient`), which leaves
                // every sum as it was: skipping it is exact.
                if torsion.force() == 0.0 {
                    continue;
                }
                // rigid fragments: only a proper torsion about a bond between two fragments can change
                if let Some(r) = rigid
                    && (torsion.is_improper() || r.fragment[quad[1]] == r.fragment[quad[2]])
                {
                    continue;
                }
                let periodicity = torsion.periodicity() as f64;
                let (phi, grad_phi, phi_gradient) = match geometry {
                    Some((atoms, phi, grad_phi, phi_gradient)) if atoms == quad => {
                        (phi, grad_phi, phi_gradient)
                    }
                    _ => {
                        let points = quad.map(|atom| coordinates[atom]);
                        let (grad_phi, phi_gradient) =
                            pbc::dihedral_with_gradient(points[0], points[1], points[2], points[3]);
                        // The angle for the energy is computed a second time, by a different formulation
                        // that agrees with the gradient's to about one unit in the last place. Taking it
                        // from the gradient instead halves the torsion cost but moves those last bits, so
                        // it is opt-in and carries its own accuracy evidence (ADVISOR_LOG Log 31).
                        let phi = if fused_torsion_angle() {
                            grad_phi
                        } else {
                            dihedral(
                                coordinates[quad[0]],
                                coordinates[quad[1]],
                                coordinates[quad[2]],
                                coordinates[quad[3]],
                            )
                        };
                        geometry = Some((quad, phi, grad_phi, phi_gradient));
                        (phi, grad_phi, phi_gradient)
                    }
                };
                let energy = torsion.force() * (1.0 + (periodicity * phi - torsion.phase()).cos());
                if torsion.is_improper() {
                    result.improper_torsions += energy;
                } else {
                    result.proper_torsions += energy;
                }
                let derivative = -torsion.force()
                    * periodicity
                    * (periodicity * grad_phi - torsion.phase()).sin();
                for (local, atom) in quad.iter().enumerate() {
                    if self.selection.is_movable(*atom) {
                        add_scaled(&mut torsions[*atom], phi_gradient[local], derivative);
                    }
                }
            }
            for (slot, extra) in gradient.iter_mut().zip(torsions.iter()) {
                slot.x += extra.x;
                slot.y += extra.y;
                slot.z += extra.z;
            }
        });
        Ok(result.total() + rigid.map_or(0.0, |r| r.constant))
    }

    /// Evaluate only the Cartesian gradient. Dynamics uses this on ordinary
    /// integration steps and requests full energy components at report and
    /// checkpoint boundaries, avoiding a second OBC2 all-pairs energy pass.
    pub fn gradient_only(&self, coordinates: &[Vec3]) -> Result<Vec<Vec3>> {
        validate_coordinates(self.system.atom_count(), coordinates)?;
        let placed = cmap::place_virtual_sites(&self.system, coordinates);
        let coordinates = placed.as_deref().unwrap_or(coordinates);
        let mut gradients = self.analytic_gradient(coordinates, &[1.0; 9])?;
        for (gradient, residual) in gradients
            .iter_mut()
            .zip(self.residual_gradient(coordinates, &[1.0; 9]))
        {
            gradient.x += residual.x;
            gradient.y += residual.y;
            gradient.z += residual.z;
        }
        self.finish_gradient(&mut gradients);
        Ok(gradients)
    }

    /// The f32 implicit-solvent engine matching this evaluator's no-cutoff
    /// nonbonded and OBC2 terms, for dynamics force steps; `None` when a
    /// cutoff, term selection or vacuum model makes the reference path apply.
    pub fn implicit_pair_engine(&self) -> Result<Option<implicit_cluster::ImplicitPairEngine>> {
        let n = self.system.atom_count();
        let Some(obc2) = &self.options.obc2 else {
            return Ok(None);
        };
        if self.options.cutoff.is_some()
            || self.active_terms_only
            || (0..n).any(|atom| !self.selection.is_movable(atom))
        {
            return Ok(None);
        }
        implicit_cluster::ImplicitPairEngine::new(
            &self.system,
            obc2.clone(),
            self.options.dielectric,
        )
        .map(Some)
    }

    /// Bonded, torsion and restraint gradient only (f64), the complement of
    /// [`implicit_cluster::ImplicitPairEngine::gradient_into`].
    pub fn bonded_gradient(&self, coordinates: &[Vec3]) -> Result<Vec<Vec3>> {
        self.weighted_gradient(coordinates, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    }

    /// Gradient for dynamics integration steps: the same f64 physics as
    /// [`Self::gradient_only`], with the no-cutoff Lennard-Jones/Coulomb term
    /// evaluated row-parallel. Each atom owns its full row (every partner in
    /// index order), so the result is independent of the thread count but
    /// differs from the serial upper-triangle walk at rounding level. Cutoff,
    /// active-term and partial-selection evaluators use the serial path.
    pub fn gradient_parallel(&self, coordinates: &[Vec3]) -> Result<Vec<Vec3>> {
        let n = self.system.atom_count();
        if self.options.cutoff.is_some()
            || self.active_terms_only
            || (0..n).any(|atom| !self.selection.is_movable(atom))
        {
            return self.gradient_only(coordinates);
        }
        validate_coordinates(n, coordinates)?;
        let placed = cmap::place_virtual_sites(&self.system, coordinates);
        let coordinates = placed.as_deref().unwrap_or(coordinates);
        let mut gradients =
            self.analytic_gradient(coordinates, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])?;
        let atoms = self.system.atoms();
        let charge: Vec<f64> = atoms.iter().map(|a| a.charge()).collect();
        let sigma: Vec<f64> = atoms.iter().map(|a| a.lennard_jones_radius()).collect();
        let epsilon: Vec<f64> = atoms.iter().map(|a| a.lennard_jones_epsilon()).collect();
        let mut scaled_rows = vec![Vec::new(); n];
        for (&(first, second), &scale) in &self.one_four {
            scaled_rows[first].push((second, scale));
            scaled_rows[second].push((first, scale));
        }
        let exclusions = self.system.exclusions();
        let dielectric = self.options.dielectric;
        const EXCLUDED: u8 = 1;
        const SCALED: u8 = 2;
        let rows: Vec<Vec3> = (0..n)
            .into_par_iter()
            .map_init(
                || (vec![0u8; n], vec![(1.0, 1.0); n]),
                |(marks, scales), first| {
                    for &second in &exclusions[first] {
                        marks[second] = EXCLUDED;
                    }
                    for &(second, scale) in &scaled_rows[first] {
                        marks[second] = SCALED;
                        scales[second] = scale;
                    }
                    marks[first] = EXCLUDED;
                    let mut row = Vec3 {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    };
                    for second in 0..n {
                        let (scee, scnb) = match marks[second] {
                            0 => (1.0, 1.0),
                            SCALED => scales[second],
                            _ => continue,
                        };
                        let vector = subtract(coordinates[first], coordinates[second]);
                        let radius = norm(vector).max(1.0e-8);
                        let ratio6 = ((sigma[first] + sigma[second]) / radius).powi(6);
                        let coulomb = COULOMB_KCAL_ANGSTROM * charge[first] * charge[second]
                            / (dielectric * scee * radius);
                        let derivative = 12.0
                            * (epsilon[first] * epsilon[second]).sqrt()
                            * (ratio6 - ratio6 * ratio6)
                            / (scnb * radius)
                            - coulomb / radius;
                        add_scaled(&mut row, vector, derivative / radius);
                    }
                    for &second in &exclusions[first] {
                        marks[second] = 0;
                    }
                    for &(second, _) in &scaled_rows[first] {
                        marks[second] = 0;
                    }
                    marks[first] = 0;
                    row
                },
            )
            .collect();
        for (gradient, (row, residual)) in gradients.iter_mut().zip(
            rows.into_iter()
                .zip(self.residual_gradient(coordinates, &[1.0; 9])),
        ) {
            add_scaled(gradient, row, 1.0);
            add_scaled(gradient, residual, 1.0);
        }
        self.finish_gradient(&mut gradients);
        Ok(gradients)
    }

    /// Analytic derivative of an explicitly weighted component sum.
    pub fn weighted_gradient(&self, coordinates: &[Vec3], weights: [f64; 9]) -> Result<Vec<Vec3>> {
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(EnergyError::InvalidConfiguration(
                "nonfinite term weight".into(),
            ));
        }
        validate_coordinates(self.system.atom_count(), coordinates)?;
        let placed = cmap::place_virtual_sites(&self.system, coordinates);
        let coordinates = placed.as_deref().unwrap_or(coordinates);
        let mut gradient = self.analytic_gradient(coordinates, &weights)?;
        for (g, r) in gradient
            .iter_mut()
            .zip(self.residual_gradient(coordinates, &weights))
        {
            add_scaled(g, r, 1.);
        }
        self.finish_gradient(&mut gradient);
        Ok(gradient)
    }
    pub fn interaction_gradient(
        &self,
        coordinates: &[Vec3],
        first: &AtomGroupMask,
        second: &AtomGroupMask,
        weights: [f64; 2],
    ) -> Result<Vec<Vec3>> {
        self.interaction_energy(coordinates, first, second)?;
        let mut gradients = vec![
            Vec3 {
                x: 0.,
                y: 0.,
                z: 0.
            };
            coordinates.len()
        ];
        for (a, b) in cross_nonbonded_pairs(coordinates, self.options.cutoff, first, second) {
            let scales = self.one_four.get(&ordered(a, b)).copied();
            if self.system.exclusions()[a].contains(&b) && scales.is_none() {
                continue;
            }
            let (scee, scnb) = scales.unwrap_or((1., 1.));
            let aa = &self.system.atoms()[a];
            let ab = &self.system.atoms()[b];
            let delta = subtract(coordinates[a], coordinates[b]);
            let d = norm(delta).max(1e-8);
            let epsilon = (aa.lennard_jones_epsilon() * ab.lennard_jones_epsilon()).sqrt();
            let r6 = ((aa.lennard_jones_radius() + ab.lennard_jones_radius()) / d).powi(6);
            let coulomb = COULOMB_KCAL_ANGSTROM * aa.charge() * ab.charge()
                / (self.options.dielectric * scee * d);
            let factor = (weights[0] * 12. * epsilon * (r6 - r6 * r6) / (scnb * d)
                - weights[1] * coulomb / d)
                / d;
            if self.selection.is_movable(a) {
                add_scaled(&mut gradients[a], delta, factor);
            }
            if self.selection.is_movable(b) {
                add_scaled(&mut gradients[b], delta, -factor);
            }
        }
        Ok(gradients)
    }

    fn analytic_gradient(&self, coordinates: &[Vec3], weights: &[f64; 9]) -> Result<Vec<Vec3>> {
        validate_coordinates(self.system.atom_count(), coordinates)?;
        let mut gradient = vec![
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0
            };
            coordinates.len()
        ];
        for bond in self.system.bonds() {
            let [first, second] = bond.atoms();
            if self.active_terms_only
                && !self.selection.is_movable(first)
                && !self.selection.is_movable(second)
            {
                continue;
            }
            let vector = subtract(coordinates[first], coordinates[second]);
            let radius = norm(vector).max(1.0e-12);
            let derivative = weights[0] * 2.0 * bond.force() * (radius - bond.length()) / radius;
            add_scaled(&mut gradient[first], vector, derivative);
            add_scaled(&mut gradient[second], vector, -derivative);
        }
        for angle in self.system.angles() {
            let [first, center, third] = angle.atoms();
            if self.active_terms_only
                && ![first, center, third]
                    .into_iter()
                    .any(|atom| self.selection.is_movable(atom))
            {
                continue;
            }
            let left = subtract(coordinates[first], coordinates[center]);
            let right = subtract(coordinates[third], coordinates[center]);
            let left_norm = norm(left).max(1.0e-12);
            let right_norm = norm(right).max(1.0e-12);
            let cosine = (dot(left, right) / (left_norm * right_norm)).clamp(-1.0, 1.0);
            let theta = cosine.acos();
            let sine = (1.0 - cosine * cosine).sqrt().max(1.0e-12);
            let factor = weights[1] * 2.0 * angle.force() * (theta - angle.radians()) / sine;
            let first_derivative = subtract(
                scale(left, cosine / (left_norm * left_norm)),
                scale(right, 1.0 / (left_norm * right_norm)),
            );
            let third_derivative = subtract(
                scale(right, cosine / (right_norm * right_norm)),
                scale(left, 1.0 / (left_norm * right_norm)),
            );
            add_scaled(&mut gradient[first], first_derivative, factor);
            add_scaled(&mut gradient[third], third_derivative, factor);
            add_scaled(&mut gradient[center], first_derivative, -factor);
            add_scaled(&mut gradient[center], third_derivative, -factor);
        }
        let atoms = self.system.atoms();
        let apply_pair = |first: usize, second: usize, (scee, scnb): (f64, f64)| {
            if self.active_terms_only
                && !self.selection.is_movable(first)
                && !self.selection.is_movable(second)
            {
                return;
            }
            let vector = subtract(coordinates[first], coordinates[second]);
            let radius = norm(vector).max(1.0e-8);
            let first_atom = &atoms[first];
            let second_atom = &atoms[second];
            let sigma = first_atom.lennard_jones_radius() + second_atom.lennard_jones_radius();
            let epsilon =
                (first_atom.lennard_jones_epsilon() * second_atom.lennard_jones_epsilon()).sqrt();
            let ratio6 = (sigma / radius).powi(6);
            let coulomb = COULOMB_KCAL_ANGSTROM * first_atom.charge() * second_atom.charge()
                / (self.options.dielectric * scee * radius);
            let derivative = weights[4] * 12.0 * epsilon * (ratio6 - ratio6 * ratio6)
                / (scnb * radius)
                - weights[5] * coulomb / radius;
            add_scaled(&mut gradient[first], vector, derivative / radius);
            add_scaled(&mut gradient[second], vector, -derivative / radius);
        };
        if weights[4] != 0.0 || weights[5] != 0.0 {
            self.for_each_nonbonded_pair(coordinates, apply_pair);
        }
        for restraint in &self.options.restraints {
            if let Some(position) = coordinates.get(restraint.atom) {
                let vector = subtract(*position, restraint.reference);
                add_scaled(
                    &mut gradient[restraint.atom],
                    vector,
                    weights[8] * 2.0 * restraint.force,
                );
            }
        }
        for (index, value) in gradient.iter_mut().enumerate() {
            if !self.selection.is_movable(index) {
                *value = Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                };
            }
        }
        Ok(gradient)
    }

    fn residual_gradient(&self, coordinates: &[Vec3], weights: &[f64; 9]) -> Vec<Vec3> {
        let mut gradients = vec![
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0
            };
            coordinates.len()
        ];
        // Torsions are local four-atom terms. Use the fixed-size derivative
        // kernel shared with the periodic evaluator instead of allocating a
        // heap-backed derivative vector for every scalar operation.
        for torsion in self.system.dihedrals() {
            let atoms = torsion.atoms();
            if self.active_terms_only
                && !atoms
                    .into_iter()
                    .any(|atom| self.selection.is_movable(atom))
            {
                continue;
            }
            let points = atoms.map(|atom| coordinates[atom]);
            let (phi, phi_gradient) =
                pbc::dihedral_with_gradient(points[0], points[1], points[2], points[3]);
            let periodicity = torsion.periodicity() as f64;
            let derivative = -torsion.force()
                * periodicity
                * (periodicity * phi - torsion.phase()).sin()
                * weights[if torsion.is_improper() { 3 } else { 2 }];
            for (local, atom) in atoms.iter().enumerate() {
                if self.selection.is_movable(*atom) {
                    add_scaled(&mut gradients[*atom], phi_gradient[local], derivative);
                }
            }
        }
        if let Some(tables) = &self.cmap
            && weights[2] != 0.0
        {
            // CMAP corrects the backbone torsions: it takes their weight
            let mut cmap_gradient = vec![
                Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0
                };
                coordinates.len()
            ];
            tables.evaluate(
                &self.system,
                coordinates,
                Some((&mut cmap_gradient, weights[2])),
                |atoms| self.cmap_active(atoms),
            );
            for (index, value) in cmap_gradient.into_iter().enumerate() {
                if self.selection.is_movable(index) {
                    add_scaled(&mut gradients[index], value, 1.0);
                }
            }
        }
        if let Some(options) = self
            .options
            .obc2
            .as_ref()
            .filter(|_| weights[6] != 0.0 || weights[7] != 0.0)
        {
            if weights[6] == weights[7] {
                let values = obc2::gradient(self.system.atoms(), coordinates, options);
                for (i, value) in values.into_iter().enumerate() {
                    if self.selection.is_movable(i) {
                        add_scaled(&mut gradients[i], value, weights[6]);
                    }
                }
            } else {
                let mut polar = options.clone();
                polar.surface_tension = 0.;
                let mut surface = options.clone();
                surface.solute_dielectric = surface.solvent_dielectric;
                for (opts, weight) in [(&polar, weights[6]), (&surface, weights[7])] {
                    if weight != 0. {
                        for (i, value) in obc2::gradient(self.system.atoms(), coordinates, opts)
                            .into_iter()
                            .enumerate()
                        {
                            if self.selection.is_movable(i) {
                                add_scaled(&mut gradients[i], value, weight);
                            }
                        }
                    }
                }
            }
        }
        gradients
    }

    pub fn components(&self, coordinates: &[Vec3]) -> Result<EnergyComponents> {
        validate_coordinates(self.system.atom_count(), coordinates)?;
        let placed = cmap::place_virtual_sites(&self.system, coordinates);
        let coordinates = placed.as_deref().unwrap_or(coordinates);
        let mut result = EnergyComponents::default();
        if let Some(tables) = &self.cmap {
            result.cmap = tables.evaluate(&self.system, coordinates, None, |atoms| {
                self.cmap_active(atoms)
            });
        }
        for bond in self.system.bonds() {
            let [first, second] = bond.atoms();
            if self.active_terms_only
                && !self.selection.is_movable(first)
                && !self.selection.is_movable(second)
            {
                continue;
            }
            let delta = distance(coordinates[first], coordinates[second]) - bond.length();
            result.bonds += bond.force() * delta * delta;
        }
        for angle in self.system.angles() {
            let [first, center, third] = angle.atoms();
            if self.active_terms_only
                && ![first, center, third]
                    .into_iter()
                    .any(|atom| self.selection.is_movable(atom))
            {
                continue;
            }
            let delta = angle_value(coordinates[first], coordinates[center], coordinates[third])
                - angle.radians();
            result.angles += angle.force() * delta * delta;
        }
        for torsion in self.system.dihedrals() {
            let atoms = torsion.atoms();
            if self.active_terms_only
                && !atoms
                    .into_iter()
                    .any(|atom| self.selection.is_movable(atom))
            {
                continue;
            }
            let phi = dihedral(
                coordinates[atoms[0]],
                coordinates[atoms[1]],
                coordinates[atoms[2]],
                coordinates[atoms[3]],
            );
            let energy = torsion.force()
                * (1.0 + ((torsion.periodicity() as f64) * phi - torsion.phase()).cos());
            if torsion.is_improper() {
                result.improper_torsions += energy;
            } else {
                result.proper_torsions += energy;
            }
        }
        self.for_each_nonbonded_pair(coordinates, |first, second, (scee, scnb)| {
            let r = distance(coordinates[first], coordinates[second]).max(1.0e-8);
            let first_atom = &self.system.atoms()[first];
            let second_atom = &self.system.atoms()[second];
            let radius = first_atom.lennard_jones_radius() + second_atom.lennard_jones_radius();
            let epsilon =
                (first_atom.lennard_jones_epsilon() * second_atom.lennard_jones_epsilon()).sqrt();
            let ratio6 = (radius / r).powi(6);
            result.van_der_waals += epsilon * (ratio6 * ratio6 - 2.0 * ratio6) / scnb;
            result.electrostatics +=
                COULOMB_KCAL_ANGSTROM * first_atom.charge() * second_atom.charge()
                    / (self.options.dielectric * r * scee);
        });
        if let Some(solvent) = &self.options.obc2 {
            (result.generalized_born, result.surface_area) =
                solvent.components(self.system.atoms(), coordinates);
        }
        for restraint in &self.options.restraints {
            if let Some(position) = coordinates.get(restraint.atom) {
                result.restraints +=
                    restraint.force * squared_distance(*position, restraint.reference);
            }
        }
        Ok(result)
    }

    /// Return each proper/improper torsion term without collapsing distinct
    /// Fourier terms. This is a diagnostic API used to attribute
    /// glycosidic-bond torsions in ReGlyco reports.
    pub fn torsion_energy_contributions(
        &self,
        coordinates: &[Vec3],
    ) -> Result<Vec<TorsionEnergyContribution>> {
        validate_coordinates(self.system.atom_count(), coordinates)?;
        Ok(self
            .system
            .dihedrals()
            .iter()
            .map(|torsion| {
                let atoms = torsion.atoms();
                let phi = dihedral(
                    coordinates[atoms[0]],
                    coordinates[atoms[1]],
                    coordinates[atoms[2]],
                    coordinates[atoms[3]],
                );
                TorsionEnergyContribution {
                    atoms,
                    energy: torsion.force()
                        * (1.0 + ((torsion.periodicity() as f64) * phi - torsion.phase()).cos()),
                    improper: torsion.is_improper(),
                }
            })
            .collect())
    }
}

#[cfg(test)]
#[derive(Clone)]
struct Dual {
    value: f64,
    gradient: Vec<f64>,
}

#[cfg(test)]
impl Dual {
    fn constant(value: f64, dimension: usize) -> Self {
        Self {
            value,
            gradient: vec![0.0; dimension],
        }
    }

    fn coordinate(value: f64, dimension: usize, offset: Option<usize>) -> Self {
        let mut result = Self::constant(value, dimension);
        if let Some(offset) = offset {
            result.gradient[offset] = 1.0;
        }
        result
    }

    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            gradient: self
                .gradient
                .into_iter()
                .zip(other.gradient)
                .map(|(first, second)| first + second)
                .collect(),
        }
    }

    fn sub(self, other: Self) -> Self {
        self.add(other.scale(-1.0))
    }

    fn add_constant(mut self, value: f64) -> Self {
        self.value += value;
        self
    }

    fn scale(mut self, factor: f64) -> Self {
        self.value *= factor;
        for value in &mut self.gradient {
            *value *= factor;
        }
        self
    }

    fn mul(self, other: Self) -> Self {
        let first_value = self.value;
        let second_value = other.value;
        Self {
            value: first_value * second_value,
            gradient: self
                .gradient
                .into_iter()
                .zip(other.gradient)
                .map(|(first, second)| first * second_value + second * first_value)
                .collect(),
        }
    }

    fn reciprocal(self) -> Self {
        let value = 1.0 / self.value;
        let factor = -value * value;
        Self {
            value,
            gradient: self
                .gradient
                .into_iter()
                .map(|gradient| gradient * factor)
                .collect(),
        }
    }

    #[cfg(test)]
    fn div(self, other: Self) -> Self {
        self.mul(other.reciprocal())
    }

    fn sqrt(self) -> Self {
        let value = self.value.sqrt();
        let factor = 0.5 / value.max(1.0e-30);
        Self {
            value,
            gradient: self
                .gradient
                .into_iter()
                .map(|gradient| gradient * factor)
                .collect(),
        }
    }

    #[cfg(test)]
    fn exp(self) -> Self {
        let value = self.value.exp();
        Self {
            value,
            gradient: self
                .gradient
                .into_iter()
                .map(|gradient| gradient * value)
                .collect(),
        }
    }

    #[cfg(test)]
    fn ln(self) -> Self {
        let value = self.value.ln();
        let factor = 1.0 / self.value;
        Self {
            value,
            gradient: self
                .gradient
                .into_iter()
                .map(|gradient| gradient * factor)
                .collect(),
        }
    }

    #[cfg(test)]
    fn tanh(self) -> Self {
        let value = self.value.tanh();
        let factor = 1.0 - value * value;
        Self {
            value,
            gradient: self
                .gradient
                .into_iter()
                .map(|gradient| gradient * factor)
                .collect(),
        }
    }

    #[cfg(test)]
    fn powi(self, exponent: usize) -> Self {
        if exponent == 0 {
            return Self::constant(1.0, self.gradient.len());
        }
        let value = self.value.powi(exponent as i32);
        let factor = exponent as f64 * self.value.powi(exponent as i32 - 1);
        Self {
            value,
            gradient: self
                .gradient
                .into_iter()
                .map(|gradient| gradient * factor)
                .collect(),
        }
    }

    #[cfg(test)]
    fn abs(self) -> Self {
        if self.value < 0.0 {
            self.scale(-1.0)
        } else {
            self
        }
    }

    fn floor(self, minimum: f64) -> Self {
        if self.value < minimum {
            Self::constant(minimum, self.gradient.len())
        } else {
            self
        }
    }
}

#[cfg(test)]
#[derive(Clone)]
struct DualVec3 {
    x: Dual,
    y: Dual,
    z: Dual,
}

#[cfg(test)]
fn dual_subtract(first: &DualVec3, second: &DualVec3) -> DualVec3 {
    DualVec3 {
        x: first.x.clone().sub(second.x.clone()),
        y: first.y.clone().sub(second.y.clone()),
        z: first.z.clone().sub(second.z.clone()),
    }
}

#[cfg(test)]
fn dual_dot(first: &DualVec3, second: &DualVec3) -> Dual {
    first
        .x
        .clone()
        .mul(second.x.clone())
        .add(first.y.clone().mul(second.y.clone()))
        .add(first.z.clone().mul(second.z.clone()))
}

#[cfg(test)]
fn dual_squared_distance(first: &DualVec3, second: &DualVec3) -> Dual {
    let difference = dual_subtract(first, second);
    dual_dot(&difference, &difference)
}

#[cfg(test)]
fn dual_obc2(
    atoms: &[Atom],
    coordinates: &[DualVec3],
    options: &Obc2Options,
    dimension: usize,
) -> Dual {
    const OFFSET: f64 = 0.09;
    const ALPHA: f64 = 1.0;
    const BETA: f64 = 0.8;
    const GAMMA: f64 = 4.85;
    let mut born = Vec::with_capacity(atoms.len());
    for first in 0..atoms.len() {
        let radius = (atoms[first].gb_radius() - OFFSET).max(0.1);
        let mut integral = Dual::constant(0.0, dimension);
        for second in 0..atoms.len() {
            if first == second {
                continue;
            }
            let distance = dual_squared_distance(&coordinates[first], &coordinates[second])
                .sqrt()
                .floor(1.0e-8);
            let scaled = (atoms[second].gb_radius() - OFFSET).max(0.1) * atoms[second].gb_screen();
            if distance.value + scaled <= radius {
                continue;
            }
            let candidate = distance.clone().add_constant(-scaled).abs();
            let lower = if candidate.value < radius {
                Dual::constant(radius, dimension)
            } else {
                candidate
            };
            let upper = distance.clone().add_constant(scaled);
            if lower.value >= upper.value {
                continue;
            }
            let inverse_lower = lower.clone().reciprocal();
            let inverse_upper = upper.clone().reciprocal();
            let distance_term = distance
                .clone()
                .sub(Dual::constant(scaled * scaled, dimension).div(distance.clone()));
            let inverse_square_delta = inverse_upper
                .clone()
                .powi(2)
                .sub(inverse_lower.clone().powi(2));
            let logarithm = lower.clone().div(upper).ln();
            let term = inverse_lower
                .sub(inverse_upper)
                .add(distance_term.mul(inverse_square_delta).scale(0.25))
                .add(logarithm.div(distance).scale(0.5))
                .scale(0.5);
            integral = integral.add(term);
        }
        let psi = integral.scale(radius);
        let transformed = psi
            .clone()
            .scale(ALPHA)
            .sub(psi.clone().powi(2).scale(BETA))
            .add(psi.powi(3).scale(GAMMA))
            .tanh();
        let denominator = Dual::constant(1.0 / radius, dimension)
            .sub(transformed.scale(1.0 / atoms[first].gb_radius()))
            .floor(1.0e-6);
        born.push(denominator.reciprocal());
    }

    let dielectric = 1.0 / options.solute_dielectric - 1.0 / options.solvent_dielectric;
    let mut total = Dual::constant(0.0, dimension);
    for first in 0..atoms.len() {
        for second in first..atoms.len() {
            let distance2 = if first == second {
                Dual::constant(0.0, dimension)
            } else {
                dual_squared_distance(&coordinates[first], &coordinates[second])
            };
            let born_product = born[first].clone().mul(born[second].clone());
            let exponential = distance2
                .clone()
                .scale(-0.25)
                .div(born_product.clone())
                .exp();
            let denominator = distance2
                .add(born_product.mul(exponential))
                .sqrt()
                .floor(1.0e-8);
            let factor = if first == second { 0.5 } else { 1.0 };
            let coefficient = -factor
                * COULOMB_KCAL_ANGSTROM
                * dielectric
                * atoms[first].charge()
                * atoms[second].charge();
            total = total.add(denominator.reciprocal().scale(coefficient));
        }
    }
    for (atom, born) in atoms.iter().zip(&born) {
        let radius = atom.gb_radius();
        let coefficient = 4.0
            * std::f64::consts::PI
            * options.surface_tension
            * (radius + options.probe_radius).powi(2);
        total = total.add(
            Dual::constant(radius, dimension)
                .div(born.clone())
                .powi(6)
                .scale(coefficient),
        );
    }
    total
}

/// Simple Verlet-style pair list for downstream high-throughput evaluators.
#[derive(Debug, Clone)]
pub struct NeighborList {
    pub pairs: Vec<(usize, usize)>,
    pub cutoff: f64,
    pub skin: f64,
    reference: Vec<Vec3>,
}

impl NeighborList {
    pub fn build(coordinates: &[Vec3], cutoff: f64, skin: f64) -> Result<Self> {
        if cutoff <= 0.0 || skin < 0.0 {
            return Err(EnergyError::InvalidConfiguration(
                "neighbor cutoff must be positive and skin non-negative".into(),
            ));
        }
        let limit2 = (cutoff + skin).powi(2);
        let mut pairs = Vec::new();
        for first in 0..coordinates.len() {
            for second in first + 1..coordinates.len() {
                if squared_distance(coordinates[first], coordinates[second]) <= limit2 {
                    pairs.push((first, second));
                }
            }
        }
        Ok(Self {
            pairs,
            cutoff,
            skin,
            reference: coordinates.to_vec(),
        })
    }

    pub fn needs_rebuild(&self, coordinates: &[Vec3]) -> bool {
        coordinates.len() != self.reference.len()
            || coordinates
                .iter()
                .zip(&self.reference)
                .any(|(current, original)| {
                    squared_distance(*current, *original) > (self.skin * 0.5).powi(2)
                })
    }
}

fn obc2_born_radii(atoms: &[Atom], coordinates: &[Vec3]) -> Vec<f64> {
    if atoms.len() >= 128 {
        return (0..atoms.len())
            .into_par_iter()
            .map(|first| obc2_born_radius(first, atoms, coordinates))
            .collect();
    }
    (0..atoms.len())
        .map(|first| obc2_born_radius(first, atoms, coordinates))
        .collect()
}

fn obc2_born_radius(first: usize, atoms: &[Atom], coordinates: &[Vec3]) -> f64 {
    const OFFSET: f64 = 0.09;
    const ALPHA: f64 = 1.0;
    const BETA: f64 = 0.8;
    const GAMMA: f64 = 4.85;
    let radius = (atoms[first].gb_radius() - OFFSET).max(0.1);
    let mut integral = 0.0;
    for second in 0..atoms.len() {
        if first == second {
            continue;
        }
        let distance = distance(coordinates[first], coordinates[second]).max(1.0e-8);
        let scaled = (atoms[second].gb_radius() - OFFSET).max(0.1) * atoms[second].gb_screen();
        if distance + scaled <= radius {
            continue;
        }
        let lower = radius.max((distance - scaled).abs());
        let upper = distance + scaled;
        if lower >= upper {
            continue;
        }
        integral += 0.5
            * (1.0 / lower - 1.0 / upper
                + 0.25
                    * (distance - scaled * scaled / distance)
                    * (1.0 / (upper * upper) - 1.0 / (lower * lower))
                + 0.5 / distance * (lower / upper).ln());
    }
    let psi = radius * integral;
    let tanh = (ALPHA * psi - BETA * psi * psi + GAMMA * psi.powi(3)).tanh();
    1.0 / (1.0 / radius - tanh / atoms[first].gb_radius()).max(1.0e-6)
}

thread_local! {
    /// Reused buffer for the torsion part of [`EnergyEvaluator::total_and_gradient_into`], so the
    /// search's millions of calls allocate nothing.
    static TORSION_SCRATCH: std::cell::RefCell<Vec<Vec3>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reused columns of the vectorised pair loop (`EnergyEvaluator::neutral_pair_terms`).
    static PAIR_SCRATCH: std::cell::RefCell<Option<Box<PairBlock>>> = const { std::cell::RefCell::new(None) };
}

/// Per pair of a block: the Lennard-Jones energy and the force scale (`derivative / radius`) of the
/// scalar loop in `total_and_gradient_into`, written as the same IEEE operations in the same order:
/// `norm(vector).max(1e-8)`, `(sigma / radius).powi(6)` (which LLVM expands to `x^2 * (x^2 * x^2)`),
/// the energy `epsilon * (r6^2 - 2 r6) / scnb` and the derivative `12 epsilon (r6 - r6^2) / (scnb r)`.
/// The pairs are independent, so two are done per SIMD instruction where the target has 128-bit
/// vectors (NEON on aarch64, SIMD128 in WebAssembly): every lane operation (add, multiply, divide,
/// square root) is the same correctly rounded IEEE operation as the scalar one, and nothing is fused,
/// so each lane gives the scalar result bit for bit. `max` is a comparison and a select, which gives
/// `f64::max`'s value for every input, a NaN length included (`f64::max(NaN, x)` is `x`).
#[allow(clippy::too_many_arguments)]
fn neutral_pair_block(
    dx: &[f64],
    dy: &[f64],
    dz: &[f64],
    sigma: &[f64],
    epsilon: &[f64],
    scnb: &[f64],
    unit_scnb: bool,
    energy: &mut [f64],
    scale: &mut [f64],
) {
    let m = dx.len();
    assert!(
        dy.len() == m && dz.len() == m && sigma.len() == m && epsilon.len() == m && scnb.len() == m
    );
    assert!(energy.len() == m && scale.len() == m);
    let done = neutral_pair_block_simd(dx, dy, dz, sigma, epsilon, scnb, unit_scnb, energy, scale);
    for k in done..m {
        let length = (dx[k] * dx[k] + dy[k] * dy[k] + dz[k] * dz[k]).sqrt();
        let radius = if length >= 1.0e-8 { length } else { 1.0e-8 };
        let ratio = sigma[k] / radius;
        let ratio2 = ratio * ratio;
        let ratio6 = ratio2 * (ratio2 * ratio2);
        energy[k] = epsilon[k] * (ratio6 * ratio6 - 2.0 * ratio6) / scnb[k];
        let derivative = 12.0 * epsilon[k] * (ratio6 - ratio6 * ratio6) / (scnb[k] * radius);
        scale[k] = derivative / radius;
    }
}

/// The pairs of `neutral_pair_block` two at a time; returns how many it did (the rest is scalar).
/// The slices have equal lengths (checked by the caller).
#[allow(unused_macros)]
macro_rules! pair_kernel {
    ($dx:ident, $dy:ident, $dz:ident, $sigma:ident, $epsilon:ident, $scnb:ident, $unit:ident, $energy:ident, $scale:ident,
     load = $load:path, store = $store:path, splat = $splat:path, add = $add:path, sub = $sub:path, mul = $mul:path,
     div = $div:path, sqrt = $sqrt:path, select_ge = $select_ge:expr) => {{
        let lanes = $dx.len() / 2 * 2;
        let floor = $splat(1.0e-8);
        let two = $splat(2.0);
        let twelve = $splat(12.0);
        let mut k = 0;
        while k < lanes {
            // SAFETY: k + 1 < len for every slice
            let (x, y, z, sigma, epsilon, scnb) = unsafe {
                (
                    $load($dx.as_ptr().add(k)),
                    $load($dy.as_ptr().add(k)),
                    $load($dz.as_ptr().add(k)),
                    $load($sigma.as_ptr().add(k)),
                    $load($epsilon.as_ptr().add(k)),
                    $load($scnb.as_ptr().add(k)),
                )
            };
            let length = $sqrt($add($add($mul(x, x), $mul(y, y)), $mul(z, z)));
            let radius = $select_ge(length, floor);
            let ratio = $div(sigma, radius);
            let ratio2 = $mul(ratio, ratio);
            let ratio6 = $mul(ratio2, $mul(ratio2, ratio2));
            // with every scnb 1: `x / 1` is `x` and `1 * r` is `r`, exactly
            let energy = $mul(epsilon, $sub($mul(ratio6, ratio6), $mul(two, ratio6)));
            let energy = if $unit { energy } else { $div(energy, scnb) };
            let numerator = $mul($mul(twelve, epsilon), $sub(ratio6, $mul(ratio6, ratio6)));
            let derivative = if $unit {
                $div(numerator, radius)
            } else {
                $div(numerator, $mul(scnb, radius))
            };
            let scale = $div(derivative, radius);
            unsafe {
                $store($energy.as_mut_ptr().add(k), energy);
                $store($scale.as_mut_ptr().add(k), scale);
            }
            k += 2;
        }
        lanes
    }};
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments, unused_unsafe)]
#[inline(always)]
fn neutral_pair_block_simd(
    dx: &[f64],
    dy: &[f64],
    dz: &[f64],
    sigma: &[f64],
    epsilon: &[f64],
    scnb: &[f64],
    unit_scnb: bool,
    energy: &mut [f64],
    scale: &mut [f64],
) -> usize {
    use core::arch::aarch64::{
        float64x2_t, vaddq_f64, vbslq_f64, vcgeq_f64, vdivq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64,
        vsqrtq_f64, vst1q_f64, vsubq_f64,
    };
    // NEON is part of the aarch64 baseline
    unsafe fn load(p: *const f64) -> float64x2_t {
        unsafe { vld1q_f64(p) }
    }
    unsafe fn store(p: *mut f64, v: float64x2_t) {
        unsafe { vst1q_f64(p, v) }
    }
    let ge = |a: float64x2_t, b: float64x2_t| unsafe { vbslq_f64(vcgeq_f64(a, b), a, b) };
    // SAFETY: NEON is part of the aarch64 baseline; the loads and stores stay inside the slices
    unsafe {
        pair_kernel!(
            dx,
            dy,
            dz,
            sigma,
            epsilon,
            scnb,
            unit_scnb,
            energy,
            scale,
            load = load,
            store = store,
            splat = vdupq_n_f64,
            add = vaddq_f64,
            sub = vsubq_f64,
            mul = vmulq_f64,
            div = vdivq_f64,
            sqrt = vsqrtq_f64,
            select_ge = ge
        )
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn neutral_pair_block_simd(
    dx: &[f64],
    dy: &[f64],
    dz: &[f64],
    sigma: &[f64],
    epsilon: &[f64],
    scnb: &[f64],
    unit_scnb: bool,
    energy: &mut [f64],
    scale: &mut [f64],
) -> usize {
    use core::arch::wasm32::{
        f64x2_add, f64x2_div, f64x2_ge, f64x2_mul, f64x2_splat, f64x2_sqrt, f64x2_sub, v128,
        v128_bitselect, v128_load, v128_store,
    };
    unsafe fn load(p: *const f64) -> v128 {
        unsafe { v128_load(p as *const v128) }
    }
    unsafe fn store(p: *mut f64, v: v128) {
        unsafe { v128_store(p as *mut v128, v) }
    }
    let ge = |a: v128, b: v128| v128_bitselect(a, b, f64x2_ge(a, b));
    pair_kernel!(
        dx,
        dy,
        dz,
        sigma,
        epsilon,
        scnb,
        unit_scnb,
        energy,
        scale,
        load = load,
        store = store,
        splat = f64x2_splat,
        add = f64x2_add,
        sub = f64x2_sub,
        mul = f64x2_mul,
        div = f64x2_div,
        sqrt = f64x2_sqrt,
        select_ge = ge
    )
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn neutral_pair_block_simd(
    _dx: &[f64],
    _dy: &[f64],
    _dz: &[f64],
    _sigma: &[f64],
    _epsilon: &[f64],
    _scnb: &[f64],
    _unit_scnb: bool,
    _energy: &mut [f64],
    _scale: &mut [f64],
) -> usize {
    0
}

fn validate_coordinates(expected: usize, coordinates: &[Vec3]) -> Result<()> {
    if coordinates.len() != expected {
        return Err(EnergyError::CoordinateCount {
            expected,
            received: coordinates.len(),
        });
    }
    if coordinates
        .iter()
        .any(|point| !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite())
    {
        return Err(EnergyError::NonFiniteCoordinate);
    }
    Ok(())
}

fn ordered(first: usize, second: usize) -> (usize, usize) {
    if first < second {
        (first, second)
    } else {
        (second, first)
    }
}

fn distance(first: Vec3, second: Vec3) -> f64 {
    squared_distance(first, second).sqrt()
}

fn squared_distance(first: Vec3, second: Vec3) -> f64 {
    (first.x - second.x).powi(2) + (first.y - second.y).powi(2) + (first.z - second.z).powi(2)
}

/// Produce deterministic nonbonded candidate pairs. With no cutoff this is
/// the complete upper triangle. With a cutoff, atoms are binned in cubic
/// cells so large fixed proteins are not rescanned for every glycan pose.
fn nonbonded_pairs(coordinates: &[Vec3], cutoff: Option<f64>) -> Vec<(usize, usize)> {
    let Some(cutoff) = cutoff else {
        return (0..coordinates.len())
            .flat_map(|first| (first + 1..coordinates.len()).map(move |second| (first, second)))
            .collect();
    };
    let key = |point: Vec3| {
        (
            (point.x / cutoff).floor() as i32,
            (point.y / cutoff).floor() as i32,
            (point.z / cutoff).floor() as i32,
        )
    };
    let mut cells = BTreeMap::<(i32, i32, i32), Vec<usize>>::new();
    for (atom, point) in coordinates.iter().copied().enumerate() {
        cells.entry(key(point)).or_default().push(atom);
    }
    let cutoff2 = cutoff * cutoff;
    let mut pairs = Vec::new();
    for (first, point) in coordinates.iter().copied().enumerate() {
        let (cx, cy, cz) = key(point);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(atoms) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &second in atoms {
                            if second > first
                                && squared_distance(point, coordinates[second]) <= cutoff2
                            {
                                pairs.push((first, second));
                            }
                        }
                    }
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

fn selected_nonbonded_pairs(
    coordinates: &[Vec3],
    cutoff: Option<f64>,
    selection: &AtomSelection,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    if let Some(cutoff) = cutoff {
        let (cells, key) = spatial_cells(coordinates, cutoff);
        let cutoff2 = cutoff * cutoff;
        for first in selection.indices() {
            let (cx, cy, cz) = key(coordinates[first]);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(atoms) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &second in atoms {
                                if first != second
                                    && squared_distance(coordinates[first], coordinates[second])
                                        <= cutoff2
                                {
                                    pairs.push(ordered(first, second));
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        for first in selection.indices() {
            for second in 0..coordinates.len() {
                if first != second {
                    pairs.push(ordered(first, second));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

fn cross_nonbonded_pairs(
    coordinates: &[Vec3],
    cutoff: Option<f64>,
    first_group: &AtomGroupMask,
    second_group: &AtomGroupMask,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    if let Some(cutoff) = cutoff {
        let (cells, key) = spatial_cells(coordinates, cutoff);
        let cutoff2 = cutoff * cutoff;
        for first in first_group.indices() {
            let (cx, cy, cz) = key(coordinates[first]);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(atoms) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &second in atoms {
                                if second_group.contains(second)
                                    && squared_distance(coordinates[first], coordinates[second])
                                        <= cutoff2
                                {
                                    pairs.push(ordered(first, second));
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        for first in first_group.indices() {
            for second in second_group.indices() {
                pairs.push(ordered(first, second));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

type CellKey = (i32, i32, i32);
fn spatial_cells(
    coordinates: &[Vec3],
    cutoff: f64,
) -> (BTreeMap<CellKey, Vec<usize>>, impl Fn(Vec3) -> CellKey) {
    let key = move |point: Vec3| {
        (
            (point.x / cutoff).floor() as i32,
            (point.y / cutoff).floor() as i32,
            (point.z / cutoff).floor() as i32,
        )
    };
    let mut cells = BTreeMap::<CellKey, Vec<usize>>::new();
    for (atom, point) in coordinates.iter().copied().enumerate() {
        cells.entry(key(point)).or_default().push(atom);
    }
    (cells, key)
}

fn angle_value(first: Vec3, center: Vec3, third: Vec3) -> f64 {
    let left = subtract(first, center);
    let right = subtract(third, center);
    (dot(left, right) / (norm(left) * norm(right)).max(1.0e-30))
        .clamp(-1.0, 1.0)
        .acos()
}

fn dihedral(first: Vec3, second: Vec3, third: Vec3, fourth: Vec3) -> f64 {
    let b0 = subtract(first, second);
    let b1 = subtract(third, second);
    let b2 = subtract(fourth, third);
    let b1_normalized = scale(b1, 1.0 / norm(b1).max(1.0e-30));
    let v = subtract(b0, scale(b1_normalized, dot(b0, b1_normalized)));
    let w = subtract(b2, scale(b1_normalized, dot(b2, b1_normalized)));
    dot(cross(b1_normalized, v), w).atan2(dot(v, w))
}

fn subtract(first: Vec3, second: Vec3) -> Vec3 {
    Vec3 {
        x: first.x - second.x,
        y: first.y - second.y,
        z: first.z - second.z,
    }
}

fn scale(vector: Vec3, factor: f64) -> Vec3 {
    Vec3 {
        x: vector.x * factor,
        y: vector.y * factor,
        z: vector.z * factor,
    }
}

fn add_scaled(target: &mut Vec3, vector: Vec3, factor: f64) {
    target.x += vector.x * factor;
    target.y += vector.y * factor;
    target.z += vector.z * factor;
}

fn dot(first: Vec3, second: Vec3) -> f64 {
    first.x * second.x + first.y * second.y + first.z * second.z
}

fn cross(first: Vec3, second: Vec3) -> Vec3 {
    Vec3 {
        x: first.y * second.z - first.z * second.y,
        y: first.z * second.x - first.x * second.z,
        z: first.x * second.y - first.y * second.x,
    }
}

fn norm(vector: Vec3) -> f64 {
    dot(vector, vector).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glysys::{BuildOptions, SystemBuilder};

    /// The vectorised pair kernel against the scalar loop it replaces, written out as that loop has it
    /// (`norm(v).max(1e-8)`, `powi(6)`, the energy and the derivative over `scnb`), bit for bit: every
    /// block length (odd ones leave a scalar tail), radii below the 1e-8 floor, a zero vector, and
    /// both kinds of `scnb`.
    #[test]
    fn neutral_pair_kernel_matches_the_scalar_loop_bit_for_bit() {
        let mut state = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for m in [0usize, 1, 2, 3, 7, 64, 255, 256] {
            for unit in [true, false] {
                let mut dx = Vec::new();
                let (mut dy, mut dz, mut sigma, mut epsilon, mut scnb) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for k in 0..m {
                    let scale = match k % 9 {
                        0 => 1.0e-10, // under the floor
                        1 => 0.0,     // a zero vector
                        2 => 0.3,
                        _ => 12.0,
                    };
                    dx.push(scale * (next() - 0.5));
                    dy.push(scale * (next() - 0.5));
                    dz.push(scale * (next() - 0.5));
                    sigma.push(2.5 + 2.0 * next());
                    epsilon.push(0.02 + 0.2 * next());
                    scnb.push(if unit {
                        1.0
                    } else if k % 2 == 0 {
                        2.0
                    } else {
                        1.0
                    });
                }
                let (mut energy, mut scale) = (vec![0.0; m], vec![0.0; m]);
                let all_unit = scnb.iter().all(|&s| s == 1.0);
                neutral_pair_block(
                    &dx,
                    &dy,
                    &dz,
                    &sigma,
                    &epsilon,
                    &scnb,
                    all_unit,
                    &mut energy,
                    &mut scale,
                );
                for k in 0..m {
                    let vector = Vec3 {
                        x: dx[k],
                        y: dy[k],
                        z: dz[k],
                    };
                    let radius = norm(vector).max(1.0e-8);
                    let ratio6 = (sigma[k] / radius).powi(6);
                    let e = epsilon[k] * (ratio6 * ratio6 - 2.0 * ratio6) / scnb[k];
                    let derivative =
                        12.0 * epsilon[k] * (ratio6 - ratio6 * ratio6) / (scnb[k] * radius);
                    assert_eq!(
                        energy[k].to_bits(),
                        e.to_bits(),
                        "energy, block {m}, pair {k}, unit {unit}"
                    );
                    assert_eq!(
                        scale[k].to_bits(),
                        (derivative / radius).to_bits(),
                        "scale, block {m}, pair {k}, unit {unit}"
                    );
                }
            }
        }
    }

    const DIPEPTIDE: &str = include_str!("../../../tests/fixtures/dipeptide.pdb");

    fn system() -> ParameterizedSystem {
        SystemBuilder::new(BuildOptions {
            add_water: false,
            add_ions: false,
            ..BuildOptions::default()
        })
        .unwrap()
        .prepare_pdb_str(DIPEPTIDE)
        .unwrap()
    }

    #[test]
    fn analytic_obc2_matches_full_forward_ad() {
        let system = system();
        let coordinates = system.coordinates();
        let n = coordinates.len();
        let points = coordinates
            .iter()
            .enumerate()
            .map(|(i, p)| DualVec3 {
                x: Dual::coordinate(p.x, 3 * n, Some(3 * i)),
                y: Dual::coordinate(p.y, 3 * n, Some(3 * i + 1)),
                z: Dual::coordinate(p.z, 3 * n, Some(3 * i + 2)),
            })
            .collect::<Vec<_>>();
        let options = Obc2Options::default();
        let reference = dual_obc2(system.atoms(), &points, &options, 3 * n);
        let actual = obc2::gradient(system.atoms(), &coordinates, &options);
        for (i, g) in actual.iter().enumerate() {
            for (axis, value) in [g.x, g.y, g.z].into_iter().enumerate() {
                let expected = reference.gradient[3 * i + axis];
                assert!(
                    (value - expected).abs() < 1e-8 * (1.0 + expected.abs()),
                    "atom={i}, axis={axis}, actual={value}, expected={expected}"
                );
            }
        }
    }

    #[test]
    fn evaluates_all_major_energy_components() {
        let system = system();
        let evaluator = EnergyEvaluator::new(&system, EnergyOptions::default()).unwrap();
        let result = evaluator.energy(&system.coordinates()).unwrap();
        assert!(result.total().is_finite());
        assert!(result.components.bonds >= 0.0);
        assert!(result.components.angles >= 0.0);
        assert!(result.components.generalized_born.is_finite());
    }

    #[test]
    fn gradients_match_an_independent_finite_difference() {
        let system = system();
        let evaluator = EnergyEvaluator::new(
            &system,
            EnergyOptions {
                obc2: None,
                ..EnergyOptions::default()
            },
        )
        .unwrap()
        .with_selection(AtomSelection::from_indices(system.atom_count(), [0]))
        .unwrap();
        let coordinates = system.coordinates();
        let result = evaluator.energy_and_gradient(&coordinates).unwrap();
        let gradient = result.gradients.unwrap()[0].x;
        assert!(gradient.is_finite());
        assert!(gradient.abs() > 1.0e-8);
        let mut plus = coordinates.clone();
        let mut minus = coordinates;
        plus[0].x += 2.0e-5;
        minus[0].x -= 2.0e-5;
        let expected = (evaluator.energy(&plus).unwrap().total()
            - evaluator.energy(&minus).unwrap().total())
            / 4.0e-5;
        assert!((gradient - expected).abs() < 2.0e-3);
    }

    #[test]
    fn obc2_gradient_matches_an_independent_finite_difference() {
        let system = system();
        let evaluator = EnergyEvaluator::new(&system, EnergyOptions::default())
            .unwrap()
            .with_selection(AtomSelection::from_indices(system.atom_count(), [0]))
            .unwrap();
        let coordinates = system.coordinates();
        let gradient = evaluator
            .energy_and_gradient(&coordinates)
            .unwrap()
            .gradients
            .unwrap()[0]
            .x;
        let mut plus = coordinates.clone();
        let mut minus = coordinates;
        plus[0].x += 2.0e-5;
        minus[0].x -= 2.0e-5;
        let expected = (evaluator.energy(&plus).unwrap().total()
            - evaluator.energy(&minus).unwrap().total())
            / 4.0e-5;
        assert!((gradient - expected).abs() < 5.0e-3);
    }

    #[test]
    fn neighbor_list_rebuilds_after_large_motion() {
        let mut coordinates = system().coordinates();
        let list = NeighborList::build(&coordinates, 8.0, 1.0).unwrap();
        coordinates[0].x += 0.6;
        assert!(list.needs_rebuild(&coordinates));
    }

    #[test]
    fn simd_interaction_matches_scalar_pair_sum() {
        let system = system();
        let midpoint = system.atom_count() / 2;
        let first = AtomGroupMask::from_indices(system.atom_count(), 0..midpoint);
        let second =
            AtomGroupMask::from_indices(system.atom_count(), midpoint..system.atom_count());
        let options = EnergyOptions {
            cutoff: Some(10.0),
            obc2: None,
            ..EnergyOptions::default()
        };
        let evaluator = EnergyEvaluator::new(&system, options).unwrap();
        let coordinates = system.coordinates();
        let simd = evaluator
            .interaction_energy(&coordinates, &first, &second)
            .unwrap();
        let mut scalar = InteractionEnergyComponents::default();
        for left in first.indices() {
            for right in second.indices() {
                let radius = distance(coordinates[left], coordinates[right]);
                if radius > 10.0 {
                    continue;
                }
                let pair = ordered(left, right);
                let scale = evaluator.one_four.get(&pair).copied();
                if system.exclusions()[left].contains(&right) && scale.is_none() {
                    continue;
                }
                let (scee, scnb) = scale.unwrap_or((1.0, 1.0));
                let a = &system.atoms()[left];
                let b = &system.atoms()[right];
                let sigma = a.lennard_jones_radius() + b.lennard_jones_radius();
                let epsilon = (a.lennard_jones_epsilon() * b.lennard_jones_epsilon()).sqrt();
                let ratio6 = (sigma / radius).powi(6);
                scalar.van_der_waals += epsilon * (ratio6 * ratio6 - 2.0 * ratio6) / scnb;
                scalar.electrostatics +=
                    COULOMB_KCAL_ANGSTROM * a.charge() * b.charge() / (radius * scee);
            }
        }
        assert!((simd.van_der_waals - scalar.van_der_waals).abs() < 1.0e-10);
        assert!((simd.electrostatics - scalar.electrostatics).abs() < 1.0e-10);
    }

    /// The cached selected-atoms pair list must reproduce, exactly and in order, the sequence the
    /// uncached path visited: the non-bonded energies are summed in that order, so a different
    /// sequence would move the last bits of the result.
    #[test]
    fn large_systems_stream_their_pairs_as_the_list_has_them() {
        let system = SystemBuilder::new(BuildOptions {
            add_water: false,
            add_ions: false,
            ..BuildOptions::default()
        })
        .unwrap()
        .prepare_pdb_str(include_str!("../../../tests/fixtures/crambin.pdb"))
        .unwrap();
        let evaluator = EnergyEvaluator::new(&system, EnergyOptions::default()).unwrap();
        let mut walked = Vec::new();
        evaluator.walk_pairs(system.atom_count(), |a, b, (scee, scnb)| {
            walked.push((a, b, scee, scnb))
        });
        assert_eq!(walked, evaluator.pair_list(system.atom_count()));
        // nothing is kept for a system past the limit
        assert!(caches_pairs(CACHED_PAIR_ATOMS) && !caches_pairs(CACHED_PAIR_ATOMS + 1));
    }

    #[test]
    fn cached_active_pairs_match_the_uncached_sequence() {
        let system = system();
        let coordinates = system.coordinates();
        let n = coordinates.len();
        let evaluator = EnergyEvaluator::new(
            &system,
            EnergyOptions {
                cutoff: None,
                ..EnergyOptions::default()
            },
        )
        .unwrap()
        .with_active_terms(AtomSelection::from_indices(n, (0..n).step_by(3)))
        .unwrap();

        // the sequence the old path produced: selected_nonbonded_pairs(.., None, ..) then the filter
        let exclusions = evaluator.system.exclusions();
        let mut expected = Vec::new();
        for (first, second) in selected_nonbonded_pairs(&coordinates, None, &evaluator.selection) {
            let scale = evaluator.one_four.get(&ordered(first, second)).copied();
            if exclusions[first].contains(&second) && scale.is_none() {
                continue;
            }
            let (scee, scnb) = scale.unwrap_or((1.0, 1.0));
            expected.push((first as u32, second as u32, scee, scnb));
        }

        assert!(!expected.is_empty(), "the fixture must produce pairs");
        assert_eq!(evaluator.active_pair_list(n), expected.as_slice());

        // and the visited sequence through the public entry point agrees too
        let mut visited = Vec::new();
        evaluator.for_each_nonbonded_pair(&coordinates, |first, second, (scee, scnb)| {
            visited.push((first as u32, second as u32, scee, scnb));
        });
        assert_eq!(visited, expected);
    }
}
