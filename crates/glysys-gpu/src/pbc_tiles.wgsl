//! Tiled periodic nonbonded engine (OpenMM-style atom blocks).
//!
//! Atoms are ordered along a Hilbert curve of a fine periodic grid and grouped
//! into blocks of 32. Every Verlet rebuild recomputes the block bounding boxes
//! and, for each block I, the atoms of every other block that lie within
//! cutoff + skin of block I's box. Those atoms are packed into 32-wide tiles,
//! preceded by block I's own diagonal tile, with one exclusion mask per block
//! atom. Each pair is evaluated from both of its blocks, so a block's pair
//! gradients are computed by the workgroups of that block alone, without
//! atomics or a j-scatter. Excluded and 1-4 pairs are masked here; 1-4 pairs
//! are evaluated by the per-term bonded kernel with their Amber scales
//! (OpenMM exceptions).
//!
//! Electrostatics are reaction field or, with `PME`, the direct-space part of
//! particle-mesh Ewald: regular pairs use `qq erfc(alpha r)/r` and every
//! excluded pair (1-4 pairs included) gets the correction `-qq erf(alpha r)/r`
//! from the bonded kernel, which removes what the mesh adds for that pair.
//! The mesh itself is `pbc_pme.wgsl`.
//!
//! Bonded forces and all energies are accumulated as 64-bit two's-complement
//! fixed point (scale 2^32) held in pairs of u32 words. Integer addition is
//! associative, so totals do not depend on workgroup scheduling; pair
//! gradients follow a fixed tile and lane order, and the atom order and tile
//! contents are deterministic functions of the positions at the rebuild.
//! Identical inputs therefore give identical bits on a given device.
//!
//! Only core WGSL is used (no subgroups, no 64-bit or float atomics), and each
//! entry point binds at most eight storage buffers, within default WebGPU
//! limits. Each pipeline uses an automatic layout of the bindings it touches.

struct TileConfig {
  sizes: vec4<u32>,     // atoms, blocks, tiles per block, far-exclusion offset in `atoms`
  box_: vec4<f32>,      // unused (boxes below), unused, unused, cutoff
  rf: vec4<f32>,        // krf, crf, list radius (cutoff + skin), half skin
  grid: vec4<u32>,      // sort cells per axis (2^bits), bits, pair workgroups per block, bucket count
  work: vec4<u32>,      // `work` offsets: order, bucket of atom, counts, starts
  work2: vec4<u32>,     // `work` offsets: scan partials, block tiles, tile atoms, tile masks
  work3: vec4<u32>,     // `work` offsets: reference positions, counters; aux status, aux rebuild
  terms: vec4<u32>,     // exceptions, bonds, angles, torsions (all terms)
  dyn_terms: vec4<u32>, // bonds, angles without constrained terms; scan groups; far exclusions
  offsets: vec4<u32>,   // `terms` offsets: bonds, angles, torsions; exceptions offset in `atoms`
  ewald: vec4<f32>,     // 2 / cutoff^2, Ewald coefficient, spare, spare
  ewald_terms: vec4<u32>, // excluded-pair corrections: all, without rigid water; `terms` offset; spare
  // Degree-15 polynomials in u = 2 r^2 / cutoff^2 - 1 (monomial coefficients,
  // fitted on the host): alpha^3 P_F and alpha P_V of the Ewald pair term.
  ewald_force: array<vec4<f32>, 4>,
  ewald_energy: array<vec4<f32>, 4>,
  // Box lengths (A) of every replica of a batch; `box_.xyz` is not used.
  boxes: array<vec4<f32>, MAX_REPLICAS>,
}

struct Special { other: u32, scee: f32, scnb: f32, spare: u32 }

@group(0) @binding(0) var<uniform> tc: TileConfig;
// sys[2i] = (charge, sigma, epsilon, mass); sys[2i+1] = position.
@group(0) @binding(1) var<storage, read> sys: array<vec4<f32>>;
// Legacy PBC metadata: numerical status, rebuild flag and rebuild counter.
@group(0) @binding(2) var<storage, read_write> aux: array<atomic<u32>>;
// atoms[i] = (sigma, sqrt(epsilon), charge, molecule bits) for i < n;
// atoms[n + i] = (specials start, end, 64-bit exclusion window) bits;
// 1-4 exceptions and far exclusion pairs follow.
@group(0) @binding(3) var<storage, read> atoms: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> specials: array<Special>;
@group(0) @binding(5) var<storage, read_write> work: array<atomic<u32>>;
// blocks[2b] = (center, needs per-pair minimum image); blocks[2b+1] = half extent.
@group(0) @binding(6) var<storage, read_write> blocks: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> bcoords: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> terms: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> args: array<u32>;
// Pair (nonbonded) gradient per atom, written once per evaluation by the
// atom's block; bonded and 1-4 terms accumulate separately in `acc`.
@group(0) @binding(12) var<storage, read_write> pair_grad: array<vec4<f32>>;
// The same `work` buffer viewed without atomics for kernels that only read
// it. Atomic loads of shared words would serialize across workgroups.
@group(0) @binding(13) var<storage, read> work_ro: array<u32>;
// The block atoms' pair gradients from the second and later of the
// workgroups that share a block's tiles, index (S block + w) 32 + lane.
@group(0) @binding(14) var<storage, read_write> part_grad: array<vec4<f32>>;

override COMPUTE_ENERGY: bool = false;
override INCLUDE_CONSTRAINED: bool = true;
override PME: bool = false;
override ALCHEMICAL: bool = false;
override HAS_C4: bool = false;

fn pair_c4(
  r2: f32,
  cutoff2: f32,
  sigma: f32,
  c4_ij: f32,
  lam: f32,
  alpha_sc: f32,
  softcore: bool,
) -> vec2<f32> {
  if (c4_ij <= 0.0 || lam == 0.0) {
    return vec2<f32>(0.0, 0.0);
  }
  let r2s = max(r2, 1e-12);
  if (!softcore || lam >= 1.0) {
    let inv_r2 = 1.0 / r2s;
    let inv_r4 = inv_r2 * inv_r2;
    let inv_rc4 = 1.0 / (cutoff2 * cutoff2);
    let energy = -lam * c4_ij * (inv_r4 - inv_rc4);
    let fmag = 4.0 * lam * c4_ij * inv_r4 * inv_r2;
    return vec2<f32>(energy, fmag);
  }
  let s2 = sigma * sigma;
  let s6 = 0.5 * s2 * s2 * s2 * alpha_sc * (1.0 - lam);
  let r4 = r2s * r2s;
  let r6 = r4 * r2s;
  let rc6 = cutoff2 * cutoff2 * cutoff2;
  let reff6 = max(s6 + r6, 1e-18);
  let rceff6 = max(s6 + rc6, 1e-18);
  let inv_reff2 = 1.0 / pow(reff6, 1.0 / 3.0);
  let inv_reff4 = inv_reff2 * inv_reff2;
  let inv_rceff2 = 1.0 / pow(rceff6, 1.0 / 3.0);
  let inv_rceff4 = inv_rceff2 * inv_rceff2;
  let energy = -lam * c4_ij * (inv_reff4 - inv_rceff4);
  let fmag = 4.0 * lam * c4_ij * r4 * inv_reff4 * inv_reff4 * inv_reff2;
  return vec2<f32>(energy, fmag);
}

// Abramowitz & Stegun 7.1.26 erfc(x) (max error 1.5e-7) for alchemical
// cross-state excluded-pair corrections that exceed the direct-space cutoff,
// where the Estrin polynomial on [0, cutoff^2] is clamped.
fn erfc_as(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = poly * exp(-ax * ax);
  return select(y, 2.0 - y, x < 0.0);
}

fn pair_softcore_lj(r2: f32, sigma: f32, eps: f32, lam: f32, alpha_sc: f32) -> vec2<f32> {
  if (lam == 0.0 || eps == 0.0 || sigma <= 0.0) {
    return vec2<f32>(0.0, 0.0);
  }
  let r2s = max(r2, 1e-12);
  let r6 = r2s * r2s * r2s;
  let s2 = sigma * sigma;
  let s6 = s2 * s2 * s2;
  let x = alpha_sc * (1.0 - lam) + 2.0 * r6 / s6;
  let inv_x = 1.0 / x;
  let inv_x2 = inv_x * inv_x;
  let energy = 4.0 * lam * eps * (inv_x2 - inv_x);
  let r4 = r2s * r2s;
  let fmag = 48.0 * lam * eps * r4 * (x - 2.0) / (s6 * x * x * x);
  return vec2<f32>(energy, fmag);
}

// Batched replicas (docs/batched-replicas.md). The replica of a workgroup is
// its z index; every buffer that holds per-replica data holds the replicas
// one after another, each in the single-system layout, at these strides
// (elements of the buffer). One system: REPLICAS = 1, and the replica is the
// constant 0, so the offsets fold away.
override REPLICAS: u32 = 1u;
override SYS_STRIDE: u32 = 0u;
override AUX_STRIDE: u32 = 0u;
override WORK_STRIDE: u32 = 0u;
override BLOCKS_STRIDE: u32 = 0u;
override ACC_STRIDE: u32 = 0u;
override OUT_STRIDE: u32 = 0u;
override BCOORDS_STRIDE: u32 = 0u;
override GRAD_STRIDE: u32 = 0u;
override PART_STRIDE: u32 = 0u;
const MAX_REPLICAS: u32 = 256u;

var<private> replica: u32;
// First statement of every entry point: the replica of this invocation.
fn enter(z: u32) { replica = select(0u, z, REPLICAS > 1u); }
fn sys_at(k: u32) -> u32 { return replica * SYS_STRIDE + k; }
fn aux_at(k: u32) -> u32 { return replica * AUX_STRIDE + k; }
fn work_at(k: u32) -> u32 { return replica * WORK_STRIDE + k; }
fn blocks_at(k: u32) -> u32 { return replica * BLOCKS_STRIDE + k; }
fn acc_at(k: u32) -> u32 { return replica * ACC_STRIDE + k; }
fn out_at(k: u32) -> u32 { return replica * OUT_STRIDE + k; }
fn bc_at(k: u32) -> u32 { return replica * BCOORDS_STRIDE + k; }
fn grad_at(k: u32) -> u32 { return replica * GRAD_STRIDE + k; }
fn part_at(k: u32) -> u32 { return replica * PART_STRIDE + k; }
fn box_lengths() -> vec3<f32> { return tc.boxes[replica].xyz; }
fn status_word() -> u32 { return aux_at(tc.work3.z); }
fn rebuild_word() -> u32 { return aux_at(tc.work3.w); }

const U32MAX: u32 = 4294967295u;
const COULOMB: f32 = 332.063713299;
const WIDE: u32 = 32768u;

fn n_atoms() -> u32 { return tc.sizes.x; }
fn n_blocks() -> u32 { return tc.sizes.y; }
fn wide_index(group: vec3<u32>) -> u32 { return group.x + group.y * WIDE; }

fn min_image(d: vec3<f32>) -> vec3<f32> {
  let l = box_lengths();
  return d - l * round(d / l);
}

fn position(atom: u32) -> vec3<f32> { return sys[sys_at(2u * atom + 1u)].xyz; }

// Degree-15 polynomial by Estrin's scheme, operation for operation the CPU
// cluster kernel's `ewald_polynomial`.
fn estrin16(c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, c3: vec4<f32>, u: f32) -> f32 {
  let u2 = u * u;
  let u4 = u2 * u2;
  let u8 = u4 * u4;
  let q0 = (c0.x + c0.y * u) + (c0.z + c0.w * u) * u2;
  let q1 = (c1.x + c1.y * u) + (c1.z + c1.w * u) * u2;
  let q2 = (c2.x + c2.y * u) + (c2.z + c2.w * u) * u2;
  let q3 = (c3.x + c3.y * u) + (c3.z + c3.w * u) * u2;
  return (q0 + q1 * u4) + (q2 + q3 * u4) * u8;
}

// `blocks` holds two vec4 per block, one cached sorted position per slot,
// then the sorted slot of every atom, one element each (x: the slot's bits).
// The slots must not share an element: a store to one component of a vector
// may rewrite the whole vector, so two invocations writing different
// components of one vec4 race, and on Metal the loser's slot is lost. Each
// atom's element is written whole by the one invocation that owns the atom.
fn sorted_idx(slot: u32) -> u32 { return blocks_at(2u * n_blocks() + slot); }
fn rank_idx(atom: u32) -> u32 { return blocks_at(34u * n_blocks() + atom); }
fn rank_of(atom: u32) -> u32 { return bitcast<u32>(blocks[rank_idx(atom)].x); }

fn order_at(slot: u32) -> u32 { return atomicLoad(&work[work_at(tc.work.x + slot)]); }

// ---------------------------------------------------------------------------
// 64-bit fixed point in two u32 words: value = (hi:lo) * 2^-32, truncated
// toward zero. Negation is exact, so equal and opposite pair contributions
// cancel exactly.

fn fixed_from_f32(v: f32) -> vec2<u32> {
  let a = min(abs(v), 2147483520.0);
  let whole = floor(a);
  let lo = u32((a - whole) * 4294967296.0);
  let hi = u32(whole);
  if (v >= 0.0) { return vec2<u32>(lo, hi); }
  return vec2<u32>(~lo + 1u, ~hi + select(0u, 1u, lo == 0u));
}

fn f32_from_fixed(lo: u32, hi: u32) -> f32 {
  return f32(bitcast<i32>(hi)) + f32(lo) * 2.3283064365386963e-10;
}

// The words hold values in (-2^31, 2^31) (kcal/mol, or kcal/mol/A for a
// gradient). A term or a running sum beyond that would saturate or wrap
// around into a wrong value of either sign, which a minimiser takes for a
// real one (a clash at 1e11 kcal/mol read as -2.1e9); such an evaluation is
// flagged instead, and the host refuses it.
fn acc_add(word: u32, v: f32) {
  if (v == 0.0) { return; }
  if (!(abs(v) < 2147483520.0)) {
    atomicStore(&aux[status_word()], STATUS_FIXED_RANGE);
    return;
  }
  let x = fixed_from_f32(v);
  let old = atomicAdd(&acc[acc_at(word)], x.x);
  let carry = select(0u, 1u, old + x.x < old);
  let hi = x.y + carry;
  if (hi != 0u) {
    // Signed overflow of the high word: both operands of one sign and a
    // result of the other. (A sum that passes the limit on its way to a
    // representable total is flagged too; no physical total comes near.)
    let before = atomicAdd(&acc[acc_at(word) + 1u], hi);
    let after = before + hi;
    if (((before ^ hi) & 0x80000000u) == 0u && ((before ^ after) & 0x80000000u) != 0u) {
      atomicStore(&aux[status_word()], STATUS_FIXED_RANGE);
    }
  }
}

fn acc_read(word: u32) -> f32 {
  return f32_from_fixed(atomicLoad(&acc[acc_at(word)]), atomicLoad(&acc[acc_at(word) + 1u]));
}

fn acc_clear(word: u32) {
  atomicStore(&acc[acc_at(word)], 0u);
  atomicStore(&acc[acc_at(word) + 1u], 0u);
}

const STATUS_NONFINITE: u32 = 4u;
const STATUS_FIXED_RANGE: u32 = 11u;

fn add_gradient(atom: u32, g: vec3<f32>) {
  if (!all(abs(g) < vec3<f32>(1e18))) {
    atomicStore(&aux[status_word()], STATUS_NONFINITE);
    return;
  }
  acc_add(6u * atom, g.x);
  acc_add(6u * atom + 2u, g.y);
  acc_add(6u * atom + 4u, g.z);
}

// Energy slots: 0 LJ, 1 electrostatics, 2 evaluated directed pairs, 3 virial,
// 4 intermolecular pair virial, 5 bonds, 6 angles, 7 proper, 8 improper.
fn energy_word(slot: u32) -> u32 { return 6u * n_atoms() + 2u * slot; }

// ---------------------------------------------------------------------------
// Rebuild control. A rebuild is requested by a coordinate upload (aux flag)
// or by any atom moving at least half the skin from its rebuild position.

@compute @workgroup_size(128)
fn check_rebuild(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  if (i >= n_atoms()) { return; }
  let p = position(i);
  if (!all(abs(p) < vec3<f32>(1e20))) {
    atomicStore(&aux[status_word()], STATUS_NONFINITE);
    return;
  }
  if (atomicLoad(&aux[rebuild_word()]) != 0u) { return; }
  let k = work_at(tc.work3.x + 3u * i);
  let r = bitcast<vec3<f32>>(vec3<u32>(
    atomicLoad(&work[k]), atomicLoad(&work[k + 1u]), atomicLoad(&work[k + 2u])));
  let d = min_image(p - r);
  if (dot(d, d) >= tc.rf.w * tc.rf.w) { atomicStore(&aux[rebuild_word()], 1u); }
}

fn counter_idx(slot: u32) -> u32 { return work_at(tc.work3.y + slot); }
// counters: 1 tile overflow.

fn write_args(stage: u32, groups: u32, replicas: u32) {
  let x = min(groups, WIDE);
  args[3u * stage] = x;
  args[3u * stage + 1u] = select(1u, (groups + WIDE - 1u) / WIDE, groups > WIDE);
  args[3u * stage + 2u] = replicas;
  if (groups == 0u) { args[3u * stage + 1u] = 1u; }
}

// Indirect stages: 0 block bounds, 1 tile build, 2 far exclusions, 3 finish.
// The spatial resort is scheduled by the host on a fixed step cadence and
// always forces a rebuild, so only the rebuild depends on the device flag.
// A batch dispatches the stages for every replica when any one of them
// rebuilds; the workgroups of the others leave at once (`keeps_list`).
@compute @workgroup_size(1)
fn prepare_args() {
  var rebuild = false;
  for (var r = 0u; r < REPLICAS; r++) {
    rebuild = rebuild || atomicLoad(&aux[r * AUX_STRIDE + tc.work3.w]) != 0u;
  }
  let replicas = select(1u, REPLICAS, rebuild);
  write_args(0u, select(0u, n_blocks(), rebuild), replicas);
  write_args(1u, select(0u, n_blocks(), rebuild), replicas);
  write_args(2u, select(0u, tc.dyn_terms.w, rebuild), replicas);
  write_args(3u, select(0u, 1u, rebuild), replicas);
}

var<workgroup> list_flag: u32;

// Whether this workgroup's replica keeps its pair list in a rebuild stage
// that another replica needs. Every invocation calls it in uniform control
// flow; one system never gets here without its flag set.
fn keeps_list(lid: u32) -> bool {
  if (REPLICAS == 1u) { return false; }
  if (lid == 0u) { list_flag = atomicLoad(&aux[rebuild_word()]); }
  return workgroupUniformLoad(&list_flag) == 0u;
}

// ---------------------------------------------------------------------------
// Deterministic spatial sort: counting sort into Hilbert-ordered cells, then
// ascending atom index within each cell. The grid has 2^b cells on every
// axis, so consecutive cells along the curve are always face neighbours.

// Skilling's transposed Hilbert index of a cell in a 2^bits cube.
fn hilbert_index(cell: vec3<u32>, bits: u32) -> u32 {
  var x = array<u32, 3>(cell.x, cell.y, cell.z);
  let top = 1u << (bits - 1u);
  var q = top;
  while (q > 1u) {
    let p = q - 1u;
    for (var i = 0u; i < 3u; i++) {
      if ((x[i] & q) != 0u) {
        x[0] ^= p;
      } else {
        let t = (x[0] ^ x[i]) & p;
        x[0] ^= t;
        x[i] ^= t;
      }
    }
    q >>= 1u;
  }
  x[1] ^= x[0];
  x[2] ^= x[1];
  var t = 0u;
  q = top;
  while (q > 1u) {
    if ((x[2] & q) != 0u) { t ^= q - 1u; }
    q >>= 1u;
  }
  x[0] ^= t;
  x[1] ^= t;
  x[2] ^= t;
  var code = 0u;
  for (var k = bits; k > 0u; k--) {
    let bit = k - 1u;
    code = (code << 3u) | (((x[0] >> bit) & 1u) << 2u) | (((x[1] >> bit) & 1u) << 1u)
      | ((x[2] >> bit) & 1u);
  }
  return code;
}

fn bucket_of(p: vec3<f32>) -> u32 {
  let l = box_lengths();
  let w = p - l * floor(p / l);
  let g = f32(tc.grid.x);
  let c = vec3<u32>(clamp(floor(w * g / l), vec3<f32>(0.0), vec3<f32>(g - 1.0)));
  // Bounded whatever a non-finite position does to the clamp: the bucket
  // indexes this replica's counts, and a batch holds other replicas' next
  // to them (a valid cell's index is always below the bucket count).
  return min(hilbert_index(c, tc.grid.y), tc.grid.w - 1u);
}

// A resort changes block membership, so it always forces a list rebuild.
@compute @workgroup_size(128)
fn bucket_clear(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  if (id.x == 0u) { atomicStore(&aux[rebuild_word()], 1u); }
  if (id.x < tc.grid.w) { atomicStore(&work[work_at(tc.work.z + id.x)], 0u); }
}

@compute @workgroup_size(128)
fn bucket_count(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  if (i >= n_atoms()) { return; }
  let b = bucket_of(position(i));
  atomicStore(&work[work_at(tc.work.y + i)], b);
  atomicAdd(&work[work_at(tc.work.z + b)], 1u);
}

var<workgroup> scan_tmp: array<u32, 256>;

fn scan256(lid: u32, value: u32) -> u32 {
  scan_tmp[lid] = value;
  workgroupBarrier();
  for (var offset = 1u; offset < 256u; offset <<= 1u) {
    var add = 0u;
    if (lid >= offset) { add = scan_tmp[lid - offset]; }
    workgroupBarrier();
    scan_tmp[lid] += add;
    workgroupBarrier();
  }
  return scan_tmp[lid];
}

// Exclusive prefix of the bucket counts, 1024 buckets per workgroup.
@compute @workgroup_size(256)
fn scan_local(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let buckets = tc.grid.w;
  let base = (group.x * 256u + lid) * 4u;
  var local: array<u32, 4>;
  var sum = 0u;
  for (var k = 0u; k < 4u; k++) {
    var count = 0u;
    if (base + k < buckets) { count = atomicLoad(&work[work_at(tc.work.z + base + k)]); }
    local[k] = sum;
    sum += count;
  }
  let inclusive = scan256(lid, sum);
  let exclusive = inclusive - sum;
  for (var k = 0u; k < 4u; k++) {
    if (base + k < buckets) { atomicStore(&work[work_at(tc.work.w + base + k)], exclusive + local[k]); }
  }
  if (lid == 255u) { atomicStore(&work[work_at(tc.work2.x + group.x)], inclusive); }
}

@compute @workgroup_size(256)
fn scan_partials(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let groups = tc.dyn_terms.z;
  var local: array<u32, 8>;
  var sum = 0u;
  for (var k = 0u; k < 8u; k++) {
    let index = lid * 8u + k;
    var value = 0u;
    if (index < groups) { value = atomicLoad(&work[work_at(tc.work2.x + index)]); }
    local[k] = sum;
    sum += value;
  }
  let inclusive = scan256(lid, sum);
  let exclusive = inclusive - sum;
  for (var k = 0u; k < 8u; k++) {
    let index = lid * 8u + k;
    if (index < groups) { atomicStore(&work[work_at(tc.work2.x + index)], exclusive + local[k]); }
  }
  if (lid == 255u) { atomicStore(&work[work_at(tc.work.w + tc.grid.w)], inclusive); }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let offset = atomicLoad(&work[work_at(tc.work2.x + group.x)]);
  let base = (group.x * 256u + lid) * 4u;
  for (var k = 0u; k < 4u; k++) {
    if (base + k < tc.grid.w) { atomicAdd(&work[work_at(tc.work.w + base + k)], offset); }
  }
}

@compute @workgroup_size(128)
fn bucket_scatter(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  if (i >= n_atoms()) { return; }
  let b = atomicLoad(&work[work_at(tc.work.y + i)]);
  let slot = atomicLoad(&work[work_at(tc.work.w + b)]) + atomicSub(&work[work_at(tc.work.z + b)], 1u) - 1u;
  atomicStore(&work[work_at(tc.work.x + slot)], i);
}

// Scatter order within a cell depends on atomic timing; restoring ascending
// atom index makes the final order a pure function of the positions.
@compute @workgroup_size(128)
fn bucket_order(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let b = id.x;
  if (b >= tc.grid.w) { return; }
  let start = atomicLoad(&work[work_at(tc.work.w + b)]);
  let end = atomicLoad(&work[work_at(tc.work.w + b + 1u)]);
  // Physical cells hold a few atoms. Only pathological inputs (many
  // coincident atoms) exceed this bound; they keep scatter order rather than
  // risk a quadratic sort tripping a device watchdog.
  if (end - start > 256u) { return; }
  for (var k = start + 1u; k < end; k++) {
    let value = atomicLoad(&work[work_at(tc.work.x + k)]);
    var m = k;
    loop {
      if (m <= start) { break; }
      let previous = atomicLoad(&work[work_at(tc.work.x + m - 1u)]);
      if (previous <= value) { break; }
      atomicStore(&work[work_at(tc.work.x + m)], previous);
      m -= 1u;
    }
    atomicStore(&work[work_at(tc.work.x + m)], value);
  }
}

// ---------------------------------------------------------------------------
// Block bounding boxes, recorded in the minimum-image frame of the block's
// first atom so a block straddling a periodic face stays compact.

var<workgroup> bb_low: array<vec3<f32>, 32>;
var<workgroup> bb_high: array<vec3<f32>, 32>;

@compute @workgroup_size(32)
fn block_bounds(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  if (keeps_list(lid)) { return; }
  let block = wide_index(group);
  if (block >= n_blocks()) { return; }
  let anchor = position(order_at(32u * block));
  let atom = order_at(32u * block + lid);
  var low = vec3<f32>(1e30);
  var high = vec3<f32>(-1e30);
  var cached = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(atom));
  if (atom != U32MAX) {
    let p = position(atom);
    let relative = min_image(p - anchor);
    low = relative;
    high = relative;
    let bits = bitcast<vec3<u32>>(p);
    let k = work_at(tc.work3.x + 3u * atom);
    atomicStore(&work[k], bits.x);
    atomicStore(&work[k + 1u], bits.y);
    atomicStore(&work[k + 2u], bits.z);
    cached = vec4<f32>(p, bitcast<f32>(atom));
    blocks[rank_idx(atom)] = vec4<f32>(bitcast<f32>(32u * block + lid), 0.0, 0.0, 0.0);
  }
  // Sorted copy of the rebuild positions (w = atom index bits, all-ones for
  // padding) so tile building reads candidate blocks contiguously and
  // without atomic loads of words that many workgroups share.
  blocks[sorted_idx(32u * block + lid)] = cached;
  bb_low[lid] = low;
  bb_high[lid] = high;
  workgroupBarrier();
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      bb_low[lid] = min(bb_low[lid], bb_low[lid + stride]);
      bb_high[lid] = max(bb_high[lid], bb_high[lid + stride]);
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let center = anchor + 0.5 * (bb_low[0] + bb_high[0]);
    let half_extent = 0.5 * (bb_high[0] - bb_low[0]);
    let reach = half_extent + vec3<f32>(tc.box_.w + tc.rf.w);
    let per_pair = any(reach >= 0.5 * box_lengths());
    blocks[blocks_at(2u * block)] = vec4<f32>(center, select(0.0, 1.0, per_pair));
    blocks[blocks_at(2u * block + 1u)] = vec4<f32>(half_extent, 0.0);
  }
}

// ---------------------------------------------------------------------------
// Tile lists. Block I owns a diagonal tile plus tiles of the atoms of every
// other block that lie within the list radius of I's box, so each pair is
// listed from both sides and pair forces never scatter to another block. A
// workgroup counts the atoms, reserves a contiguous tile range, then repeats
// the traversal to fill it in block and lane order. Ranks come from popcounts
// of OR-combined ballots, which are independent of scheduling.

var<workgroup> tb_ballot: array<atomic<u32>, 2>;
var<workgroup> tb_sum: u32;
var<workgroup> tb_candidates: array<u32, 64>;
var<workgroup> tb_count: u32;
var<workgroup> tb_start: u32;
var<workgroup> tb_ok: u32;

// Workgroup-wide (rank, total) of `flag` over 64 lanes in lane order.
fn ballot64(lid: u32, flag: bool) -> vec2<u32> {
  if (lid == 0u) {
    atomicStore(&tb_ballot[0], 0u);
    atomicStore(&tb_ballot[1], 0u);
  }
  workgroupBarrier();
  if (flag) { atomicOr(&tb_ballot[lid >> 5u], 1u << (lid & 31u)); }
  workgroupBarrier();
  let low = atomicLoad(&tb_ballot[0]);
  let high = atomicLoad(&tb_ballot[1]);
  if (lid == 0u) { tb_sum = countOneBits(low) + countOneBits(high); }
  let total = workgroupUniformLoad(&tb_sum);
  let below = (1u << (lid & 31u)) - 1u;
  var rank = countOneBits(low & below);
  if (lid >= 32u) { rank = countOneBits(low) + countOneBits(high & below); }
  return vec2<u32>(rank, total);
}

fn box_gap2(a: u32, b: u32) -> f32 {
  let gap = max(
    abs(min_image(blocks[blocks_at(2u * a)].xyz - blocks[blocks_at(2u * b)].xyz))
      - blocks[blocks_at(2u * a + 1u)].xyz - blocks[blocks_at(2u * b + 1u)].xyz,
    vec3<f32>(0.0));
  return dot(gap, gap);
}

fn atom_gap2(block: u32, p: vec3<f32>) -> f32 {
  let gap = max(abs(min_image(p - blocks[blocks_at(2u * block)].xyz)) - blocks[blocks_at(2u * block + 1u)].xyz,
    vec3<f32>(0.0));
  return dot(gap, gap);
}

fn tile_atom_idx(tile: u32, slot: u32) -> u32 { return work_at(tc.work2.z + 32u * tile + slot); }
fn tile_mask_idx(tile: u32, slot: u32) -> u32 { return work_at(tc.work2.w + 32u * tile + slot); }

var<workgroup> tb_block_atom: array<u32, 32>;
var<workgroup> tb_block_window: array<vec2<u32>, 32>;
var<workgroup> tb_sorted_atom: array<u32, 32>;
var<workgroup> tb_sorted_row: array<u32, 32>;
var<workgroup> tb_masks: array<atomic<u32>, 64>;
var<workgroup> tb_offsets: array<u32, 64>;

// Exclusions within 32 atom indices are recorded per atom as a 64-bit window
// (bit k: atom index - 32 + k); `far_exclusions` handles the rest.
fn window_excludes(window: vec2<u32>, atom: u32, other: u32) -> bool {
  let offset = i32(other) - i32(atom) + 32;
  if (offset < 0 || offset >= 64) { return false; }
  let word = select(window.x, window.y, offset >= 32);
  return ((word >> (u32(offset) & 31u)) & 1u) != 0u;
}

// Clear the mask bits of block rows whose window excludes `partner` (in
// `slot` of `tile`). Only rows with atom indices in [partner - 31,
// partner + 32] can qualify; they are found by binary search over the block's
// atoms sorted by index, entirely in workgroup memory.
fn clear_window_exclusions(partner: u32, tile: u32, slot: u32) {
  let lowest = select(0u, partner - 31u, partner >= 31u);
  var low = 0u;
  var high = 32u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (tb_sorted_atom[middle] < lowest) { low = middle + 1u; } else { high = middle; }
  }
  for (var j = low; j < 32u; j++) {
    let atom = tb_sorted_atom[j];
    if (atom == U32MAX || atom > partner + 32u) { break; }
    let row = tb_sorted_row[j];
    if (atom != partner && window_excludes(tb_block_window[row], atom, partner)) {
      atomicAnd(&work[tile_mask_idx(tile, row)], ~(1u << slot));
    }
  }
}

// Block I owns tiles [I * stride, (I + 1) * stride): its diagonal tile then
// the packed atoms of nearby blocks in block and lane order. Candidate blocks
// are tested 32 atoms at a time against cached sorted positions; inclusion
// masks combine with workgroup atomicOr and a serial prefix places them, and
// exclusions clear mask bits with atomicAnd. Every combining operation is
// commutative, so the lists are a pure function of the rebuild positions.
@compute @workgroup_size(64)
fn tile_build(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  if (keeps_list(lid)) { return; }
  let block = wide_index(group);
  if (block >= n_blocks()) { return; }
  let blocks_total = n_blocks();
  let radius2 = tc.rf.z * tc.rf.z;
  let stride = tc.sizes.z;
  let start = block * stride;
  let slots = 32u * (stride - 1u);
  let lane = lid & 31u;
  let half = lid >> 5u;
  if (lid < 32u) {
    let atom = bitcast<u32>(blocks[sorted_idx(32u * block + lid)].w);
    tb_block_atom[lid] = atom;
    var window = vec2<u32>(0u);
    if (atom != U32MAX) { window = bitcast<vec2<u32>>(atoms[n_atoms() + atom].zw); }
    tb_block_window[lid] = window;
  }
  // Every reserved mask starts full; invalid slots and exclusions are
  // removed below.
  for (var word = lid; word < 32u * stride; word += 64u) {
    atomicStore(&work[tile_mask_idx(start, word)], 0xffffffffu);
  }
  workgroupBarrier();
  if (lid < 32u) {
    // Rank by atom index (padding last); ties cannot occur among real atoms.
    let atom = tb_block_atom[lid];
    var rank = 0u;
    for (var j = 0u; j < 32u; j++) {
      let other = tb_block_atom[j];
      if (other < atom || (other == atom && j < lid)) { rank += 1u; }
    }
    tb_sorted_atom[rank] = atom;
    tb_sorted_row[rank] = lid;
  }
  storageBarrier();
  workgroupBarrier();
  var total = 0u;
  for (var first = 0u; first < blocks_total; first += 64u) {
    let other = first + lid;
    let near = other < blocks_total && other != block && box_gap2(block, other) < radius2;
    let candidate = ballot64(lid, near);
    if (near) { tb_candidates[candidate.x] = other; }
    atomicStore(&tb_masks[lid], 0u);
    workgroupBarrier();
    for (var q = half; q < candidate.y; q += 2u) {
      let cached = blocks[sorted_idx(32u * tb_candidates[q] + lane)];
      if (bitcast<u32>(cached.w) != U32MAX && atom_gap2(block, cached.xyz) < radius2) {
        atomicOr(&tb_masks[q], 1u << lane);
      }
    }
    workgroupBarrier();
    if (lid == 0u) {
      var running = 0u;
      for (var q = 0u; q < candidate.y; q++) {
        tb_offsets[q] = running;
        running += countOneBits(atomicLoad(&tb_masks[q]));
      }
      tb_sum = running;
    }
    let added = workgroupUniformLoad(&tb_sum);
    for (var q = half; q < candidate.y; q += 2u) {
      let mask = atomicLoad(&tb_masks[q]);
      if (((mask >> lane) & 1u) == 0u) { continue; }
      let index = total + tb_offsets[q] + countOneBits(mask & ((1u << lane) - 1u));
      if (index >= slots) { continue; }
      let partner = bitcast<u32>(blocks[sorted_idx(32u * tb_candidates[q] + lane)].w);
      let tile = start + 1u + index / 32u;
      let slot = index % 32u;
      atomicStore(&work[tile_atom_idx(tile, slot)], partner);
      clear_window_exclusions(partner, tile, slot);
    }
    total += added;
    workgroupBarrier();
  }
  var tiles = 1u + (total + 31u) / 32u;
  if (total > slots) {
    tiles = 0u;
    if (lid == 0u) { atomicStore(&work[counter_idx(1u)], 1u); }
  }
  if (lid == 0u) {
    atomicStore(&work[work_at(tc.work2.y + 2u * block)], start);
    atomicStore(&work[work_at(tc.work2.y + 2u * block + 1u)], tiles);
  }
  if (tiles == 0u) { return; }
  for (var slot = total + lid; slot < 32u * (tiles - 1u); slot += 64u) {
    atomicStore(&work[tile_atom_idx(start + 1u + slot / 32u, slot % 32u)], U32MAX);
  }
  // Diagonal tile: the block's own atoms, without i == j or exclusions.
  if (lid < 32u) { atomicStore(&work[tile_atom_idx(start, lid)], tb_block_atom[lid]); }
  let row = lane;
  let row_atom = tb_block_atom[row];
  for (var t = half; t < tiles; t += 2u) {
    var keep = 0u;
    if (row_atom != U32MAX) {
      if (t == 0u) {
        let window = tb_block_window[row];
        for (var s = 0u; s < 32u; s++) {
          let other = tb_block_atom[s];
          if (s != row && other != U32MAX && !window_excludes(window, row_atom, other)) {
            keep |= 1u << s;
          }
        }
      } else {
        let filled = min(total - 32u * (t - 1u), 32u);
        keep = select((1u << filled) - 1u, 0xffffffffu, filled == 32u);
      }
    }
    atomicAnd(&work[tile_mask_idx(start + t, row)], keep);
  }
}

// Exclusions between atoms more than 32 indices apart (disulfides, glycan
// and other inter-residue links). One workgroup per directed pair (a, c)
// scans a's block tiles for c and clears that slot in a's row.
@compute @workgroup_size(64)
fn far_exclusions(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  if (keeps_list(lid)) { return; }
  let index = wide_index(group);
  if (index >= tc.dyn_terms.w) { return; }
  let pair = bitcast<vec2<u32>>(atoms[tc.sizes.w + index].xy);
  let rank = rank_of(pair.x);
  let block = rank / 32u;
  let row = rank % 32u;
  let start = atomicLoad(&work[work_at(tc.work2.y + 2u * block)]);
  let tiles = atomicLoad(&work[work_at(tc.work2.y + 2u * block + 1u)]);
  for (var slot = lid; slot < 32u * tiles; slot += 64u) {
    if (atomicLoad(&work[tile_atom_idx(start, slot)]) == pair.y) {
      atomicAnd(&work[tile_mask_idx(start + slot / 32u, row)], ~(1u << (slot % 32u)));
    }
  }
}

// An overflowed list stays dirty, so a retry cannot reuse partial tiles; the
// sticky capacity status reaches the host at its next poll.
@compute @workgroup_size(1)
fn finish_rebuild(@builtin(workgroup_id) group: vec3<u32>) {
  enter(group.z);
  // A replica that keeps its list (one system is only dispatched here when
  // its flag is set).
  if (REPLICAS > 1u && atomicLoad(&aux[rebuild_word()]) == 0u) { return; }
  let overflow = atomicLoad(&work[counter_idx(1u)]) != 0u;
  atomicStore(&work[counter_idx(1u)], 0u);
  if (overflow) {
    if (atomicLoad(&aux[status_word()]) == 0u) { atomicStore(&aux[status_word()], 3u); }
    return;
  }
  atomicStore(&aux[rebuild_word()], 0u);
  atomicAdd(&aux[rebuild_word() + 1u], 1u);
}

// ---------------------------------------------------------------------------
// Pair forces. A 128-lane workgroup owns one block: each 32-lane quarter
// holds the block atoms in registers and walks every fourth tile, reading the
// tile atoms as workgroup broadcasts. Each pair is computed from both sides,
// so the block writes its own pair gradients without atomics; the quarters
// combine in a fixed order. Energies and virials are halved accordingly.

var<workgroup> tile_pos: array<vec4<f32>, 128>;
var<workgroup> tile_par: array<vec4<f32>, 128>;
var<workgroup> tile_c4: array<vec2<f32>, 128>;
var<workgroup> tile_range: vec2<u32>;
var<workgroup> pair_red: array<vec4<f32>, 128>;
var<workgroup> pair_red2: array<vec4<f32>, 128>;

@compute @workgroup_size(128)
fn nb_tiles(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  // `tc.grid.z` workgroups may share a block's tiles (tile t goes to
  // workgroup t mod the count): the first stores the block atoms' gradients
  // in `pair_grad`, the others for their lanes in `part_grad`.
  let splits = max(tc.grid.z, 1u);
  let index = wide_index(group);
  let block = index / splits;
  let split = index - block * splits;
  if (block >= n_blocks()) { return; }
  if (lid == 0u) {
    tile_range = vec2<u32>(work_ro[work_at(tc.work2.y + 2u * block)], work_ro[work_at(tc.work2.y + 2u * block + 1u)]);
  }
  let range = workgroupUniformLoad(&tile_range);
  let quarter = lid >> 5u;
  let lane = lid & 31u;
  let base = 32u * quarter;
  let center = blocks[blocks_at(2u * block)].xyz;
  let per_pair = blocks[blocks_at(2u * block)].w != 0.0;
  let atom = work_ro[work_at(tc.work.x + 32u * block + lane)];
  let valid = atom != U32MAX;
  var pi = vec3<f32>(0.0);
  var ai = vec4<f32>(0.0);
  var c4i = vec2<f32>(0.0);
  if (valid) {
    pi = center + min_image(position(atom) - center);
    ai = atoms[atom];
    if (HAS_C4) {
      c4i = atoms[tc.ewald_terms.w + atom].xy;
    }
  }
  let cutoff2 = tc.box_.w * tc.box_.w;
  let krf2 = 2.0 * tc.rf.x;
  let qi = COULOMB * ai.z;
  let ew_scale = tc.ewald.x;
  let ef0 = tc.ewald_force[0];
  let ef1 = tc.ewald_force[1];
  let ef2 = tc.ewald_force[2];
  let ef3 = tc.ewald_force[3];
  var gradient = vec3<f32>(0.0);
  var e_lj = 0.0;
  var e_rf = 0.0;
  var virial = 0.0;
  var pair_virial = 0.0;
  var evaluated = 0.0;
  let stride = 4u * splits;
  var rounds = 0u;
  if (range.y > split) { rounds = (range.y - split + stride - 1u) / stride; }
  for (var round = 0u; round < rounds; round++) {
    let t = split + splits * (4u * round + quarter);
    var mask = 0u;
    var jp = vec4<f32>(0.0);
    var jq = vec4<f32>(0.0);
    var jc4 = vec2<f32>(0.0);
    if (t < range.y) {
      let tile = range.x + t;
      let partner = work_ro[tile_atom_idx(tile, lane)];
      mask = work_ro[tile_mask_idx(tile, lane)];
      if (partner != U32MAX) {
        jq = atoms[partner];
        jp = vec4<f32>(center + min_image(position(partner) - center), jq.z);
        if (HAS_C4) { jc4 = atoms[tc.ewald_terms.w + partner].xy; }
      }
    }
    tile_pos[lid] = jp;
    tile_par[lid] = jq;
    if (HAS_C4) { tile_c4[lid] = jc4; }
    workgroupBarrier();
    if (mask != 0u) {
      for (var k = 0u; k < 32u; k++) {
        let pj = tile_pos[base + k];
        var d = pi - pj.xyz;
        if (per_pair) { d = min_image(d); }
        let r2 = max(dot(d, d), 1e-12);
        if (((mask >> k) & 1u) != 0u && r2 < cutoff2) {
          let qj = tile_par[base + k];
          var el_pair = 0.0;
          var flj_pair = 0.0;
          var skip_ab = false;
          var c4_lam = 1.0;
          var c4_sc = false;
          if (ALCHEMICAL) {
            let ra = bitcast<u32>(ai.w) >> 30u;
            let rb = bitcast<u32>(qj.w) >> 30u;
            if ((ra == 1u && rb == 2u) || (ra == 2u && rb == 1u)) {
              skip_ab = true;
            } else if ((ra == 1u && rb == 0u) || (ra == 0u && rb == 1u)) {
              let sc = pair_softcore_lj(r2, ai.x + qj.x, ai.y * qj.y, tc.box_.x, tc.box_.z);
              el_pair = sc.x;
              flj_pair = sc.y;
              c4_lam = tc.box_.x;
              c4_sc = true;
            } else if ((ra == 2u && rb == 0u) || (ra == 0u && rb == 2u)) {
              let sc = pair_softcore_lj(r2, ai.x + qj.x, ai.y * qj.y, tc.box_.y, tc.box_.z);
              el_pair = sc.x;
              flj_pair = sc.y;
              c4_lam = tc.box_.y;
              c4_sc = true;
            } else {
              let inv_r2 = 1.0 / r2;
              let sigma = ai.x + qj.x;
              let eps = ai.y * qj.y;
              let s2 = sigma * sigma * inv_r2;
              let s6 = s2 * s2 * s2;
              el_pair = eps * (s6 * s6 - 2.0 * s6);
              flj_pair = 12.0 * eps * (s6 - s6 * s6) * inv_r2;
            }
          }
          if (!skip_ab) {
            let inv_r = inverseSqrt(r2);
            let inv_r2 = inv_r * inv_r;
            if (!ALCHEMICAL) {
              let sigma = ai.x + qj.x;
              let eps = ai.y * qj.y;
              let s2 = sigma * sigma * inv_r2;
              let s6 = s2 * s2 * s2;
              el_pair = eps * (s6 * s6 - 2.0 * s6);
              flj_pair = 12.0 * eps * (s6 - s6 * s6) * inv_r2;
            }
            if (HAS_C4) {
              let c4j = tile_c4[base + k];
              let c4_ij = c4i.x * c4j.y + c4j.x * c4i.y;
              if (c4_ij > 0.0) {
                let c4v = pair_c4(r2, cutoff2, ai.x + qj.x, c4_ij, c4_lam, tc.box_.z, c4_sc);
                el_pair += c4v.x;
                flj_pair += c4v.y;
              }
            }
            let qq = qi * pj.w;
            var coulomb = krf2;
            let u = min(r2 * ew_scale - 1.0, 1.0);
            if (PME) { coulomb = estrin16(ef0, ef1, ef2, ef3, u); }
            let fmag = flj_pair + qq * (coulomb - inv_r * inv_r2);
            gradient += fmag * d;
            if (COMPUTE_ENERGY) {
              e_lj += el_pair;
              if (PME) {
                e_rf += qq * (inv_r - estrin16(tc.ewald_energy[0], tc.ewald_energy[1],
                                               tc.ewald_energy[2], tc.ewald_energy[3], u));
              } else {
                e_rf += qq * (inv_r + tc.rf.x * r2 - tc.rf.y);
              }
              let w = -fmag * r2;
              virial += w;
              if ((bitcast<u32>(ai.w) & 0x3fffffffu) != (bitcast<u32>(qj.w) & 0x3fffffffu)) {
                pair_virial += w;
              }
              evaluated += 1.0;
            }
          }
        }
      }
    }
    workgroupBarrier();
  }
  // One whole-element store per lane (see `rank_idx` on component stores).
  var reduced = vec4<f32>(gradient, 0.0);
  if (COMPUTE_ENERGY) { reduced.w = evaluated; }
  pair_red[lid] = reduced;
  pair_red2[lid] = vec4<f32>(e_lj, e_rf, virial, pair_virial);
  workgroupBarrier();
  if (quarter == 0u) {
    let total = ((pair_red[lane] + pair_red[lane + 32u]) + pair_red[lane + 64u]) + pair_red[lane + 96u];
    if (valid) {
      if (!all(abs(total.xyz) < vec3<f32>(1e18))) { atomicStore(&aux[status_word()], STATUS_NONFINITE); }
      if (split == 0u) {
        pair_grad[grad_at(atom)] = vec4<f32>(total.xyz, 0.0);
      } else {
        part_grad[part_at(32u * (splits * block + split) + lane)] = vec4<f32>(total.xyz, 0.0);
      }
    }
    if (COMPUTE_ENERGY) {
      pair_red[lane] = vec4<f32>(0.0, 0.0, 0.0, total.w);
      pair_red2[lane] = ((pair_red2[lane] + pair_red2[lane + 32u]) + pair_red2[lane + 64u]) + pair_red2[lane + 96u];
    }
  }
  if (COMPUTE_ENERGY) {
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
      if (lid < stride) {
        pair_red[lid] += pair_red[lid + stride];
        pair_red2[lid] += pair_red2[lid + stride];
      }
      workgroupBarrier();
    }
    if (lid == 0u) {
      // Every pair was evaluated from both sides.
      acc_add(energy_word(0u), 0.5 * pair_red2[0].x);
      acc_add(energy_word(1u), 0.5 * pair_red2[0].y);
      acc_add(energy_word(2u), pair_red[0].w);
      acc_add(energy_word(3u), 0.5 * pair_red2[0].z);
      acc_add(energy_word(4u), 0.5 * pair_red2[0].w);
    }
  }
}

// ---------------------------------------------------------------------------
// Bonded terms and 1-4 exceptions, one invocation per term. Bonds and angles
// fully determined by rigid constraints are ordered last so dynamics can skip
// them (their energy and constrained force components are identically zero).

fn angle_gradient(a: vec3<f32>, c: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> {
  let u = a - c;
  let v = b - c;
  let ru = max(length(u), 1e-8);
  let rv = max(length(v), 1e-8);
  let cos_t = clamp(dot(u, v) / (ru * rv), -1.0, 1.0);
  let sin_t = max(length(cross(u, v)) / (ru * rv), 1e-8);
  let f = -1.0 / sin_t;
  let gu = f * (v / (ru * rv) - cos_t * u / (ru * ru));
  let gv = f * (u / (ru * rv) - cos_t * v / (rv * rv));
  return mat3x3<f32>(gu, -gu - gv, gv);
}

var<workgroup> bonded_red: array<vec4<f32>, 64>;
var<workgroup> bonded_red2: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn bonded_terms(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let index = wide_index(group) * 64u + lid;
  let exceptions = tc.terms.x;
  let bonds = select(tc.dyn_terms.x, tc.terms.y, INCLUDE_CONSTRAINED);
  let angles = select(tc.dyn_terms.y, tc.terms.z, INCLUDE_CONSTRAINED);
  let torsions = tc.terms.w;
  var corrections = 0u;
  if (PME) { corrections = select(tc.ewald_terms.y, tc.ewald_terms.x, INCLUDE_CONSTRAINED); }
  var energy = vec4<f32>(0.0);  // bonds, angles, proper, improper
  var energy2 = vec4<f32>(0.0); // LJ, electrostatics, evaluated, virial
  if (index < exceptions) {
    let e0 = atoms[tc.offsets.w + 2u * index];
    let e1 = atoms[tc.offsets.w + 2u * index + 1u];
    let a = bitcast<u32>(e0.x);
    let b = bitcast<u32>(e0.y);
    let d = min_image(position(a) - position(b));
    let r2 = max(dot(d, d), 1e-12);
    if (r2 <= tc.box_.w * tc.box_.w) {
      let inv_r2 = 1.0 / r2;
      let inv_r = inverseSqrt(r2);
      var el_pair = 0.0;
      var flj_pair = 0.0;
      var skip_ab = false;
      if (ALCHEMICAL) {
        let ra = u32(e1.y);
        let rb = u32(e1.z);
        if ((ra == 1u && rb == 2u) || (ra == 2u && rb == 1u)) {
          skip_ab = true;
        } else if ((ra == 1u && rb == 0u) || (ra == 0u && rb == 1u)) {
          let sc = pair_softcore_lj(r2, e1.x, e0.w, tc.box_.x, tc.box_.z);
          el_pair = sc.x;
          flj_pair = sc.y;
        } else if ((ra == 2u && rb == 0u) || (ra == 0u && rb == 2u)) {
          let sc = pair_softcore_lj(r2, e1.x, e0.w, tc.box_.y, tc.box_.z);
          el_pair = sc.x;
          flj_pair = sc.y;
        } else {
          let s2 = e1.x * e1.x * inv_r2;
          let s6 = s2 * s2 * s2;
          el_pair = e0.w * (s6 * s6 - 2.0 * s6);
          flj_pair = 12.0 * e0.w * (s6 - s6 * s6) * inv_r2;
        }
      } else {
        let s2 = e1.x * e1.x * inv_r2;
        let s6 = s2 * s2 * s2;
        el_pair = e0.w * (s6 * s6 - 2.0 * s6);
        flj_pair = 12.0 * e0.w * (s6 - s6 * s6) * inv_r2;
      }
      if (!skip_ab) {
        let fmag = flj_pair - e0.z * inv_r * inv_r2;
        add_gradient(a, fmag * d);
        add_gradient(b, -fmag * d);
        energy2 = vec4<f32>(el_pair, e0.z * inv_r, 2.0, -fmag * r2);
      }
    }
  } else if (index < exceptions + bonds) {
    let t = terms[tc.offsets.x + index - exceptions];
    let a = u32(t.x);
    let b = u32(t.y);
    let d = bcoords[bc_at(a)].xyz - bcoords[bc_at(b)].xyz;
    let r = max(length(d), 1e-8);
    let f = 2.0 * t.z * (r - t.w) / r;
    add_gradient(a, f * d);
    add_gradient(b, -f * d);
    energy.x = t.z * (r - t.w) * (r - t.w);
    energy2.w = -f * dot(d, d);
  } else if (index < exceptions + bonds + angles) {
    let k = index - exceptions - bonds;
    let head = terms[tc.offsets.y + 2u * k];
    let theta0 = terms[tc.offsets.y + 2u * k + 1u].x;
    let a = u32(head.x);
    let c = u32(head.y);
    let b = u32(head.z);
    let pa = bcoords[bc_at(a)].xyz;
    let pc = bcoords[bc_at(c)].xyz;
    let pb = bcoords[bc_at(b)].xyz;
    let u = pa - pc;
    let v = pb - pc;
    let theta = atan2(length(cross(u, v)), dot(u, v));
    let delta = theta - theta0;
    let f = 2.0 * head.w * delta;
    let g = angle_gradient(pa, pc, pb);
    add_gradient(a, f * g[0]);
    add_gradient(c, f * g[1]);
    add_gradient(b, f * g[2]);
    energy.y = head.w * delta * delta;
  } else if (index < exceptions + bonds + angles + torsions) {
    let k = index - exceptions - bonds - angles;
    let ids = terms[tc.offsets.z + 2u * k];
    let p = terms[tc.offsets.z + 2u * k + 1u];
    let a0 = u32(ids.x);
    let a1 = u32(ids.y);
    let a2 = u32(ids.z);
    let a3 = u32(ids.w);
    let p0 = bcoords[bc_at(a0)].xyz;
    let p1 = bcoords[bc_at(a1)].xyz;
    let p2 = bcoords[bc_at(a2)].xyz;
    let p3 = bcoords[bc_at(a3)].xyz;
    let b0 = p1 - p0;
    let b1 = p2 - p1;
    let b2 = p3 - p2;
    let n1 = cross(b0, b1);
    let n2 = cross(b1, b2);
    let norm_b1 = max(length(b1), 1e-12);
    let phi = atan2(dot(cross(n1, n2), b1 / norm_b1), dot(n1, n2));
    let arg = p.y * phi - p.z;
    let de = -p.y * p.x * sin(arg);
    let n1_2 = max(dot(n1, n1), 1e-16);
    let n2_2 = max(dot(n2, n2), 1e-16);
    let force0 = de * norm_b1 / n1_2 * n1;
    let force3 = -de * norm_b1 / n2_2 * n2;
    let b1_2 = max(dot(b1, b1), 1e-16);
    let s = (-dot(b0, b1) / b1_2) * force0 - (-dot(b2, b1) / b1_2) * force3;
    add_gradient(a0, -force0);
    add_gradient(a1, force0 - s);
    add_gradient(a2, force3 + s);
    add_gradient(a3, -force3);
    let e = p.x * (1.0 + cos(arg));
    if (p.w != 0.0) { energy.w = e; } else { energy.z = e; }
  } else if (index < exceptions + bonds + angles + torsions + corrections) {
    // Ewald correction of an excluded pair: -qq erf(alpha r)/r. Both atoms
    // are in one molecule, so the molecule frame gives their separation.
    let t = terms[tc.ewald_terms.z + index - exceptions - bonds - angles - torsions];
    let a = u32(t.x);
    let b = u32(t.y);
    var d = bcoords[bc_at(a)].xyz - bcoords[bc_at(b)].xyz;
    if (ALCHEMICAL && bitcast<u32>(bcoords[bc_at(a)].w) != bitcast<u32>(bcoords[bc_at(b)].w)) {
      d = min_image(position(a) - position(b));
    }
    let r2 = dot(d, d);
    if (ALCHEMICAL && r2 > tc.box_.w * tc.box_.w) {
      let r = max(sqrt(r2), 1e-6);
      let inv_r = 1.0 / r;
      let alpha = tc.ewald.y;
      let ar = alpha * r;
      let erf_ar = 1.0 - erfc_as(ar);
      // E = -qq erf(alpha r)/r; dE/dr / r = qq * (erf(ar)/r^3 - (2 alpha / sqrt(pi)) exp(-ar^2) / r^2)
      let g = t.z * (erf_ar * inv_r * inv_r * inv_r - 1.128379167 * alpha * exp(-ar * ar) * inv_r * inv_r);
      add_gradient(a, g * d);
      add_gradient(b, -g * d);
      energy2 = vec4<f32>(0.0, -t.z * erf_ar * inv_r, 0.0, -g * r2);
    } else {
      let u = min(r2 * tc.ewald.x - 1.0, 1.0);
      let g = t.z * estrin16(tc.ewald_force[0], tc.ewald_force[1], tc.ewald_force[2], tc.ewald_force[3], u);
      add_gradient(a, g * d);
      add_gradient(b, -g * d);
      energy2 = vec4<f32>(0.0, -t.z * estrin16(tc.ewald_energy[0], tc.ewald_energy[1],
                                                tc.ewald_energy[2], tc.ewald_energy[3], u), 0.0, -g * r2);
    }
  }
  if (COMPUTE_ENERGY) {
    bonded_red[lid] = energy;
    bonded_red2[lid] = energy2;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (lid < stride) {
        bonded_red[lid] += bonded_red[lid + stride];
        bonded_red2[lid] += bonded_red2[lid + stride];
      }
      workgroupBarrier();
    }
    if (lid == 0u) {
      acc_add(energy_word(5u), bonded_red[0].x);
      acc_add(energy_word(6u), bonded_red[0].y);
      acc_add(energy_word(7u), bonded_red[0].z);
      acc_add(energy_word(8u), bonded_red[0].w);
      acc_add(energy_word(0u), bonded_red2[0].x);
      acc_add(energy_word(1u), bonded_red2[0].y);
      acc_add(energy_word(2u), bonded_red2[0].z);
      acc_add(energy_word(3u), bonded_red2[0].w);
    }
  }
}

// ---------------------------------------------------------------------------
// Convert accumulated fixed-point gradients to the float layout consumed by
// the integrator and observers, and clear the accumulators for the next
// evaluation. Energy totals are published by invocation 0.

@compute @workgroup_size(128)
fn finalize_forces(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  let n = n_atoms();
  if (i >= n) { return; }
  var g = pair_grad[grad_at(i)].xyz
    + vec3<f32>(acc_read(6u * i), acc_read(6u * i + 2u), acc_read(6u * i + 4u));
  // The block-atom parts of the other workgroups of the atom's block, in
  // workgroup order.
  let splits = max(tc.grid.z, 1u);
  if (splits > 1u) {
    let rank = rank_of(i);
    for (var w = 1u; w < splits; w++) {
      g += part_grad[part_at(32u * (splits * (rank / 32u) + w) + rank % 32u)].xyz;
    }
  }
  acc_clear(6u * i);
  acc_clear(6u * i + 2u);
  acc_clear(6u * i + 4u);
  var w = 0.0;
  if (i == 0u) {
    var e: array<f32, 9>;
    for (var slot = 0u; slot < 9u; slot++) {
      e[slot] = acc_read(energy_word(slot));
      acc_clear(energy_word(slot));
    }
    let overflow = atomicLoad(&aux[status_word()]) != 0u;
    out[out_at(4u * n)] = vec4<f32>(e[0], e[1], e[2], select(0.0, 1.0, overflow));
    out[out_at(4u * n + 1u)] = vec4<f32>(e[4], 0.0, 0.0, 0.0);
    out[out_at(3u * n)] = vec4<f32>(e[5], e[6], e[7], e[8]);
    w = e[3];
  }
  out[out_at(n + i)] = vec4<f32>(g, w);
}
