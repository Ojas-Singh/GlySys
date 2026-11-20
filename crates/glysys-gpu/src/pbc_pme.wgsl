//! Reciprocal-space smooth particle-mesh Ewald (Essmann et al., J. Chem.
//! Phys. 103, 8577 (1995)) for the periodic explicit-solvent engine: the same
//! sum as `glysys_energy::pme::PmeEngine`, in f32 on the device.
//!
//! One evaluation is seven dispatches:
//!
//!   spread          charges onto the mesh with cardinal B-splines of order 4
//!   fft_x_forward   real-to-complex along x, two mesh lines per transform
//!   fft_y           forward along y
//!   fft_z           forward along z, influence function, inverse along z
//!   fft_y           inverse along y
//!   fft_x_inverse   complex-to-real along x, two mesh lines per transform
//!   gather          gradient of every atom from the mesh potential
//!
//! Charges are spread with `atomicAdd` on a mesh of 32-bit two's-complement
//! fixed point (scale 2^26). Integer addition is associative, so the mesh, and
//! with it every later number, does not depend on how the device schedules
//! the atoms. The first transform clears each word as it reads it, which
//! leaves the mesh zero for the next evaluation without a clear dispatch.
//!
//! The mesh is real, so only the half spectrum kx <= Kx/2 is kept, and the x
//! transforms carry two real mesh rows (a row is the x line at one y and z;
//! rows 2j and 2j + 1 in the order y Kz + z) as the real and imaginary part
//! of one complex line; with an odd number of rows the last one is paired
//! with zeros. A workgroup owns a few neighbouring lines: it copies them to
//! workgroup memory, runs the Stockham autosort stages there and writes them
//! back, so no two workgroups touch the same element and the transforms run
//! in place. A mesh axis may have any length from 8 to 256 points whose prime
//! factors are 2, 3, 5 and 7 (the sizes GROMACS and OpenMM choose from); the
//! stages are radix 4, 2, 3, 5 and 7, and each axis has its own twiddle table.
//!
//! What a transform costs is mostly how its loads and stores of the meshes
//! are laid out, not its arithmetic (measured on an NVIDIA GB10): the lanes
//! of a workgroup execute one load together, and it is served fastest when
//! their addresses are neighbours. Hence the layouts (x contiguous in the
//! real meshes, z in the half spectrum) and, in every copy loop below, lanes
//! that walk along the contiguous index.
//!
//! Everything that depends on the box is computed from the three box lengths
//! in the uniform at every dispatch, so a barostat kernel can rewrite them on
//! the device. The tables are constant for a mesh size.
//!
//! Only core WGSL is used. Every store writes a whole element (see
//! `rank_idx` in `pbc_tiles.wgsl`), and each entry point binds at most four
//! storage buffers.

struct PmeConfig {
  grid: vec4<u32>, // Kx, Ky, Kz, atoms
  box_: vec4<f32>, // unused (boxes below), unused, unused, Ewald alpha in 1/A
  rows: vec4<u32>, // mesh rows Ky Kz, complex x lines (rows + 1) / 2; spare
  // Lx, Ly, Lz in A of every replica of a batch (from byte offset 48).
  boxes: array<vec4<f32>, MAX_REPLICAS>,
}

@group(0) @binding(0) var<uniform> pc: PmeConfig;
// sys[2i] = (charge, sigma, epsilon, mass); sys[2i+1] = position minus half
// the box, not wrapped.
@group(0) @binding(1) var<storage, read> sys: array<vec4<f32>>;
// Charge mesh, index (y * Kz + z) * Kx + x, fixed point with scale 2^26.
@group(0) @binding(2) var<storage, read_write> charge_mesh: array<atomic<u32>>;
// The same buffer without atomics, for the transform that reads and clears
// words that it alone owns.
@group(0) @binding(3) var<storage, read_write> charge_words: array<u32>;
// Half spectrum, index (kx * Ky + y) * Kz + z with kx <= Kx/2. The y and z
// indices are positions or frequencies depending on the stage.
@group(0) @binding(4) var<storage, read_write> spectrum: array<vec2<f32>>;
// Mesh potential in kcal/mol/e, indexed like the charge mesh.
@group(0) @binding(5) var<storage, read_write> potential: array<f32>;
// exp(-2 pi i j / K) for j < K of the x axis, then of y, then of z.
@group(0) @binding(6) var<storage, read> twiddle: array<vec2<f32>>;
// 1/|b(m)|^2 of the order-4 spline for x, then y, then z.
@group(0) @binding(7) var<storage, read> moduli: array<f32>;
// Pair gradient per atom; the reciprocal gradient is added to it.
@group(0) @binding(8) var<storage, read_write> pair_grad: array<vec4<f32>>;
// Fixed-point accumulators of `pbc_tiles.wgsl` (energy variant only).
@group(0) @binding(9) var<storage, read_write> acc: array<atomic<u32>>;

override COMPUTE_ENERGY: bool = false;
override INVERSE: bool = false;

// Batched replicas (docs/batched-replicas.md): the replica of a workgroup is
// its z index, and each per-replica buffer holds the replicas one after
// another at these strides (elements). One system: REPLICAS = 1 and the
// replica is the constant 0.
override REPLICAS: u32 = 1u;
override SYS_STRIDE: u32 = 0u;
override MESH_STRIDE: u32 = 0u;
override SPECTRUM_STRIDE: u32 = 0u;
override GRAD_STRIDE: u32 = 0u;
override ACC_STRIDE: u32 = 0u;
const MAX_REPLICAS: u32 = 256u;

var<private> replica: u32;
fn enter(z: u32) { replica = select(0u, z, REPLICAS > 1u); }
fn sys_at(k: u32) -> u32 { return replica * SYS_STRIDE + k; }
fn mesh_at(k: u32) -> u32 { return replica * MESH_STRIDE + k; }
fn spectrum_at(k: u32) -> u32 { return replica * SPECTRUM_STRIDE + k; }
fn grad_at(k: u32) -> u32 { return replica * GRAD_STRIDE + k; }
fn acc_at(k: u32) -> u32 { return replica * ACC_STRIDE + k; }
fn box_lengths() -> vec3<f32> { return pc.boxes[replica].xyz; }

const COULOMB: f32 = 332.063713299;
const PI: f32 = 3.14159265358979;
const WIDE: u32 = 32768u;
const MESH_SCALE: f32 = 67108864.0;           // 2^26
const MESH_UNIT: f32 = 1.4901161193847656e-8; // 2^-26
// Elements of one of the two buffers of `line`: the mesh lines a workgroup
// holds have at most this many points together. At least the longest line.
const LINE: u32 = 256u;

fn n_atoms() -> u32 { return pc.grid.w; }
fn wide_index(group: vec3<u32>) -> u32 { return group.x + group.y * WIDE; }

// ---------------------------------------------------------------------------
// 64-bit fixed point in two u32 words, exactly as in `pbc_tiles.wgsl`:
// value = (hi:lo) * 2^-32, truncated toward zero.

fn fixed_from_f32(v: f32) -> vec2<u32> {
  let a = min(abs(v), 2147483520.0);
  let whole = floor(a);
  let lo = u32((a - whole) * 4294967296.0);
  let hi = u32(whole);
  if (v >= 0.0) { return vec2<u32>(lo, hi); }
  return vec2<u32>(~lo + 1u, ~hi + select(0u, 1u, lo == 0u));
}

fn acc_add(word: u32, v: f32) {
  if (v == 0.0) { return; }
  let x = fixed_from_f32(v);
  let old = atomicAdd(&acc[acc_at(word)], x.x);
  let carry = select(0u, 1u, old + x.x < old);
  let hi = x.y + carry;
  if (hi != 0u) { atomicAdd(&acc[acc_at(word) + 1u], hi); }
}

// Energy slots of the tile engine: 1 electrostatics, 3 virial.
fn energy_word(slot: u32) -> u32 { return 6u * n_atoms() + 2u * slot; }

// ---------------------------------------------------------------------------
// Cardinal B-splines of order 4. For each axis a vector holds the weights of
// the mesh points `cell`, `cell + 1`, ... and a second one their derivatives
// with respect to the scaled coordinate. The recursion is the one of the CPU
// engine. Vectors, not arrays: a device compiler may keep an array that is
// indexed in a loop in memory, where reading it costs as much as reading the
// mesh.

struct Spline {
  cell: vec3<u32>,
  tx: vec4<f32>,
  ty: vec4<f32>,
  tz: vec4<f32>,
  dx: vec4<f32>,
  dy: vec4<f32>,
  dz: vec4<f32>,
}

fn spline(p: vec3<f32>) -> Spline {
  let points = vec3<f32>(pc.grid.xyz);
  // `p` is the position minus half the box; the mesh is laid from the
  // origin of the unshifted frame, as on the CPU and in GROMACS. (Half a box
  // is a whole number of mesh cells only on an even mesh, and the spline's
  // interpolation error depends on where the atoms sit between mesh points.)
  let scaled = p / box_lengths() + vec3<f32>(0.5);
  var u = (scaled - floor(scaled)) * points;
  // A fraction that rounds to one is mesh point zero.
  u = select(vec3<f32>(0.0), u, u < points);
  let cell = floor(u);
  let w = u - cell;
  // Order 3, whose differences are the derivative of order 4.
  let a0 = 0.5 * (1.0 - w) * (1.0 - w);
  let a1 = 0.5 * ((w + 1.0) * (1.0 - w) + (2.0 - w) * w);
  let a2 = 0.5 * w * w;
  let third = 1.0 / 3.0;
  let t0 = third * (1.0 - w) * a0;
  let t1 = third * ((w + 2.0) * a0 + (2.0 - w) * a1);
  let t2 = third * ((w + 1.0) * a1 + (3.0 - w) * a2);
  let t3 = third * w * a2;
  let d1 = a0 - a1;
  let d2 = a1 - a2;
  return Spline(
    min(vec3<u32>(cell), pc.grid.xyz - vec3<u32>(1u)),
    vec4<f32>(t0.x, t1.x, t2.x, t3.x),
    vec4<f32>(t0.y, t1.y, t2.y, t3.y),
    vec4<f32>(t0.z, t1.z, t2.z, t3.z),
    vec4<f32>(-a0.x, d1.x, d2.x, a2.x),
    vec4<f32>(-a0.y, d1.y, d2.y, a2.y),
    vec4<f32>(-a0.z, d1.z, d2.z, a2.z));
}

fn usable(q: f32, p: vec3<f32>) -> bool {
  return q != 0.0 && all(abs(p) < vec3<f32>(1e20));
}

// Mesh index `cell + j` (cell < K, j < 4 <= K) brought back into the mesh.
fn wrap(v: u32, points: u32) -> u32 { return select(v, v - points, v >= points); }

// Spread and gather give an atom four lanes, one per mesh point along x. A
// lane then has 16 mesh words to touch instead of 64, one after the other,
// and the four lanes of an atom touch four neighbouring words together.

@compute @workgroup_size(64)
fn spread(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let i = wide_index(group) * 16u + (lid >> 2u);
  if (i >= n_atoms()) { return; }
  let q = sys[sys_at(2u * i)].x;
  let p = sys[sys_at(2u * i + 1u)].xyz;
  if (!usable(q, p)) { return; }
  let s = spline(p);
  let grid = pc.grid.xyz;
  let jx = lid & 3u;
  let x = wrap(s.cell.x + jx, grid.x);
  let wx = q * MESH_SCALE * s.tx[jx];
  for (var jy = 0u; jy < 4u; jy++) {
    let y = wrap(s.cell.y + jy, grid.y);
    let wxy = wx * s.ty[jy];
    for (var jz = 0u; jz < 4u; jz++) {
      let z = wrap(s.cell.z + jz, grid.z);
      let value = i32(round(wxy * s.tz[jz]));
      atomicAdd(&charge_mesh[mesh_at((y * grid.z + z) * grid.x + x)], bitcast<u32>(value));
    }
  }
}

// ---------------------------------------------------------------------------
// One-dimensional transforms in workgroup memory. `line` is two buffers of
// LINE elements; a stage reads one and writes the other. A workgroup holds
// as many mesh lines as fit, LINE / K of them side by side (line l at
// elements l K ... l K + K - 1).
//
// The transform is the decimation-in-frequency Stockham autosort one. At a
// stage with stride s (the product of the radices of the earlier stages, 1
// at the first) a line is s interleaved sequences of length n = N / s, and a
// radix-r stage turns each into r sequences of length m = n / r: with
// w = exp(-+2 pi i / n),
//
//   y[q + s (r p + c)] = w^(c p) sum_k x[q + s (p + k m)] exp(-+2 pi i c k / r)
//
// for q < s, p < m and c, k < r. The r inputs of such a butterfly are the
// elements h, h + N/r, ... of the line (h = q + s p), and its r outputs are
// elements no other butterfly writes; w^(c p) is entry c p s < N of the
// axis' twiddle table. Lane `lid` computes the butterflies lid, lid + 64, ...
// whole, so a stage has no ordering among the lanes and the barrier after it
// is the only synchronisation. Every factor 4 of N gets a radix-4 stage, a
// remaining 2 a radix-2 one, then come the odd factors.

var<workgroup> line: array<vec2<f32>, 2u * LINE>;
// The twiddles of the workgroup's transform, exp(-2 pi i j / N) for j < N,
// next to the line they multiply rather than in the storage table.
var<workgroup> turns: array<vec2<f32>, LINE>;

// Copy the twiddles of an axis (`offset` in the table, `points` long). Every
// lane calls it before the barrier that follows the copy of the lines.
fn load_turns(lid: u32, offset: u32, points: u32) {
  for (var j = lid; j < points; j += 64u) { turns[j] = twiddle[offset + j]; }
}

// Lines of `points` elements held by one workgroup, of `available` in the
// direction the workgroups are counted along.
fn lines_per_group(points: u32, available: u32) -> u32 {
  return min(LINE / points, available);
}

// `d` times the twiddle `w`, or times its conjugate for the inverse
// (`direction` -1).
fn rotate(d: vec2<f32>, w: vec2<f32>, direction: f32) -> vec2<f32> {
  return vec2<f32>(d.x * w.x - direction * d.y * w.y, direction * d.x * w.y + d.y * w.x);
}

// -+i times `d`: the factor exp(-+i pi / 2) of the forward (inverse) transform.
fn minus_i(d: vec2<f32>, direction: f32) -> vec2<f32> {
  return direction * vec2<f32>(d.y, -d.x);
}

// Where butterfly `b` of a radix-`r` stage with stride `s` reads (its first
// input; the others follow every N/r elements), where it writes (its first
// output; the others follow every s elements), and its twiddle step p s.
fn butterfly(b: u32, points: u32, r: u32, s: u32, src: u32, dst: u32) -> vec3<u32> {
  let per_line = points / r;
  let l = b / per_line;
  let h = b - l * per_line;
  let q = h % s;
  let turn = h - q;
  let first = l * points;
  return vec3<u32>(src + first + h, dst + first + r * turn + q, turn);
}

fn stage2(lid: u32, points: u32, count: u32, s: u32, src: u32, dst: u32, direction: f32) {
  let span = points / 2u;
  for (var b = lid; b < count / 2u; b += 64u) {
    let f = butterfly(b, points, 2u, s, src, dst);
    let x0 = line[f.x];
    let x1 = line[f.x + span];
    line[f.y] = x0 + x1;
    line[f.y + s] = rotate(x0 - x1, turns[f.z], direction);
  }
}

fn stage3(lid: u32, points: u32, count: u32, s: u32, src: u32, dst: u32, direction: f32) {
  let span = points / 3u;
  for (var b = lid; b < count / 3u; b += 64u) {
    let f = butterfly(b, points, 3u, s, src, dst);
    let x0 = line[f.x];
    let x1 = line[f.x + span];
    let x2 = line[f.x + 2u * span];
    let t1 = x1 + x2;
    let t2 = x0 - 0.5 * t1;
    let t3 = 0.8660254037844387 * minus_i(x1 - x2, direction);
    line[f.y] = x0 + t1;
    line[f.y + s] = rotate(t2 + t3, turns[f.z], direction);
    line[f.y + 2u * s] = rotate(t2 - t3, turns[2u * f.z], direction);
  }
}

fn stage4(lid: u32, points: u32, count: u32, s: u32, src: u32, dst: u32, direction: f32) {
  let span = points / 4u;
  for (var b = lid; b < count / 4u; b += 64u) {
    let f = butterfly(b, points, 4u, s, src, dst);
    let x0 = line[f.x];
    let x1 = line[f.x + span];
    let x2 = line[f.x + 2u * span];
    let x3 = line[f.x + 3u * span];
    let s02 = x0 + x2;
    let d02 = x0 - x2;
    let s13 = x1 + x3;
    let j13 = minus_i(x1 - x3, direction);
    line[f.y] = s02 + s13;
    line[f.y + s] = rotate(d02 + j13, turns[f.z], direction);
    line[f.y + 2u * s] = rotate(s02 - s13, turns[2u * f.z], direction);
    line[f.y + 3u * s] = rotate(d02 - j13, turns[3u * f.z], direction);
  }
}

fn stage5(lid: u32, points: u32, count: u32, s: u32, src: u32, dst: u32, direction: f32) {
  let c1 = 0.30901699437494745;
  let c2 = -0.8090169943749473;
  let s1 = 0.9510565162951535;
  let s2 = 0.5877852522924732;
  let span = points / 5u;
  for (var b = lid; b < count / 5u; b += 64u) {
    let f = butterfly(b, points, 5u, s, src, dst);
    let x0 = line[f.x];
    let x1 = line[f.x + span];
    let x2 = line[f.x + 2u * span];
    let x3 = line[f.x + 3u * span];
    let x4 = line[f.x + 4u * span];
    let a1 = x1 + x4;
    let b1 = x1 - x4;
    let a2 = x2 + x3;
    let b2 = x2 - x3;
    let t1 = x0 + c1 * a1 + c2 * a2;
    let t2 = x0 + c2 * a1 + c1 * a2;
    let u1 = minus_i(s1 * b1 + s2 * b2, direction);
    let u2 = minus_i(s2 * b1 - s1 * b2, direction);
    line[f.y] = x0 + a1 + a2;
    line[f.y + s] = rotate(t1 + u1, turns[f.z], direction);
    line[f.y + 2u * s] = rotate(t2 + u2, turns[2u * f.z], direction);
    line[f.y + 3u * s] = rotate(t2 - u2, turns[3u * f.z], direction);
    line[f.y + 4u * s] = rotate(t1 - u1, turns[4u * f.z], direction);
  }
}

fn stage7(lid: u32, points: u32, count: u32, s: u32, src: u32, dst: u32, direction: f32) {
  let c1 = 0.6234898018587336;
  let c2 = -0.22252093395631434;
  let c3 = -0.900968867902419;
  let s1 = 0.7818314824680298;
  let s2 = 0.9749279121818236;
  let s3 = 0.43388373911755823;
  let span = points / 7u;
  for (var b = lid; b < count / 7u; b += 64u) {
    let f = butterfly(b, points, 7u, s, src, dst);
    let x0 = line[f.x];
    let x1 = line[f.x + span];
    let x2 = line[f.x + 2u * span];
    let x3 = line[f.x + 3u * span];
    let x4 = line[f.x + 4u * span];
    let x5 = line[f.x + 5u * span];
    let x6 = line[f.x + 6u * span];
    let a1 = x1 + x6;
    let b1 = x1 - x6;
    let a2 = x2 + x5;
    let b2 = x2 - x5;
    let a3 = x3 + x4;
    let b3 = x3 - x4;
    let t1 = x0 + c1 * a1 + c2 * a2 + c3 * a3;
    let t2 = x0 + c2 * a1 + c3 * a2 + c1 * a3;
    let t3 = x0 + c3 * a1 + c1 * a2 + c2 * a3;
    let u1 = minus_i(s1 * b1 + s2 * b2 + s3 * b3, direction);
    let u2 = minus_i(s2 * b1 - s3 * b2 - s1 * b3, direction);
    let u3 = minus_i(s3 * b1 - s1 * b2 + s2 * b3, direction);
    line[f.y] = x0 + a1 + a2 + a3;
    line[f.y + s] = rotate(t1 + u1, turns[f.z], direction);
    line[f.y + 2u * s] = rotate(t2 + u2, turns[2u * f.z], direction);
    line[f.y + 3u * s] = rotate(t3 + u3, turns[3u * f.z], direction);
    line[f.y + 4u * s] = rotate(t3 - u3, turns[4u * f.z], direction);
    line[f.y + 5u * s] = rotate(t2 - u2, turns[5u * f.z], direction);
    line[f.y + 6u * s] = rotate(t1 - u1, turns[6u * f.z], direction);
  }
}

// The radix of the stage that has `n` points of each sequence left.
fn radix(n: u32) -> u32 {
  if (n % 4u == 0u) { return 4u; }
  if (n % 2u == 0u) { return 2u; }
  if (n % 3u == 0u) { return 3u; }
  if (n % 5u == 0u) { return 5u; }
  return 7u;
}

// The whole transform of `count` elements (whole lines of `points`) on the
// buffer at `start`; returns where the result is. `direction` is 1 for the
// forward transform and -1 for the (unnormalised) inverse. Must be called by
// every lane: the barriers need uniform control flow, which the loop bounds
// (uniform values) keep.
fn fft_stages(lid: u32, points: u32, count: u32, start: u32, direction: f32) -> u32 {
  var src = start;
  var s = 1u;
  loop {
    if (s >= points) { break; }
    let r = radix(points / s);
    let dst = LINE - src;
    switch (r) {
      case 4u: { stage4(lid, points, count, s, src, dst, direction); }
      case 2u: { stage2(lid, points, count, s, src, dst, direction); }
      case 3u: { stage3(lid, points, count, s, src, dst, direction); }
      case 5u: { stage5(lid, points, count, s, src, dst, direction); }
      default: { stage7(lid, points, count, s, src, dst, direction); }
    }
    workgroupBarrier();
    src = dst;
    s *= r;
  }
  return src;
}

// x forward. Rows 2j and 2j + 1 are transformed as one complex line
// c = a + i b; with C its transform, the transforms of the two real rows are
// A[k] = (C[k] + conj(C[-k])) / 2 and B[k] = (C[k] - conj(C[-k])) / 2i. Only
// k <= Kx/2 is stored. The workgroup holds the complex lines of consecutive
// row pairs: a contiguous block of the charge mesh.
@compute @workgroup_size(64)
fn fft_x_forward(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let points = pc.grid.x;
  let rows = pc.rows.x;
  let lines = lines_per_group(points, pc.rows.y);
  let row0 = 2u * lines * wide_index(group);
  if (row0 >= rows) { return; }
  let count = lines * points;
  // One element of each of the two rows per lane and step, lanes along x;
  // a row past the last one (the partner of an odd last row, or a line the
  // workgroup does not need) reads as zero.
  for (var e = lid; e < count; e += 64u) {
    let l = e / points;
    let x = e - l * points;
    let ra = row0 + 2u * l;
    var value = vec2<f32>(0.0);
    if (ra < rows) {
      let at = ra * points + x;
      value.x = MESH_UNIT * f32(bitcast<i32>(charge_words[mesh_at(at)]));
      charge_words[mesh_at(at)] = 0u;
      if (ra + 1u < rows) {
        value.y = MESH_UNIT * f32(bitcast<i32>(charge_words[mesh_at(at + points)]));
        charge_words[mesh_at(at + points)] = 0u;
      }
    }
    line[e] = value;
  }
  load_turns(lid, 0u, points);
  workgroupBarrier();
  let done = fft_stages(lid, points, count, 0u, 1.0);
  // One real row per lane and step: lanes take neighbouring rows, which are
  // neighbours (consecutive z) in the half spectrum.
  let reals = 2u * lines;
  let outputs = (points / 2u + 1u) * reals;
  for (var i = lid; i < outputs; i += 64u) {
    let k = i / reals;
    let zr = i - k * reals;
    let row = row0 + zr;
    if (row >= rows) { continue; }
    let first = done + (zr >> 1u) * points;
    let direct = line[first + k];
    let other = line[first + select(points - k, 0u, k == 0u)];
    let mirror = vec2<f32>(other.x, -other.y);
    let odd = direct - mirror;
    let value = select(direct + mirror, vec2<f32>(odd.y, -odd.x), (zr & 1u) != 0u);
    let y = row / pc.grid.z;
    let z = row - y * pc.grid.z;
    spectrum[spectrum_at((k * pc.grid.y + y) * pc.grid.z + z)] = 0.5 * value;
  }
}

// y, forward or inverse: the workgroup (z group, kx) holds the lines of
// consecutive z, and its lanes take neighbouring z.
@compute @workgroup_size(64)
fn fft_y(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let points = pc.grid.y;
  let stride = pc.grid.z;
  let lines = lines_per_group(points, stride);
  let z0 = lines * group.x;
  let valid = min(lines, stride - z0);
  let count = lines * points;
  let base = group.y * points * stride + z0;
  for (var i = lid; i < count; i += 64u) {
    let y = i / lines;
    let l = i - y * lines;
    var value = vec2<f32>(0.0);
    if (l < valid) { value = spectrum[spectrum_at(base + y * stride + l)]; }
    line[l * points + y] = value;
  }
  load_turns(lid, pc.grid.x, points);
  workgroupBarrier();
  let done = fft_stages(lid, points, count, 0u, select(1.0, -1.0, INVERSE));
  for (var i = lid; i < count; i += 64u) {
    let y = i / lines;
    let l = i - y * lines;
    if (l < valid) { spectrum[spectrum_at(base + y * stride + l)] = line[done + l * points + y]; }
  }
}

// Frequency of mesh index `k`: indices above K/2 are negative.
fn frequency(k: u32, points: u32) -> f32 {
  return select(f32(k), f32(k) - f32(points), 2u * k > points);
}

var<workgroup> sums: array<vec2<f32>, 64>;

// z forward, influence function, z inverse: the workgroup (ky group, kx)
// holds the lines of consecutive ky, a contiguous block of the half
// spectrum. Between the transforms every mode is multiplied by
//   G(m) = C exp(-pi^2 m^2 / alpha^2) / (pi V m^2 |b(m)|^2),  m = k / L.
// With COMPUTE_ENERGY the energy 1/2 sum G |S|^2 and the virial
// e (1 - 2 pi^2 m^2 / alpha^2) of these lines are returned by lane 0; a line
// with 0 < kx < Kx/2 stands for its mirror image too.
fn convolve_z(group: vec3<u32>, lid: u32) -> vec2<f32> {
  let points = pc.grid.z;
  let lines = lines_per_group(points, pc.grid.y);
  let count = lines * points;
  let first_ky = lines * group.x;
  let valid = min(lines, pc.grid.y - first_ky) * points;
  let base = (group.y * pc.grid.y + first_ky) * points;
  for (var e = lid; e < count; e += 64u) {
    var value = vec2<f32>(0.0);
    if (e < valid) { value = spectrum[spectrum_at(base + e)]; }
    line[e] = value;
  }
  load_turns(lid, pc.grid.x + pc.grid.y, points);
  workgroupBarrier();
  let done = fft_stages(lid, points, count, 0u, 1.0);

  let lengths = box_lengths();
  let factor = PI * PI / (pc.box_.w * pc.box_.w);
  let mx = f32(group.y) / lengths.x;
  let prefactor = COULOMB / (PI * lengths.x * lengths.y * lengths.z) * moduli[group.y];
  let weight = select(1.0, 0.5, group.y == 0u || 2u * group.y == pc.grid.x);
  var total = vec2<f32>(0.0);
  for (var e = lid; e < valid; e += 64u) {
    let l = e / points;
    let kz = e - l * points;
    let ky = first_ky + l;
    let my = frequency(ky, pc.grid.y) / lengths.y;
    let mz = frequency(kz, points) / lengths.z;
    let m2 = mx * mx + my * my + mz * mz;
    let value = line[done + e];
    var g = 0.0;
    // The m = 0 term is the uniform background, not part of this sum.
    if (m2 > 0.0) {
      g = prefactor * moduli[pc.grid.x + ky] * moduli[pc.grid.x + pc.grid.y + kz]
        * exp(-factor * m2) / m2;
    }
    if (COMPUTE_ENERGY) {
      let energy = weight * g * dot(value, value);
      total += vec2<f32>(energy, energy * (1.0 - 2.0 * factor * m2));
    }
    line[done + e] = g * value;
  }
  workgroupBarrier();
  let back = fft_stages(lid, points, count, done, -1.0);
  for (var e = lid; e < valid; e += 64u) { spectrum[spectrum_at(base + e)] = line[back + e]; }

  if (COMPUTE_ENERGY) {
    sums[lid] = total;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (lid < stride) { sums[lid] += sums[lid + stride]; }
      workgroupBarrier();
    }
    return sums[0];
  }
  return vec2<f32>(0.0);
}

// The force-only pipeline: `acc` is not among its bindings.
@compute @workgroup_size(64)
fn fft_z(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  convolve_z(group, lid);
}

// The same with COMPUTE_ENERGY set: one fixed-point add per workgroup into
// the electrostatic energy and the virial of the tile engine. The words are
// cleared by the kernel that publishes them, not here.
@compute @workgroup_size(64)
fn fft_z_energy(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let total = convolve_z(group, lid);
  if (lid == 0u) {
    acc_add(energy_word(1u), total.x);
    acc_add(energy_word(3u), total.y);
  }
}

// x inverse. The workgroup rebuilds the complex lines A + i B of the real
// rows 2j and 2j + 1 from their half spectra (the mirror half is
// conj(A) + i conj(B)), transforms them and stores the real part as row 2j
// and the imaginary part as row 2j + 1 of the potential.
@compute @workgroup_size(64)
fn fft_x_inverse(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let points = pc.grid.x;
  let rows = pc.rows.x;
  let lines = lines_per_group(points, pc.rows.y);
  let row0 = 2u * lines * wide_index(group);
  if (row0 >= rows) { return; }
  let count = lines * points;
  // One complex line per lane and step: lanes take neighbouring row pairs.
  let inputs = (points / 2u + 1u) * lines;
  for (var i = lid; i < inputs; i += 64u) {
    let k = i / lines;
    let l = i - k * lines;
    let ra = row0 + 2u * l;
    var a = vec2<f32>(0.0);
    var b = vec2<f32>(0.0);
    if (ra < rows) {
      let y = ra / pc.grid.z;
      let z = ra - y * pc.grid.z;
      a = spectrum[spectrum_at((k * pc.grid.y + y) * pc.grid.z + z)];
      if (ra + 1u < rows) {
        // z + 1, or z = 0 of the next y: the next row either way.
        let y1 = (ra + 1u) / pc.grid.z;
        let z1 = ra + 1u - y1 * pc.grid.z;
        b = spectrum[spectrum_at((k * pc.grid.y + y1) * pc.grid.z + z1)];
      }
    }
    line[l * points + k] = vec2<f32>(a.x - b.y, a.y + b.x);
    if (k != 0u && 2u * k != points) {
      line[l * points + points - k] = vec2<f32>(a.x + b.y, b.x - a.y);
    }
  }
  load_turns(lid, 0u, points);
  workgroupBarrier();
  let done = fft_stages(lid, points, count, 0u, -1.0);
  for (var e = lid; e < count; e += 64u) {
    let l = e / points;
    let x = e - l * points;
    let ra = row0 + 2u * l;
    if (ra >= rows) { continue; }
    let value = line[done + e];
    potential[mesh_at(ra * points + x)] = value.x;
    if (ra + 1u < rows) { potential[mesh_at((ra + 1u) * points + x)] = value.y; }
  }
}

// ---------------------------------------------------------------------------
// Gradient dE/dr of every atom from the mesh potential and the analytic
// spline derivatives, added to the pair gradient the pair kernel stored
// earlier in the pass. Each of the atom's four lanes sums its plane of the
// stencil; the atom's first lane adds the four parts in lane order and
// stores the element whole.

var<workgroup> parts: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn gather(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let i = wide_index(group) * 16u + (lid >> 2u);
  var part = vec3<f32>(0.0);
  var valid = false;
  if (i < n_atoms()) {
    let q = sys[sys_at(2u * i)].x;
    let p = sys[sys_at(2u * i + 1u)].xyz;
    if (usable(q, p)) {
      valid = true;
      let s = spline(p);
      let grid = pc.grid.xyz;
      let jx = lid & 3u;
      let x = wrap(s.cell.x + jx, grid.x);
      // Sums over the lane's 16 points with the weights of y and z: plain,
      // differentiated along y, differentiated along z.
      var sum = vec3<f32>(0.0);
      for (var jy = 0u; jy < 4u; jy++) {
        let y = wrap(s.cell.y + jy, grid.y);
        var value = 0.0;
        var slope = 0.0;
        for (var jz = 0u; jz < 4u; jz++) {
          let z = wrap(s.cell.z + jz, grid.z);
          let phi = potential[mesh_at((y * grid.z + z) * grid.x + x)];
          value += s.tz[jz] * phi;
          slope += s.dz[jz] * phi;
        }
        sum += vec3<f32>(s.ty[jy] * value, s.dy[jy] * value, s.ty[jy] * slope);
      }
      part = q * vec3<f32>(grid) / box_lengths() * vec3<f32>(s.dx[jx], s.tx[jx], s.tx[jx]) * sum;
    }
  }
  parts[lid] = vec4<f32>(part, 0.0);
  workgroupBarrier();
  if (valid && (lid & 3u) == 0u) {
    let g = ((parts[lid].xyz + parts[lid + 1u].xyz) + parts[lid + 2u].xyz) + parts[lid + 3u].xyz;
    pair_grad[grad_at(i)] = vec4<f32>(pair_grad[grad_at(i)].xyz + g, 0.0);
  }
}
