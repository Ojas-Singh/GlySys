//! Leap-frog with Nose-Hoover temperature coupling and isotropic
//! Parrinello-Rahman pressure coupling for the resident explicit engine.
//!
//! The equations, their discretization and the order of operations are those
//! of `glysys-dynamics::coupling` and `ExplicitSimulation::leapfrog_step`
//! (the GROMACS `md` integrator); the host schedules the kernels of each step
//! from the step number, so no coupling decision is taken on the device and
//! nothing is read back between steps. One step, with the stored velocities
//! half a step behind the stored positions:
//!
//!   thermostat step     reduce (old), couple
//!   every step          kick_drift, SETTLE/SHAKE (pbc.wgsl)
//!   pressure step       reduce (new), pressure
//!   barostat step       scale, apply_box
//!   COM removal step    reduce (new), remove_com
//!   every hundredth     wrap
//!   every step          forces at the new positions
//!
//! Thermostat and barostat variables live in `cs`, in f32. The box lengths
//! are also written into the uniforms of the pair, bonded and mesh kernels,
//! which this module binds as storage for that one purpose.

struct Coupling {
  sizes: vec4<u32>,       // atoms, partial groups, aux status word, aux rebuild word
  box_: vec4<f32>,        // Lx, Ly, Lz (A); cutoff
  box_velocity: vec4<f32>, // A/ps
  xi: vec4<f32>,          // Nose-Hoover friction of groups 0, 1 (1/ps); their time integrals
  factor: vec4<f32>,      // this step: 1/2 dt_T xi of groups 0, 1
  drag: vec4<f32>,        // this step: dt_p (db/dt)/b per axis; w: a pressure is stored
  kinetic_old: vec4<f32>, // kinetic energy of groups 0, 1 before the step (kcal/mol)
  kinetic_new: vec4<f32>, // the same after the step; z: constraint virial (amu A^2)
  momentum0: vec4<f32>,   // sum m v of COM group 0 (amu A/ps)
  momentum1: vec4<f32>,
  pressure: vec4<f32>,    // bar; mean kinetic energy of the step (kcal/mol); virial used (kcal/mol)
  // Constants of the run, written by the host.
  inverse_q: vec4<f32>,   // 1/Q of groups 0, 1 (1/(K ps^2)); reference temperatures (K)
  per_dof: vec4<f32>,     // 2/(dof kB) of groups 0, 1 (K mol/kcal); dt_T; dt_p (ps)
  barostat: vec4<f32>,    // 4 pi^2 beta/(3 tau_p^2) (1/(bar ps^2)); P0 (bar); dispersion term (kcal A^3/mol); dt (ps)
  com: vec4<f32>,         // 1/mass of COM groups 0, 1 (1/amu)
  list: vec4<f32>,        // box change since the pair list was built (A); allowance (A); rebuild count seen (bits)
}

// One element per replica of a batch.
@group(0) @binding(0) var<storage, read_write> cs: array<Coupling>;
// sys[2i] = (charge, sigma, epsilon, mass); sys[2i+1] = position.
@group(0) @binding(1) var<storage, read_write> sys: array<vec4<f32>>;
// state[i] = velocity; state[n + i] = position at the start of the step.
@group(0) @binding(2) var<storage, read_write> state: array<vec4<f32>>;
// out[n + i] = gradient (w of atom 0: virial of the last energy pass);
// out[2n + k].x = constraint virial of SETTLE/SHAKE invocation k.
@group(0) @binding(3) var<storage, read> out: array<vec4<f32>>;
// Bit 0: temperature group; bit 1: center-of-mass group; the other bits:
// the first atom of the atom's molecule.
@group(0) @binding(4) var<storage, read> groups: array<u32>;
// Three vec4 per partial group: (ke0, ke1, constraint virial, 0), p0, p1.
@group(0) @binding(5) var<storage, read_write> partials: array<vec4<f32>>;
// Uniforms of the other kernels, bound as storage to rewrite the box.
@group(0) @binding(6) var<storage, read_write> pbc_config: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> tile_config: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> mesh_config: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> aux: array<atomic<u32>>;

override COUPLED: bool = false;
override THERMOSTAT: bool = false;
override BAROSTAT: bool = false;
override REDUCE_NEW: bool = false;
// Elements of `tile_config` and `mesh_config` that hold the box lengths of
// the first replica; the other replicas' follow.
override TILE_BOX_ELEMENT: u32 = 20u;
override MESH_BOX_ELEMENT: u32 = 3u;

// Batched replicas (docs/batched-replicas.md): the replica of a workgroup is
// its z index, and each per-replica buffer holds the replicas one after
// another at these strides (elements). One system: REPLICAS = 1 and the
// replica is the constant 0.
override REPLICAS: u32 = 1u;
override SYS_STRIDE: u32 = 0u;
override STATE_STRIDE: u32 = 0u;
override OUT_STRIDE: u32 = 0u;
override AUX_STRIDE: u32 = 0u;
override PARTIAL_STRIDE: u32 = 0u;

var<private> replica: u32;
fn enter(z: u32) { replica = select(0u, z, REPLICAS > 1u); }
fn sys_at(k: u32) -> u32 { return replica * SYS_STRIDE + k; }
fn state_at(k: u32) -> u32 { return replica * STATE_STRIDE + k; }
fn out_at(k: u32) -> u32 { return replica * OUT_STRIDE + k; }
fn aux_at(k: u32) -> u32 { return replica * AUX_STRIDE + k; }
fn partial_at(k: u32) -> u32 { return replica * PARTIAL_STRIDE + k; }

const ACCEL: f32 = 418.4;
const BAR_PER_KCAL_MOL_A3: f32 = 69476.95457055373;
const PARTIAL_ATOMS: u32 = 1024u;
const STATUS_BOX_TOO_SMALL: u32 = 9u;
const STATUS_BOX_RUNAWAY: u32 = 10u;

fn n_atoms() -> u32 { return cs[replica].sizes.x; }

// ---------------------------------------------------------------------------
// Kinetic energy of the temperature groups, momentum of the center-of-mass
// groups and the constraint virial, in two fixed-order levels: 1024 atoms per
// workgroup, then every workgroup's partial.

var<workgroup> red_a: array<vec4<f32>, 64>;
var<workgroup> red_b: array<vec4<f32>, 64>;
var<workgroup> red_c: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn reduce_partial(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let n = n_atoms();
  var a = vec4<f32>(0.0);
  var b = vec4<f32>(0.0);
  var c = vec4<f32>(0.0);
  for (var t = 0u; t < PARTIAL_ATOMS / 64u; t++) {
    let i = group.x * PARTIAL_ATOMS + 64u * t + lid;
    if (i < n) {
      let v = state[state_at(i)].xyz;
      let mass = sys[sys_at(2u * i)].w;
      let kinetic = mass * dot(v, v) / (2.0 * ACCEL);
      let bits = groups[i];
      if ((bits & 1u) == 0u) { a.x += kinetic; } else { a.y += kinetic; }
      if (REDUCE_NEW) {
        a.z += out[out_at(2u * n + i)].x;
        if ((bits & 2u) == 0u) { b += vec4<f32>(mass * v, 0.0); } else { c += vec4<f32>(mass * v, 0.0); }
      }
    }
  }
  red_a[lid] = a;
  red_b[lid] = b;
  red_c[lid] = c;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      red_a[lid] += red_a[lid + stride];
      red_b[lid] += red_b[lid + stride];
      red_c[lid] += red_c[lid + stride];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    partials[partial_at(3u * group.x)] = red_a[0];
    partials[partial_at(3u * group.x + 1u)] = red_b[0];
    partials[partial_at(3u * group.x + 2u)] = red_c[0];
  }
}

@compute @workgroup_size(64)
fn reduce_final(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  enter(group.z);
  let count = cs[replica].sizes.y;
  var a = vec4<f32>(0.0);
  var b = vec4<f32>(0.0);
  var c = vec4<f32>(0.0);
  for (var k = lid; k < count; k += 64u) {
    a += partials[partial_at(3u * k)];
    b += partials[partial_at(3u * k + 1u)];
    c += partials[partial_at(3u * k + 2u)];
  }
  red_a[lid] = a;
  red_b[lid] = b;
  red_c[lid] = c;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      red_a[lid] += red_a[lid + stride];
      red_b[lid] += red_b[lid + stride];
      red_c[lid] += red_c[lid + stride];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    if (REDUCE_NEW) {
      cs[replica].kinetic_new = red_a[0];
      cs[replica].momentum0 = red_b[0];
      cs[replica].momentum1 = red_c[0];
    } else {
      cs[replica].kinetic_old = red_a[0];
    }
  }
}

// ---------------------------------------------------------------------------
// Thermostat frictions from the group temperatures of the stored velocities,
// box velocities from the pressure of the previous step, and the factors the
// velocity update of this step uses.

@compute @workgroup_size(1)
fn couple(@builtin(workgroup_id) group: vec3<u32>) {
  enter(group.z);
  var factor = vec4<f32>(0.0);
  if (THERMOSTAT) {
    let dt_t = cs[replica].per_dof.z;
    let temperature = cs[replica].kinetic_old.xy * cs[replica].per_dof.xy;
    let old = cs[replica].xi.xy;
    let next = old + dt_t * cs[replica].inverse_q.xy * (temperature - cs[replica].inverse_q.zw);
    cs[replica].xi = vec4<f32>(next, cs[replica].xi.zw + 0.5 * dt_t * (old + next));
    factor = vec4<f32>(0.5 * dt_t * next, 0.0, 0.0);
  }
  cs[replica].factor = factor;
  var drag = vec3<f32>(0.0);
  if (BAROSTAT) {
    let dt_p = cs[replica].per_dof.w;
    let b = cs[replica].box_.xyz;
    var velocity = cs[replica].box_velocity.xyz;
    // The first step of a run has no pressure yet.
    if (cs[replica].drag.w != 0.0) {
      let inverse_mass = cs[replica].barostat.x / max(b.x, max(b.y, b.z));
      let volume = b.x * b.y * b.z;
      let relative = (cs[replica].pressure.x - cs[replica].barostat.y) * dot(1.0 / (b * b), vec3<f32>(1.0)) / 3.0;
      velocity += dt_p * inverse_mass * volume * relative * b;
      cs[replica].box_velocity = vec4<f32>(velocity, 0.0);
    }
    // The box and the coordinates are scaled by 1 + drag in f32; using that
    // same rounded number in the velocity update keeps the three consistent.
    drag = (vec3<f32>(1.0) + dt_p * velocity / b) - vec3<f32>(1.0);
    if (!all(abs(drag) <= vec3<f32>(0.1))) {
      atomicStore(&aux[aux_at(cs[replica].sizes.z)], STATUS_BOX_RUNAWAY);
      drag = vec3<f32>(0.0);
    }
  }
  cs[replica].drag = vec4<f32>(drag, 0.0);
}

// v' = [v (1 - f - drag) + dt a] / (1 + f), x' = x + dt v'.
@compute @workgroup_size(64)
fn kick_drift(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  let n = n_atoms();
  if (i >= n) { return; }
  let dt = cs[replica].barostat.w;
  let mass = max(sys[sys_at(2u * i)].w, 1e-12);
  let gradient = out[out_at(n + i)].xyz;
  let v = state[state_at(i)];
  var keep = vec3<f32>(1.0);
  var kick = -dt * ACCEL / mass;
  if (COUPLED) {
    var f = cs[replica].factor.x;
    if ((groups[i] & 1u) != 0u) { f = cs[replica].factor.y; }
    let inverse = 1.0 / (1.0 + f);
    keep = (vec3<f32>(1.0 - f) - cs[replica].drag.xyz) * inverse;
    kick *= inverse;
  }
  let velocity = v.xyz * keep + kick * gradient;
  let position = sys[sys_at(2u * i + 1u)].xyz;
  state[state_at(i)] = vec4<f32>(velocity, v.w);
  state[state_at(n + i)] = vec4<f32>(position, 0.0);
  sys[sys_at(2u * i + 1u)] = vec4<f32>(position + dt * velocity, 0.0);
}

// Pressure of this step from the virial of the stored forces, the constraint
// forces of this step and the mean of the two half-step kinetic energies.
@compute @workgroup_size(1)
fn pressure(@builtin(workgroup_id) group: vec3<u32>) {
  enter(group.z);
  let n = n_atoms();
  let dt = cs[replica].barostat.w;
  let kinetic = 0.5 * ((cs[replica].kinetic_old.x + cs[replica].kinetic_old.y) + (cs[replica].kinetic_new.x + cs[replica].kinetic_new.y));
  let virial = out[out_at(n)].w + cs[replica].kinetic_new.z / (dt * dt * ACCEL);
  let b = cs[replica].box_.xyz;
  let volume = b.x * b.y * b.z;
  let value = (2.0 * kinetic + virial) / (3.0 * volume) + cs[replica].barostat.z / (volume * volume);
  cs[replica].pressure = vec4<f32>(value * BAR_PER_KCAL_MOL_A3, kinetic, virial, 0.0);
  cs[replica].drag = vec4<f32>(cs[replica].drag.xyz, 1.0);
}

// Scale the coordinates with the box. They are stored relative to the box
// center, which is the fixed point of the scaling.
@compute @workgroup_size(64)
fn scale(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  if (i >= n_atoms()) { return; }
  let factor = vec3<f32>(1.0) + cs[replica].drag.xyz;
  sys[sys_at(2u * i + 1u)] = vec4<f32>(sys[sys_at(2u * i + 1u)].xyz * factor, 0.0);
}

// The new box for every kernel. A pair list built for an older box stays
// valid while the box has changed by less than the allowance taken from the
// skin; beyond it a rebuild is requested.
@compute @workgroup_size(1)
fn apply_box(@builtin(workgroup_id) group: vec3<u32>) {
  enter(group.z);
  let old = cs[replica].box_.xyz;
  let next = old * (vec3<f32>(1.0) + cs[replica].drag.xyz);
  let cutoff = cs[replica].box_.w;
  if (!(min(next.x, min(next.y, next.z)) > 2.0 * cutoff)) {
    atomicStore(&aux[aux_at(cs[replica].sizes.z)], STATUS_BOX_TOO_SMALL);
    return;
  }
  cs[replica].box_ = vec4<f32>(next, cutoff);
  // The pbc uniform's box is read only by the single-system CSR kernels.
  if (replica == 0u) { pbc_config[1] = vec4<f32>(next, pbc_config[1].w); }
  tile_config[TILE_BOX_ELEMENT + replica] = vec4<f32>(next, 0.0);
  mesh_config[MESH_BOX_ELEMENT + replica] = vec4<f32>(next, 0.0);
  let change = abs(next - old);
  let rebuilds = atomicLoad(&aux[aux_at(cs[replica].sizes.w + 1u)]);
  var since = cs[replica].list.x;
  if (rebuilds != bitcast<u32>(cs[replica].list.z)) { since = 0.0; }
  // A pair across a periodic face moves by the box change along each axis.
  since += length(change);
  if (since > cs[replica].list.y) {
    atomicStore(&aux[aux_at(cs[replica].sizes.w)], 1u);
    since = 0.0;
  }
  cs[replica].list = vec4<f32>(since, cs[replica].list.y, bitcast<f32>(rebuilds), 0.0);
}

// Bring every molecule back to the periodic cell around the origin, whole.
// Positions are never wrapped otherwise (bonded terms and SETTLE need whole
// molecules), and single precision loses the bond lengths of a molecule that
// has diffused a few boxes away. Every atom of a molecule takes the shift of
// its first atom's position at the start of the step, which no invocation of
// this kernel writes; all other kernels see positions modulo the box.
@compute @workgroup_size(64)
fn wrap(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  let n = n_atoms();
  if (i >= n) { return; }
  let anchor = groups[i] >> 2u;
  let b = cs[replica].box_.xyz;
  let shift = b * round(state[state_at(n + anchor)].xyz / b);
  sys[sys_at(2u * i + 1u)] = vec4<f32>(sys[sys_at(2u * i + 1u)].xyz - shift, 0.0);
}

@compute @workgroup_size(64)
fn remove_com(@builtin(global_invocation_id) id: vec3<u32>) {
  enter(id.z);
  let i = id.x;
  if (i >= n_atoms()) { return; }
  var drift = cs[replica].momentum0.xyz * cs[replica].com.x;
  if ((groups[i] & 2u) != 0u) { drift = cs[replica].momentum1.xyz * cs[replica].com.y; }
  state[state_at(i)] = vec4<f32>(state[state_at(i)].xyz - drift, state[state_at(i)].w);
}
