# Batched replicas on one GPU

GlycoShape runs thousands of small explicit-solvent glycan boxes (7,000-20,000
atoms). One such box does not fill a GPU: a step of the 7,714-atom glycan box
is about 19 dispatches whose device time is dominated by the launch and
barrier floor (~3 us each on the GB10), not by arithmetic. Several sessions on
one device do not help either, because wgpu orders every dispatch that writes
a storage buffer after all earlier work in the queue, so their kernels run one
after another. The resident engine therefore takes a *batch*: R replicas of
the same prepared system (same atoms and parameters; their own coordinates,
velocities, box, thermostat and barostat variables and random streams) in one
set of buffers, with every dispatch covering all R replicas. The launch cost
of a step is paid once per batch instead of once per replica.

## Replica index and buffer layout

* The replica of a workgroup is its `workgroup_id.z`; every dispatch of a
  batched engine is `(x, y, R)`. No kernel used the z dimension before, so
  the x/y shapes (and the 32,768-wide split of large dispatches) are
  unchanged.
* Every per-replica buffer holds R copies of the single-replica layout one
  after another (replica-major). A kernel adds `replica * STRIDE` to its
  indices; the strides are pipeline override constants. A single system is
  built with stride 0 and `REPLICAS = 1`, so its pipelines are the kernels of
  the unbatched engine (the offset folds away in the driver's compiler): the
  R = 1 path is the existing fast path, not a special case of the batched
  one.
* Replicated (per replica): positions/parameters (`sys`), velocities and
  start-of-step positions (`state`), gradients/energies/partials (`out`),
  molecule-frame coordinates (`bcoords`), status and rebuild words (`aux`),
  the tile engine's `work` (sort order, buckets, tile lists, reference
  positions), `blocks`, fixed-point accumulators `acc`, `pair_grad`,
  `part_grad`, the three PME meshes, the leap-frog coupling state and its
  reduction partials.
* Shared: the topology and parameter tables (specials, bonded terms, tile
  atom/term tables, coupling groups, PME twiddles and spline moduli), the
  pbc configuration uniform (time step, counts), and the indirect dispatch
  arguments of the list rebuild.

## Per-replica scalars

* Box: NPT boxes diverge, so each replica has its own. The pair kernel
  already binds eight storage buffers (the WebGPU limit), so the box cannot
  come from a new binding; the tile and mesh uniforms end with
  `boxes: array<vec4<f32>, MAX_REPLICAS>` (256 replicas, 4 KiB), and
  `apply_box` writes element `BOX_ELEMENT + replica` through its storage
  view. The pbc uniform's box is read only by the historical CSR kernels,
  which a batch does not run; `apply_box` keeps it for replica 0 only (no two
  invocations write it).
* Leap-frog coupling state: `cs` is an `array<Coupling>`, one 256-byte
  element per replica (thermostat and barostat variables, box, pressure, and
  the reference temperatures, so replicas may run at different temperatures:
  the basis for replica exchange).
* Status: each replica has its own sticky status word, rebuild flag and
  rebuild counter in its `aux` region. A failure in one replica cannot set
  another's word.

## Pair lists

Each replica rebuilds its own list exactly when one of its atoms has moved
half the skin (or the barostat has used up the box-change allowance), as it
would alone. `check_rebuild` runs per replica; `prepare_args` (one
invocation) ORs the rebuild flags and writes the indirect arguments
`(blocks, 1, R)` when any replica rebuilds and zero workgroups otherwise; a
rebuild workgroup whose replica has a clear flag returns at once (a
workgroup-uniform test), leaving that replica's tiles, reference positions
and counter untouched. The alternative, rebuilding every replica when any
needs it, was measured as a patched variant on the glycan box: the same
device time per replica-step at 4, 8 and 16 replicas (within 1%), because the
replicas' rebuild steps are strongly correlated (all are rebuilt at each
common resort, and their fastest atoms reach half the skin after about the
same number of steps), so it adds only 7-12% replica-rebuilds, and several
replicas' tile builds share one dispatch. Per-replica rebuild costs the same
and keeps each replica's list, and so its trajectory, its own. The spatial
resort is scheduled by the host every 64 steps and after uploads, the same
for all replicas (as each would do alone).

The pair kernel's workgroups per block (`pair_splits`) are chosen from the
total number of blocks of the batch, so a large batch uses one workgroup per
block (measured against two: equal at 4 replicas, 1-1.5% faster at 8 and
16). Replica r of a batch does the arithmetic of the same replica run
alone with the same number of workgroups per block, and is bitwise identical
to it (see below for the driver's part in that); with a different number,
the f32 pair gradients are summed in another order.

## Limits

Per-replica bytes times R are checked against `max_buffer_size` and
`max_storage_buffer_binding_size` for every replicated binding; R is also
bounded by `MAX_REPLICAS` and `max_compute_workgroups_per_dimension`.
`ResidentPbc::max_batch_replicas` gives the largest batch the device takes,
and the runtime splits a larger request into several batches. Browser
WebGPU's default limits (128 MiB per storage binding) allow far fewer
replicas than native Vulkan; the same check applies there.

## Which kernels change

All kernels of the tiled engine (`pbc_tiles.wgsl`, 16 entry points), the
PME mesh (`pbc_pme.wgsl`, 7), the leap-frog coupling (`pbc_leapfrog.wgsl`,
9) and the integrator kernels of `pbc.wgsl` that the tiled engine uses
(SETTLE/SHAKE, RATTLE, the bonded frame, the LF-middle, BAOAB and
velocity-Verlet kicks and drifts, the OU thermostat, the scalar
reduction). The historical CSR and fixed-row pair kernels stay single-system;
a batch needs the tiled engine.

## Host side

`ResidentPbc` takes a replica count (1 for the existing constructors).
Uploads write one replica's region; an advance encodes the same step plan
for all replicas (they share the step counter and protocol schedule); one
readback submission returns every replica's snapshot, coupling variables and
status word. `glysys-runtime` holds one host `ExplicitSimulation` per
replica beside the batched evaluator; checkpoints are per replica and in the
existing format, so any replica can be resumed alone.

## Measured (GB10, November 2026)

Replica r of a batch is bitwise identical to the same replica run alone with
the same pair-kernel splits (GPU tests for PME NPT and reaction-field NVT
leap-frog and LF-middle; `glysys-md run --replicas 3` against three single
runs on the 7,714-atom glycan box: identical checkpoints, frames and DCD).
The single-system path is unchanged: its forces and 50 leap-frog steps are
bitwise those of the engine before batching (glycan box, PME and reaction
field), and its device time per step is 206.9 µs against 207.2 µs before
(interleaved runs).

Bitwise holds while the driver compiles a kernel to the same code. On the
GB10 the NVIDIA driver switched to other code for identical shaders after
about 17 device contexts in one process: a small (2,394-atom) box evaluated
in 20 successive contexts gave one result 17 times and another, differing in
the last bit of forces and energies, 3 times, with the engine before
batching as with this one; the 7,714-atom box was the same in all 12 tried.
Test processes create many contexts, so the GPU tests accept, where two runs
are not bitwise equal, what such a last-bit difference grows to (1e-5 Å
after one step).

Device time per replica-step, from GPU timestamps between the dispatches of
2,000 steps. The GPU was shared with other jobs throughout, so the figures
are per-stage minima with the list rebuilds and coupling steps amortised
over the steps they ran on (medians at moderate load agree to a few
percent):

| replicas | 7,714 atoms (µs) | gain | 16,273 atoms (µs) | gain |
|---|---|---|---|---|
| 1 | 205 | 1.00 | 293 | 1.00 |
| 2 | 141 | 1.46 | 231 | 1.27 |
| 4 | 114 | 1.80 | 222 | 1.32 |
| 8 | 102 | 2.01 | 192 | 1.52 |
| 16 | 93 | 2.21 | 200 | 1.47 |

Batching removes the launch and latency floor: per replica the PME
transforms fall from ~8 to ~1.6 µs each, the bonded, constraint, finalize,
integration and displacement-check kernels by 4-10 times, the empty
dispatches of the list-rebuild stages to nothing. What remains is the pair
kernel, which is bound by arithmetic once the device is full (58 µs per
replica of the glycan box at 16, against 77 alone; 121-126 µs of the
16,273-atom box against 143), and the PME spread, bound by its atomics
(~10.5 µs per glycan replica at any R). The larger box gains less because
its pair kernel was a larger share of its step to begin with. Memory is
13.8 MB per glycan replica and 28.7 MB per 16,273-atom replica. Batches of
32 and 64 could not be timed on the shared GPU: their kernels last longer
than the other jobs' time slices, so even the minima include those slices.
