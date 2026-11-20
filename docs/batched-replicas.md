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
needs it, costs a full tile build of every replica on most steps once R is
large (a 7.7k-atom replica rebuilds every ~6 steps), and makes a replica's
list depend on the others. The spatial resort is scheduled by the host every
64 steps and after uploads, the same for all replicas (as each would do
alone).

The pair kernel's workgroups per block (`pair_splits`) are chosen from the
total number of blocks of the batch, so a large batch uses one workgroup per
block. Replica r of a batch is bitwise identical to the same replica run
alone with the same number of workgroups per block; with a different number,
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
