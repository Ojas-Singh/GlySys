# GlySys for Python

`glysys` is the Python package of GlySys: structure repair, Amber/GLYCAM
preparation, single-point energies and the native molecular-dynamics engine,
with numpy arrays in and out. It is a compiled extension (PyO3, one abi3 wheel
for CPython 3.9 and later) around the same Rust crates as `glysysbuilder` and
`glysys-md`; no AmberTools, OpenMM or GROMACS is needed. `System.to_openmm()`
hands a prepared system to OpenMM when that is installed.

Units throughout: Å, ps (time steps in fs), kcal/mol, K, bar, g/mL, e.

## Install

Wheels are not on PyPI yet. Build from a checkout (Rust 1.97 or later):

```console
python -m venv .venv && . .venv/bin/activate
pip install maturin numpy
maturin develop --release        # or: pip install .
pip install openmm pytest        # optional: OpenMM handoff and the tests
pytest python/tests
```

## Worked example: PDB entry to a numpy trajectory

```python
import numpy as np
import glysys

fixed = glysys.fix("1GYA")              # download (cached), repair, protonate at pH 7
print(fixed.summary)
# Fixed 1976 -> 1975 atoms (0 heavy atoms rebuilt, 0 residues modelled, 896 hydrogens added)

system = glysys.prepare(fixed, padding=12.0, salt=0.15, seed=1)
print(system)
# <glysys.System: 31689 atoms (1975 solute, 1 glycans), 9887 waters, 26 Na+, 27 Cl-,
#  box 68.9 x 73.5 x 67.0 Å, charge -0.000>
print(system.glycans[0]["attachment_site"], system.glycans[0]["glycam"])
# A/ASN/65 DManpa1-2DManpa1-3[DManpa1-3[DManpa1-2DManpa1-6]DManpa1-6]DManpb1-4DGlcpNAcb1-4DGlcpNAcb1-OH

sim = glysys.Simulation(system, backend="auto", threads=8, seed=1,
                        frame_interval=500, frame_atoms="solute")
sim.minimize()
trajectory = sim.run(ps=10)             # 5,000 steps of 2 fs
print(sim.backend, trajectory)
# GPU <glysys.Trajectory: 10 frames of 1975 atoms, 1-10 ps>

xyz = trajectory.coordinates            # (10, 1975, 3) float32, Å
glycan = system.glycan_atoms()
m = system.masses[glycan]
centre = (xyz[:, glycan] * m[:, None]).sum(1) / m.sum()
rg = np.sqrt((m * ((xyz[:, glycan] - centre[:, None]) ** 2).sum(-1)).sum(1) / m.sum())
```

`trajectory` also holds `time`, `step`, `potential_energy`, `kinetic_energy`,
`temperature`, `pressure`, `density`, `box` and `segment` (the protocol
stage), one entry per frame; `trajectory.save_npz(path)` writes them all.
In a periodic box every molecule of a frame is whole, with its first atom in
the box, as `glysys-md` writes frames.

## Repair and inspection

`glysys.fix(source, ph=7.0, missing_residues="internal", naming="pdb", ...)` is
`glysysbuilder fix`: it returns a `FixResult` (`.pdb`, `.report`, `.write()`).
`glysys.inspect(source)` reports chains, residues, glycans with their
attachment sites and WURCS, protonation decisions, ligands that would get
OpenFF Sage, unsupported residues and missing heavy atoms; problems are
recorded in the report (`report.ok`, `report.error`) rather than raised.

A `source` is a path, PDB text, a file object, a `FixResult` or a PDB ID.
Ligand and modified-residue definitions come from the Chemical Component
Dictionary as on the command line: `ccd=` files or directories first, then
`~/.cache/glysys/ccd`, then the RCSB (only component codes are sent);
`offline=True` uses local definitions only.

## Preparation

`glysys.prepare(source, ...)` takes the options of `glysysbuilder prepare`:

| Python | command line |
| --- | --- |
| `fix=True` | `--fix` |
| `padding=12.0`, `salt=0.15`, `seed=0` | `--padding`, `--salt`, `--seed` |
| `water=False` / `ions=False` | `--no-water` / `--no-ions` |
| `protonation={"A:42": "HID"}` | `--protonation A:42=HID` |
| `cacl2=`, `mgcl2=`, `counterion="ca"`, `ecc=True` | `--cacl2`, `--mgcl2`, `--counterion`, `--ecc` |
| `protein_ff="ff19sb"`, `water_model="opc"` | `--protein-ff`, `--water` |
| `model=`, `altloc=` | `--model`, `--altloc` |
| `ccd=`, `offline=`, `ccd_cache=` | `--ccd`, `--offline`, `--ccd-cache` |

A system with ff19SB (`protein_ff="ff19sb"`) or another water model than
TIP3P is written for OpenMM, Amber and GROMACS; its energies include a `cmap`
term for ff19SB and the extra points of OPC and TIP4P-Ew, and `Simulation`
refuses it (GlySys' own engine does not integrate CMAP terms or virtual sites
yet).

The returned `System` has

- `report` and `manifest` (the `manifest.json` of the bundle), `glycans`,
  `warnings`, `metadata`, `n_atoms`, `n_solute_atoms`, `charge`, `box`;
- numpy arrays: `positions` (settable), `charges`, `masses`, `elements`,
  `atom_names`, `atom_types`, `residue_index`, `residue_names`,
  `residue_numbers`, `chain_ids`, `bonds`, `lennard_jones`, `solute_mask`, and
  `select(...)` / `glycan_atoms()` for index arrays;
- files: `write(directory)` (the whole bundle), `to_prmtop()`, `to_inpcrd()`,
  `to_gromacs()`, `to_pdb()`, `to_snapshot()`, each returning text or writing
  to a path; `glysys.load(directory)` reads a bundle back. Systems pickle
  through the lossless snapshot.

### Energies

`system.energy(components=False, model="auto")` evaluates the potential
energy through `glysys-energy`; `gradient()` and `forces()` return
`(n_atoms, 3)` arrays. `model` is `"rf"` (periodic reaction field, the
default dynamics model of a solvated box), `"pme"`, `"obc2"` (implicit
solvent, the default for a dry system) or `"vacuum"`; `positions=` evaluates
other coordinates without copying the system.

### OpenMM

```python
handoff = system.to_openmm()               # PME, 9 Å, h-bonds, rigid water
sim = openmm.app.Simulation(handoff.topology, handoff.system,
                            openmm.LangevinMiddleIntegrator(300, 1, 0.002))
sim.context.setPositions(handoff.positions)
```

`nonbonded_method="rf"` builds OpenMM's `CutoffPeriodic` as GlySys's own
reaction field (dielectric 78.5, no switching, no dispersion correction);
other keyword arguments go to `AmberPrmtopFile.createSystem`. The prmtop holds
TIP3P as tleap writes it (O-H and H-H bonds, no H-O-H angle), so a rigid water
gets tleap's H-H distance (1.5136 Å) and a flexible one an H-H spring;
`water="glysys"` gives every water GlySys' own terms instead (the H-O-H angle,
no H-H spring, and for rigid water the 1.51390 Å of GlySys' SETTLE). The test
suite checks that OpenMM's Reference platform gives the GlySys energies and
forces of the written prmtop, with GlySys' water, in vacuum, with reaction
field and with PME.

## Simulations

`glysys.Simulation(system_or_bundle_directory, backend="auto", threads=None,
protocol=None, mdp=None, temperature=None, timestep=None, timestep_fs=None,
hmr=None, hmr_water=None, seed=None, frame_interval=None, frame_atoms="all",
checkpoint=None)`

- `backend="auto"` uses the GPU when one is usable and the GPU engine runs
  the protocol, else the CPU; once the run has started `sim.backend` says
  which and `sim.fallback_reason` why. `"gpu"` raises instead of falling back:
  `SimulationError` (kind `unsupported-model`, at construction) naming what
  the GPU engine lacks for the protocol (e.g. Langevin with the dispersion
  correction, Langevin NPT, restraints), `DeviceUnavailableError` without a
  usable adapter. `glysys.devices()` lists the adapters wgpu sees. `threads`
  is the CPU thread count of this simulation.
- `hmr=True` (or a factor) repartitions hydrogen masses for this run, as
  `glysys-md run --hmr`, and allows `timestep_fs=4`; the water follows the
  integrator (repartitioned for the leap-frog recipe above 2 fs) unless
  `hmr_water` says. `glysys.prepare(..., hmr=True)` writes repartitioned
  masses into the system itself (water left alone unless `hmr_water=True`).
- The protocol is what `glysys-md run` infers (`glysys.default_protocol(system)`
  shows it); `protocol={...}` replaces fields (snake_case or the camelCase of
  protocol JSON), and `mdp=[...]` reads GROMACS files of the GOTW recipe as
  `glysys-md run --gromacs-mdp` does.
- `minimize(max_iterations=500)` must come before the first `run()`; without
  it, `run()` minimizes as the protocol says.
- `run(steps=None, ps=None, ns=None, callback=None)` integrates and returns the
  frames of that call; `sim.trajectory` holds every frame. Without a length
  the rest of the planned schedule runs; past it, the last stage continues.
- `positions`, `velocities`, `box`, `potential_energy`, `kinetic_energy`,
  `temperature`, `pressure`, `diagnostics` give the current state;
  `current_system()` is a `System` at the current coordinates and box.
- `save_checkpoint(path)` writes a v3 runtime checkpoint (the format of
  `glysys-md`); `Simulation(system, checkpoint=path)` continues from it.

`glysys.ReplicaSimulation(system, replicas=N, seeds=None, ...)` integrates N
replicas of one system on one GPU evaluator (`glysys-md run --replicas N`,
batched): the same protocol arguments as `Simulation`, one seed per replica
(default `seed`, `seed + 1`, ...). `run(...)` returns one `Trajectory` per
replica, `stopped` says why a replica stopped (the others go on), and
`save_checkpoint(r, path)` writes replica `r`'s checkpoint, which
`Simulation(system, checkpoint=path)` continues. Explicit-solvent protocols
with a GPU path only (leap-frog Nose-Hoover, with Parrinello-Rahman for NPT;
Langevin BAOAB or LF-middle NVT with reaction field); others raise
`SimulationError`.

Long calls release the GIL, so other Python threads keep running; a second
call on the same simulation from another thread raises instead of waiting.
Ctrl-C stops `run()` after the advance in progress (at most 100 steps on the
CPU and 2,500 on the GPU, never past the next frame) and keeps the completed
steps and frames.

## Errors

Every exception derives from `glysys.GlySysError` and carries the fields of
the Rust error. `UnsupportedResidueError` and `MissingAtomsError` (both
`PreparationError`) name the residue (`error.residue`, `error.residue_ref`),
and for an unrepaired input `error.report` holds the inspect report of the
whole structure, so `error.diagnostics` lists every residue at fault.
`InvalidOptionError` is also a `ValueError`, `GlySysIOError` an `OSError`,
`OutputExistsError` a `FileExistsError`. `SimulationError.kind` and
`cpu_fallback_valid` come from the runtime session.
