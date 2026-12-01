# GlySys

GlySys is a pure-Rust molecular-system and Amber/GLYCAM parameterization
library. It includes the `glysysbuilder` system-preparation CLI and the
native `glysys-md` simulation runner.
It repairs raw PDB entries (a PDBFixer-equivalent `fix` command), adds
force-field hydrogens, parameterizes proteins with ff14SB (or ff19SB),
carbohydrates with GLYCAM06j-1, DNA/RNA with OL15/OL3, structural metal ions
with Li/Merz 12-6 parameters and other small molecules (ligands, cofactors)
with the generic OpenFF Sage 2.2.1 force field and AM1-BCC charges, solvates
with TIP3P (or OPC, OPC3, SPC/E, TIP4P-Ew), adds ions for a neutral box at
0.15 M NaCl, and writes files for OpenMM and GROMACS.

The workspace also contains reusable AGPL-3.0-only libraries:

- `glysys-energy` evaluates Amber/GLYCAM bonded, nonbonded, restraint, and
  OBC2 GBSA terms in kcal/mol, with Cartesian gradients in kcal/mol/Å.
- `glysys-opt` provides deterministic seeded genetic search and L-BFGS
  minimization independently of any molecular representation.
- `glysys-runtime` provides the backend-neutral execution sessions shared by
  native MD, browser laboratory bindings, hydration, scoring, and ReGlyco.
  One coordinator-owned `GpuContext` supplies resident wgpu resources and the
  canonical WGSL kernels; CPU fallback and v3 checkpoints are handled at this
  boundary. See [`docs/runtime-sessions.md`](docs/runtime-sessions.md).

No AmberTools, acpype, Python, GROMACS, or OpenMM executable is invoked at
runtime. The exact public-domain AmberTools 23.6 parameter subset (and the
ff19SB and water-model files of AmberTools 24.8) is embedded in the crate.

## CLI

```console
glysysbuilder fix 1abc.pdb -o fixed.pdb --report fix-report.json
glysysbuilder fix 1abc.pdb -o fixed.pdb --ph 5.5 --missing-residues all --remove-water  # terminal tails too
glysysbuilder fix 8abc.cif.gz -o fixed.cif              # mmCIF in and out, gzipped input
glysysbuilder inspect input.pdb
glysysbuilder prepare 1abc.pdb --fix --output prepared   # repair a raw PDB entry first
glysysbuilder prepare 8abc.cif.gz --fix --output prepared   # an mmCIF-only entry
glysysbuilder prepare input.pdb --output prepared
glysysbuilder prepare input.pdb -o prepared --padding 12 --salt 0.15 --seed 7
glysysbuilder prepare input.pdb -o prepared --protonation A:42=HID
glysysbuilder prepare input.pdb -o dry --no-water
glysysbuilder prepare input.pdb -o water-only --no-ions
glysysbuilder prepare input.pdb -o prepared --hmr       # 3.024 Da hydrogens, for a 4 fs step
glysysbuilder prepare input.pdb -o prepared --protein-ff ff19sb --water opc   # for OpenMM/Amber/GROMACS

# Native MD on a prepared snapshot
glysys-md benchmark --input prepared --backend auto --threads 48 --steps 1000
glysys-md run --input prepared --output replica-01 --backend cpu --threads 48
glysys-md resume --input prepared --output replica-01 --backend cpu --threads 48
glysys-md run --input prepared --output replica-02 --hmr --timestep-fs 4   # repartition at run time
glysys-md devices
glysys-md resolve-mdp --mdp production.mdp --protocol-out resolved.protocol.json
glysys-md verify-gromacs --input prepared
```

The box is rectangular, `--padding` wider than the solute on every side, and
filled with Amber's equilibrated TIP3P box (216 waters in 18.77 Å) tiled from
one corner. Every distance is taken by the minimum image, across the faces of
the box. A water is left out where its oxygen comes within 2.4 Å of a solute
atom or one of its hydrogens within 1.6 Å. The tiling repeats every 18.77 Å,
not every box length, so at each pair of opposite faces it meets its own
periodic image out of register: of the waters that clash there (oxygens closer
than 2.5 Å, a hydrogen closer than 1.6 Å to an atom of another water), the
one in the most clashes is removed until none is left, and the seams are
refilled with waters from shifted copies of the template that clash with
nothing, up to the number of waters the tiling put clear of the solute, so
the water starts at the template's density (0.976 g/mL), give or take the
waters cut at the faces. `prepare` checks the box as written and refuses one
in which two heavy atoms of different molecules, or of a molecule and its own
image, are closer than 2.2 Å; the manifest gives the closest contact, the
closest heavy-atom contact and the density (`closest_contact`,
`closest_heavy_atom_contact`, `density_g_ml`).

`--salt` is the NaCl concentration of the bath the box stands for. The ion
counts follow SLTCAP (Schmit et al., J. Chem. Theory Comput. 2018, 14, 1823):
with N0 the ion pairs the water of the box holds at that concentration
(55.34 mol/L of water, counted from the waters left once the ions have taken
the place of some) and Q the charge of the solute, the box gets
sqrt(N0² + Q²/4) − Q/2 sodium and sqrt(N0² + Q²/4) + Q/2 chloride ions. A
neutral solute gets N0 pairs, and `--salt 0` leaves only the neutralizing
counter-ions. The ions replace waters chosen in a pseudo-random order set by
`--seed`, at least 5 Å from the solute and from each other by the minimum
image, so they start spread through the solvent. The seed moves the ions only;
the water is the same for every seed.

`--cacl2` and `--mgcl2` add CaCl2 and MgCl2 (mol/L) on top of the NaCl: each
Ca2+ or Mg2+ (Li/Merz 12-6 compromise set for TIP3P) comes with two Cl-, the
number counted from the water like the NaCl pairs, so the divalent salt adds
no charge and the NaCl still neutralizes the solute. `--ecc` applies the
electronic continuum correction with the conventions of prosECCo75 (Nencini et
al., J. Chem. Theory Comput. 2024): the ions become prosECCo75's scaled-charge
models (Na_s, K_s, Cl_s, Ca_s, Mg_ss), and every charged carbohydrate group
(carboxylate, sulfate, phosphate, ammonium) carries 0.75 of its charge, its
terminal atoms scaled and its central atom taking the rest. Water stays TIP3P
(prosECCo75 uses the CHARMM TIP3P), and protein residues are not scaled.

`glysys-md` is the native session adapter; it does not require WASM or a
browser. `--backend auto` (the default) runs on the GPU when one is usable
and the GPU engine has a path for the protocol, and otherwise on the CPU,
printing one line with the reason (also in `run.json`); `--backend vulkan`
refuses instead, naming what the GPU engine lacks (for example Langevin
dynamics with the dispersion correction, Langevin NPT, restraints). The GPU engine uses Vulkan on Linux and Windows, Metal on macOS and
DX12 on Windows; it has been run and measured through Vulkan only (the GPUs
named below), the Metal and DX12 builds are compile-checked. `--threads` is
per process, so a Slurm replica should receive only the CPUs in its
allocation. The default GPU policy is adaptive and queries
legal wgpu limits; `--gpu-memory low-memory` restores the historical 256 MiB
cap, while `--gpu-memory-mib N` sets an explicit aggregate budget. `devices`
prints adapter type, features, and limits so a Vulkan device can be audited
before a benchmark.

Explicit periodic dynamics runs with reaction-field or smooth particle-mesh
Ewald (PME) electrostatics, on the CPU and on the GPU. Three integrators are
available: velocity Verlet / BAOAB Langevin, OpenMM's LF-middle Langevin
scheme, both with the Monte Carlo barostat for constant pressure (reaction
field, on the CPU; on the GPU they run at constant volume), and the leap-frog
integrator of GROMACS' `md` with Nose–Hoover temperature coupling per group
and isotropic Parrinello–Rahman pressure coupling. (LF-middle with the Monte
Carlo barostat gives the dipeptide box 0.9993 ± 0.0014 g/mL, OpenMM's
LangevinMiddle integrator with its barostat and the same reaction field
0.9981 ± 0.0006 g/mL.) The last one runs the GOTW recipe as its GROMACS
parameter files state it, on CPU threads or on one GPU (`--backend vulkan`):

```console
glysys-md run --input prepared --output replica-01 --backend cpu --threads 8 \
  --gromacs-mdp minimisation.mdp --gromacs-mdp equilibration_nvt.mdp \
  --gromacs-mdp equilibration_npt.mdp --gromacs-mdp production.mdp \
  --trajectory dcd --trajectory-atoms solute
```

Each dynamics file becomes one stage of the protocol (`pcoupl = no` is a
constant-volume stage); a minimisation file sets the minimisation budget.
`--replicas N` runs N copies with consecutive seeds in one process, each in
its own `replica-NNN` directory (resumable alone, or all together with
`resume --replicas N`). On the GPU the replicas of an explicit-solvent
protocol run batched in one evaluator, every kernel launch covering all of
them (`docs/batched-replicas.md`); a replica is bitwise the same as the run
`--seed` would give it alone with the same `--explicit-gpu-pair-splits`
(while the GPU driver compiles both runs' kernels to the same code), and a
replica that fails stops alone.
`--trajectory dcd` writes `trajectory.dcd`, `trajectory.pdb` and `frames.jsonl`
(energies, temperature, pressure, density and box per frame) instead of JSON
text frames, and `--trajectory-atoms solute` keeps the solute only and writes
its dry Amber and GROMACS files to `solute/`.

PME matches OpenMM's Reference platform on a 7,714-atom glycan box (Ewald
energy to 4e-8 kcal/mol, forces to 1e-11 of their RMS;
[`benchmarks/results/pme-20261008.json`](benchmarks/results/pme-20261008.json)).
Started from GROMACS' own minimised coordinates, the temperature under
Nose–Hoover coupling follows GROMACS' within the spread of random velocities,
and the density under Parrinello–Rahman coupling agrees to 0.05%.
On the GPU the same recipe runs resident on the device (PME mesh, coupling,
constraints and the box), and follows the CPU integrator step for step on the
same mesh: pressure, box and thermostat variables agree to 4-6 digits over 200
steps, and the density of the four test boxes over 2 ns is within 0.001 g/mL
of GROMACS'. Both engines use the mesh the protocol asks for (any size whose
prime factors are 2, 3, 5 and 7, the sizes GROMACS and OpenMM choose from), so
a GPU run and a CPU run evaluate the same mesh.

Throughput of one simulation of a 7,700 to 8,900-atom glycan box with the GOTW
recipe (2 fs, October 2026; GROMACS 2025.4 on the same nodes):

| | NVIDIA A100 | NVIDIA L4 | 48 CPU cores |
|---|---|---|---|
| GlySys | 647 ns/day | 845 ns/day | about 60 ns/day per 8-thread process |
| GROMACS, the recipe (Nose–Hoover keeps its update on the CPU) | 1,341 ns/day | 1,412 ns/day | 900 to 1,100 ns/day |
| GROMACS, v-rescale and C-rescale, whole step on the GPU | 1,750 ns/day | 1,827 ns/day | |

GlySys on a GPU is ten times its own CPU speed per simulation and about half
of GROMACS on the same card. The tiled pair kernel evaluates every pair from
both blocks and lists about five times the atoms that lie inside the cutoff;
evaluating each pair once was tried and was slower on a GB10, where adding up
the second atom's force cost more than the halved arithmetic saved. The kernel
now spreads the tiles of a small system's blocks over several workgroups,
6-14% less pair-kernel time at 7,700 to 16,000 atoms (device time on a GB10,
November 2026; the step of the 7,714-atom box fell from 217 to 207 µs). The
pair list is rebuilt whenever an atom has moved half the skin (every six steps
here, where GROMACS rebuilds every 80 with a buffer and pruning that tolerate
rare missed pairs); skins from 1.25 to 2 Å cost the same. The device mesh is
now the protocol's (35 x 45 x 35 for this box rather than 64 x 64 x 64): 38%
less PME time at 95,000 atoms, but 3% more for this box and 23% more at 24,000
atoms, where each of the seven mesh kernels is bound by its latency and stage
count rather than its points. About 19 kernel launches per step take a quarter
of the step at this size, and several simulations in one process share the
device queue and run one after another; `--replicas` therefore batches the
replicas of a box into every kernel launch. Device time per replica-step on
a GB10 (GPU timestamps, November 2026; the GPU was shared with other jobs
throughout, so these are per-stage minima over 2,000 steps, rebuilds
amortised, not wall-clock rates): the 7,714-atom box takes 205 µs alone, 141,
114, 102 and 93 µs per replica in batches of 2, 4, 8 and 16 (2.2 times the
throughput at 16, about 1,870 ns/day of device time per GPU); the
16,273-atom box 293 µs alone and 192-200 µs at 8-16 (1.5 times). Beyond that
the pair kernel, which evaluates every pair from both of its blocks and is
then bound by arithmetic, sets the step (58 of the 93 µs of the glycan box at
16; 121-126 µs of the 16,000-atom box), and the PME spread's atomics stay at
about 10 µs per replica. Larger batches could not be timed reliably on the
shared GPU (their kernels outlast the other jobs' time slices). On CPU
clusters GlySys is not yet a replacement for GROMACS. The Slurm adapter is in
`GlycoShape-Cookbook/API/GOTW_Scripts`.

The output bundle contains:

- `system.prmtop` and `system.inpcrd` for Amber and OpenMM's Amber readers;
  TIP3P waters are written as tleap writes them (O-H, O-H and H-H bonds, no
  H-O-H angle), so Amber's SHAKE and OpenMM's `rigidWater` or `HBonds` keep
  them rigid; ff19SB's CMAP terms and four-site water's extra points as tleap
  writes them (see below)
- `system.top` and `system.gro` for GROMACS (waters as SETTLE; extra points as
  `virtual_sites3`, CMAP as `cmaptypes`/`cmap`)
- `system.snapshot.json` for lossless native GlySys execution
- `manifest.json` with options, provenance, detected glycans, system counts,
  charge, box dimensions, the closest contacts and density of the box, and
  warnings

`resolve-mdp` records the supported GOTW settings of one parameter file
without changing units; settings that would change the model (a force switch,
another thermostat) are refused rather than mapped.
`verify-gromacs` is a strict, read-only cross-check: it compares the emitted
`.gro` coordinates/box and `.top` atom order, interactions, exclusions,
1–4 pairs, and SETTLE declarations with the lossless snapshot before a native
run. It does not attempt to reconstruct chemistry from a text topology.

## Protein force fields and water models

`prepare --protein-ff ff14sb|ff19sb` and `--water tip3p|opc|opc3|spce|tip4pew`
(config keys `protein_force_field`, `water_model`) choose the protein force
field and the water model; ff14SB and TIP3P are the defaults, and without the
options every file is byte for byte what it was. Each choice loads the files
of the matching AmberTools leaprc:

| option | leaprc | files | notes |
|---|---|---|---|
| `--protein-ff ff14sb` (default) | `leaprc.protein.ff14SB` | parm10.dat, frcmod.ff14SB, amino12.lib | |
| `--protein-ff ff19sb` | `leaprc.protein.ff19SB` | parm19.dat, frcmod.ff19SB, amino19.lib | residue-specific CMAP; termini as ff14SB; OPC recommended |
| `--water tip3p` (default) | `leaprc.water.tip3p` | frcmod.tip3p, frcmod.ionsjc_tip3p, frcmod.ions234lm_126_tip3p, tip3pbox.off | Joung-Cheatham Na+/Cl-, Li/Merz 12-6 CM for 2+ |
| `--water opc` | `leaprc.water.opc` | frcmod.opc, frcmod.ionslm_126_opc, opcbox.off | four sites; Li/Merz 12-6 for OPC (HFE set for 1+, CM for 2+) |
| `--water opc3` | `leaprc.water.opc3` | frcmod.opc3, frcmod.ionslm_126_opc3, opc3box.off | Li/Merz 12-6 for OPC3 |
| `--water spce` | `leaprc.water.spce` | frcmod.spce, frcmod.ionsjc_spce, frcmod.ions234lm_126_spce, spcebox.off | Joung-Cheatham, Li/Merz 12-6 for SPC/E |
| `--water tip4pew` | `leaprc.water.tip4pew` | frcmod.tip4pew, frcmod.ionsjc_tip4pew, frcmod.ions234lm_126_tip4pew, tip4pewbox.off | four sites; Joung-Cheatham, Li/Merz 12-6 for TIP4P-Ew |

GLYCAM06j-1 and OL15/OL3 stay as they are. The parameter files are applied in
the order tleap applies them when the protein, nucleic-acid, GLYCAM and water
leaprc files are sourced in that order, a later file replacing what an
earlier one defines. With ff19SB this order matters: `parm10.dat` (loaded by
`leaprc.DNA.OL15` and `leaprc.RNA.OL3`) and `GLYCAM_06j.dat` redefine the
Lennard-Jones parameters ff19SB gives its sulfur atoms (S, SH, HS: tleap gives
Cys and Met 2.0 Å/0.25 instead of ff19SB's 1.9825 Å/0.2824 once GLYCAM is
sourced, and SH/HS too with OL15/OL3). GlySys therefore applies, for ff19SB,
the nucleic-acid files only to a system that holds nucleic acids and the GLYCAM
files only to one that holds GLYCAM residues, as a tleap user sources them, and
gets tleap's result either way. (With ff14SB none of these files redefines a
parameter ff14SB uses; every file is applied, as before.) GLYCAM's HYP replaces
the protein library's, as in tleap, where GLYCAM is loaded.

ff19SB's CMAP is assigned as tleap assigns it: a residue whose name is in one
of the 16 residue lists of `frcmod.ff19SB` gets the grid of that list on
C(previous)-N-CA-C-N(next) when it has both neighbours, so termini and residues
at chain breaks get none. GLYCAM's glycosylated residues NLN, OLS, OLT and OLP
and the C-mannosylated tryptophan TRC are in no list, and tleap gives them no CMAP (their CA keeps GLYCAM's ff14SB
type CX); GlySys does the same. The residues on either side of a glycosylated
residue keep theirs.

Waters are cut from the model's own equilibrated Amber box (216 waters; OPC
18.86 x 18.48 x 19.01 Å at 0.975 g/mL, OPC3 0.995 g/mL, TIP4P-Ew 0.963 g/mL;
`spcebox.off` holds the coordinates of `tip3pbox.off`) by the procedure above,
with clash limits under the closest pairs of each box. They are written as
tleap writes them: the box's charges and types, O-H, O-H and H-H bonds and no
angle, and for OPC and TIP4P-Ew the extra point EPW (type EP, no element, no
mass, the negative charge), bonded to the oxygen and placed from O, H1 and H2
with the weights OpenMM derives from the O-EP, O-H and H-H bond lengths. In
`system.prmtop` that gives tleap's `NUMEXTRA` and the CMAP sections
(`CMAP_COUNT`, `CMAP_RESOLUTION`, `CMAP_PARAMETER_nn`, `CMAP_INDEX`); in
`system.top` SETTLE at the model's distances, `virtual_sites3` (function 1)
and the exclusions of all four sites. GROMACS finds a CMAP grid by the atom
types of its five atoms, and ff19SB's grids are residue-specific on the same
types (C-N-XC-C-N), so the CA of each residue with a CMAP term gets an atom
type of its own (`XC_ALA`, same Lennard-Jones parameters) and `cmaptypes` one
entry per residue type; any GROMACS with CMAP reads this (GROMACS 2026's own
`amber19sb.ff` writes residue-qualified types, `XC-ALA`, which only 2026 and
later read). The snapshot keeps the CMAP terms, grids and virtual sites and is
written as version 2 when it holds them, so that earlier builds refuse it
rather than read it without them; `manifest.json` records both options and the
force-field versions. `--ecc` is refused with another water than TIP3P
(prosECCo75 is defined with TIP3P).

`glysys-energy` evaluates CMAP terms (component `cmap`) and virtual sites (each
evaluation places the extra points from their atoms and hands their force to
them), with and without periodic boundaries, so GlySys can check and minimise
such systems on the CPU (`cargo run --release -p glysys-dynamics --example
minimise_export -- system.snapshot.json 300 minimised.json`: L-BFGS on the
PME reference path; on 1CRN in ff19SB + OPC, 300 iterations take the energy
from -20,802 to -36,228 kcal/mol, where OpenMM's energy of the prmtop differs
by 9e-5 kcal/mol). GlySys' own dynamics engine does not integrate them
yet: `glysys-md`, the Python `Simulation` and every `SimulationSession` refuse a
system with CMAP terms, extra points or water of another model than TIP3P
("... prepared for export; run it in OpenMM, Amber or GROMACS") instead of
running it without those terms.

Checked against AmberTools 24.8 (November 2026; scripts and records in the
paper notes, `ff19sb.md`). tleap read GlySys' own solvated `system.pdb` (water,
ions and extra points included) with the leaprc files above, for 52 systems
(12 proteins, 15 glycoproteins, 10 lectin-glycan complexes, 5 nucleic acids of
which 2 with protein, 10 glycans; 8 Å padding, 0.15 M NaCl) in each of ff19SB +
OPC, ff19SB + OPC3, ff14SB + OPC and ff14SB + TIP3P, and 13 of them in ff14SB +
SPC/E and ff19SB + TIP4P-Ew. In all 234 systems (10.0 million atoms) every
charge, atom type, Lennard-Jones parameter and mass equals tleap's, and so does
every bond, angle, torsion and CMAP term with its parameters (14,032 CMAP terms
on 505 grids for ff19SB + OPC; 617,276 extra points). In OpenMM 8.6.1
(Reference, PME, the GlySys coordinates) the two prmtops give the same bond,
1-4 and nonbonded energies to 4e-7 kcal/mol and the same CMAP energy to the
last bit; angles differ by up to 0.008 kcal/mol and proper torsions by up to
0.002 kcal/mol (tleap writes degrees through a rounded radian constant). These
234 systems were built before GlySys chose impropers as tleap does; they then
differed in the order of the outer atoms of most impropers (energy up to
18 kcal/mol) and in one improper of an N-sulfated glucosamine written twice.
GlySys now takes tleap's parameter line and atom order for every improper
(below), and the nucleic-acid and glycoprotein systems rechecked in ff19SB +
OPC and ff14SB + TIP3P (1AAY, 1BNA, 1RNA, 5DZX, 7PYH) have every term and
parameter equal to tleap's, no improper in another order and improper energies
within 6.2e-5 kcal/mol. sander reads the ff19SB + OPC prmtop and gives
OpenMM's CMAP energy (1CRN: 33.7313 kcal/mol).

GROMACS 2025.4 and 2026.0 read `system.top` unchanged and give, at the
inpcrd's coordinates (`mdrun -rerun`), OpenMM's energies of `system.prmtop`
term by term: CMAP to 4e-5 kcal/mol, bonds, angles and torsions to 1.1e-3,
1-4 terms to 1e-2 and Lennard-Jones to 3e-2 kcal/mol (1CRN, 1UBQ, 7PYH, 2BS5,
1AAY in ff19SB + OPC, OPC3, TIP4P-Ew, ff14SB + OPC, SPC/E); electrostatics
differ by 6e-6 to 6e-5 of their value, as they do for ff14SB + TIP3P controls
(1.3e-5, 3.5e-5: mixed-precision GROMACS PME against OpenMM's
double-precision reference).
GlySys' CPU evaluator gives OpenMM's energy of 1CRN in ff19SB + OPC to 1.3e-4
kcal/mol (CMAP 9e-14) and its forces to 2e-8 of their RMS. A 200 ps NPT run in
OpenMM (LangevinMiddle 300 K, Monte Carlo barostat, 2 fs, rigid water, PME) of
the 7PYH glycoprotein prepared with ff19SB + OPC (47,440 atoms) holds
300.7 ± 1.6 K at 1.0347 g/mL with every water at OPC's geometry (to 2e-13 Å);
a box of 1,384 OPC waters around the dipeptide (no salt, 400 ps) settles at
0.9991 ± 0.0063 g/mL (water at 300 K: 0.9965), 1,435 OPC3 waters at
0.9974 ± 0.0071 g/mL.

## Hydrogen mass repartitioning and 4 fs steps

`prepare --hmr` gives every hydrogen three times the hydrogen mass of the
force fields (3.024 Da) and takes the difference from the heavy atom it is
bonded to, as ParmEd's `HMassRepartition` and OpenMM's `hydrogenMass` do: the
mass of every molecule, and the density, are unchanged, and the bonds to
hydrogen, constrained, no longer limit the time step to 2 fs. `--hmr FACTOR`
sets another multiple of 1.008 Da (config key `mass_repartition_factor`);
a heavy atom that would end up lighter than its hydrogens is refused, as
GROMACS refuses it (a methyl carbon keeps 5.96 Da at factor 3). Water is left
alone; `--hmr-water` (`mass_repartition_water`) repartitions it too, which is
what GROMACS' `mass-repartition-factor` does. The masses are written to the
MASS section of `system.prmtop`, the `[ atoms ]` of `system.top` and the
snapshot, and `manifest.json` records the options and a `mass_repartition`
entry (factor, hydrogen mass, hydrogens, lightest heavy atom). Without
`--hmr` every output is byte for byte what it was.

A box prepared without it can be run with repartitioned masses:
`glysys-md run --hmr --timestep-fs 4`, `massRepartitionFactor` (and
`massRepartitionWater`) in a protocol, or `mass-repartition-factor` in a
GROMACS parameter file, which `resolve-mdp` maps with water included, as
GROMACS applies it. `glysys-md run --hmr` takes the water too when the
protocol is the leap-frog Nose–Hoover recipe above 2 fs (GROMACS' rule, see
below why) and leaves it alone otherwise (ParmEd's rule, which `prepare
--hmr` keeps for the files other engines read); `--hmr-water true|false`
decides it either way. The session applies the protocol's repartitioning to
its system before it builds an integrator, on the CPU and the GPU and again
when it resumes from the checkpoint, so constraints, kinetic energy, the
checkpoint and the dry solute files of `--trajectory-atoms solute` all carry
the masses of the run; the integrators refuse a system whose masses differ
from the protocol's. The masses depend on the factor alone: repartitioning a
repartitioned box again changes nothing, and factor 1 restores the standard
masses.

An explicit-solvent protocol may now ask for up to 4 fs. The engine takes it
for a box whose bonds to hydrogen are constrained (`constraints = settle`)
and whose hydrogens outside rigid water all carry at least 3.024 Da, and
refuses it otherwise; implicit solvent stays at 2 fs. Nothing else is tied to
2 fs: the pair lists are rebuilt when an atom has moved half the skin, the
Nose–Hoover and Parrinello–Rahman intervals follow from the coupling times
and the step as GROMACS chooses them when `nsttcouple` and `nstpcouple` are
not set (25 and 10 steps at 2 fs, 10 and 5 at 4 fs, for τ_T = 1 ps and
τ_p = 5 ps), and the Monte Carlo barostat tries a volume every
`barostatInterval` steps, as OpenMM's does.

Measured in November 2026 on a shared DGX Spark (GB10 GPU, 20 Arm cores, other
users' jobs running), with the G16774YZ N-glycan of the GOTW example (18
residues, four GLYCAM-Web conformers in boxes of 16,216 to 18,149 atoms),
1CRN in 12,140 atoms and the dipeptide in 2,238 atoms:

- Masses. ParmEd 4.3.1's `HMassRepartition 3.024` (and with `dowater`) on
  the prmtop prepared without `--hmr` gives the masses GlySys writes with
  `--hmr` (and `--hmr --hmr-water`) to the prmtop, the GROMACS topology and
  the snapshot, to 0 Da, for the glycan box (224 hydrogens; 10,730 with
  water) and 1CRN (315; 7,967); so does OpenMM 8.6.1's
  `hydrogenMass = 3.024 amu` with rigid water. Only the MASS section of the
  prmtop changes, and the total mass does not.
- GOTW recipe on the GPU (four conformers, 50 ps NVT and 200 ps NPT, then
  1 ns NPT): 300.06 K and 1.0081 g/mL at 2 fs, 299.97 K and 1.0092 g/mL at
  4 fs with `--hmr`. Every conformer is denser at 4 fs, by 0.0009 to
  0.0014 g/mL, and its potential energy is 50 to 55 kcal/mol lower. The
  leap-frog Nose–Hoover thermostat holds the kinetic energy of half-step
  velocities at the target, and at 4 fs that energy overstates the
  librations of water whose hydrogens keep 1.008 Da: at constant volume the
  water translates at 298.1 K and rotates at 301.8 K (2 fs: 299.6 K and
  300.3 K). With the water repartitioned too, as GROMACS does, the two are
  299.5 K and 300.5 K and a 515 ps NPT run has the 2 fs density
  (1.0087 g/mL on the conformer whose 2 fs density is 1.0087). Hence the
  water rule of `glysys-md run --hmr` above; `glysys-md` notes a leap-frog
  run above 2 fs that keeps 1.008 Da water hydrogens (a box prepared with
  `--hmr`, or `--hmr-water false`). OpenMM's LangevinMiddle integrator with
  its Monte Carlo barostat on the same box gives 1.0084 g/mL at 2 fs and
  1.0089 g/mL at 4 fs with its own repartitioning.
- The glycan's 29 glycosidic torsions over the four 1 ns runs of each step:
  Jensen–Shannon divergence between 2 fs and 4 fs 0.024 on average (largest
  0.124), against 0.078 and 0.085 between two halves of the runs of one
  step; one torsion differs by more than both halves do. One of the eight
  runs (4 fs) left the chair of one GlcNAc in its first picosecond and
  stayed out for the run; in that picosecond the Nose–Hoover start from the
  minimised box overshoots to 556-563 K (at 0.45 ps, in nine restarts of
  that box at 2 and 4 fs, one of which, at 2 fs with repartitioned
  masses, left a chair for 1 ps).
- LF-middle Langevin (1CRN, GPU, reaction field, 200 ps NVT): 300.5 K and
  301.1 K, potential energy -36,579.5 and -36,577.0 kcal/mol (block errors
  11 and 12). BAOAB (GOTW example box, 8,097 atoms, reaction field, 20 ps
  after 10 ps, seed 1) reports 299.8 K on the CPU and 299.0 K on the GPU
  at 2 fs, 299.9 K and 299.3 K at 4 fs with `--hmr`; the temperature of its
  stored, end-of-step velocities is lower by the (omega dt/2)^2 of each mode,
  2.0 K at 2 fs and 7.5-7.6 K at 4 fs. (Before the BAOAB fix of this release
  its constrained solute ran cold at either step.)
- Energy in NVE (100 ps at 2 fs, the dipeptide in 2,394 atoms, 9 Å cutoff,
  drift of potential plus kinetic energy from a linear fit, per ns and degree
  of freedom): velocity Verlet with reaction field +0.015 kT, OpenMM from the
  same state +0.012 (Reference) and +0.017 (CPU), the effect of the
  unswitched cutoff in either engine; the leap-frog integrator with PME
  +0.0001 kT with one centre-of-mass group and -0.001 kT without removal
  (OpenMM +0.00004). The GOTW recipe removes the centre-of-mass motion of the
  water and of the solute separately every 100 steps, and in NVE each removal
  takes the solute's centre-of-mass kinetic energy out: -1.54 kT on this box,
  half as much per nanosecond at 4 fs, where the same 100 steps take twice as
  long. On the GPU (glycan box, 16,273 atoms, PME, 100 ps) the recipe loses
  0.196 kT and one group gains 0.0078 kT, the cost of single-precision
  integration: OpenMM on that box gains 0.030 kT in single and 0.0005 kT in
  mixed precision.
- Throughput: 4 fs with `--hmr` against 2 fs, the two alternated with
  `glysys-md benchmark` while other users' jobs kept the machine and the GPU
  busy (GPU 88-95% before each window, so absolute rates are not given):
  1.91 times the 2 fs rate for the GOTW recipe on the glycan box (16,273
  atoms) on the GPU and 1.92 on 8 CPU threads, 1.79 and 1.76 for 1CRN with
  LF-middle and reaction field. On the GPU the pair list is rebuilt every 3.7
  steps at 4 fs and every 6.6 to 7.0 steps at 2 fs; skins of 1 to 3 Å (every
  2.3 to 8.7 steps) gave no gain.

## 1CRN dynamics qualification

Latest diagnostic screen (2026-10-06): Intel i7-12700H with an RTX 3060 Laptop
GPU on Windows 11, OpenMM 8.6.1 in mixed precision, the prepared systems and
2 fs LF-middle protocols described below, and one paired 8-second window per
engine after minimization and warmup (ns/day):

| Model | GlySys Vulkan | OpenMM CUDA | OpenMM OpenCL | GlySys CPU | OpenMM CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explicit TIP3P, reaction field | 555 | 541 | 386 | 11.0 / 32.7 / 32.8 / 34.2 (1 / 6 / 14 / 20 threads) | 8.0 / 17.3 / 28.9 / 31.6 |
| Implicit OBC2 | 1834 | 1499 | 1194 | 43.5 / 130.9 / 134.4 (1 / 6 / 14 threads) | 29.6 / 101.9 / 83.6 |

Accuracy on the same machine, against OpenMM with unchanged margins (3 K and
0.005 kcal/mol/atom): end-of-run forces from every engine match OpenMM
Reference (normalized RMS 4.7e-6 explicit CPU, 5.3e-5 explicit Vulkan, 7.3e-6
implicit CPU, 1.4e-5 implicit Vulkan). Two explicit Vulkan 0.308 ns replicas
pass every trajectory check (0.17 K, 0.00019 kcal/mol/atom). A 1 ns explicit CPU
run (0.06 K, 0.00044 kcal/mol/atom) and a 2 ns implicit CPU run (0.13 K, 0.0018)
pass mean equivalence with 20 ps blocks; at the predeclared 10 ps blocks the
explicit run's energy correlation is 0.304 (rule ≤ 0.3) and the implicit run's
single-run stationarity intervals, like OpenMM's own, exceed the margin. Three
2 ns implicit Vulkan replicas differ from OpenMM by 0.00185 kcal/mol/atom, less
than two independent OpenMM replica sets differ from each other (0.00256). See
[`performance-progress.md`](benchmarks/dynamics/performance-progress.md). These
short screens are not the qualification matrix below, which pins OpenMM 8.1.1,
runs on an RX 7800 XT, and uses repeated order-alternated windows. Older short
benchmarks used different measurement boundaries and 0.5 fs protocols, so they
are not carried forward as current throughput claims.

The new qualification uses the prepared 12,132-atom explicit TIP3P system
(12 Å padding, 0.15 M salt, periodic reaction field, 9 Å cutoff) and the
642-atom implicit OBC2 system. Both use NVT, 2 fs, hydrogen constraints,
300 K, 1/ps friction, 8 ps equilibration, and 0.3 ns production. OpenMM 8.1.1
is the pinned development/reference dependency; GlySys runtime remains Rust
and wgpu. Primary targets are Vulkan for GlySys GPU and OpenCL mixed precision
for OpenMM GPU, plus CPU at 1, 6, and 12 threads.

| Model | GlySys CPU ns/day (1 / 6 / 12 threads) | GlySys Vulkan ns/day | OpenMM CPU ns/day (1 / 6 / 12 threads) | OpenMM OpenCL ns/day | Median ratio gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explicit TIP3P, reaction field | pending qualification | 219.77 (3×5 s diagnostic) | pending qualification | 600.53 (3×5 s diagnostic) | 36.6% diagnostic; not passed |
| Implicit OBC2 | pending qualification | pending qualification | pending qualification | pending qualification | not passed |

The 2026-09-25 explicit screen used the then opt-in cooperative kernel, fixed
640-entry neighbor rows, 2 fs LF-middle NVT, 2,000 warmup steps, and three
synchronized 5-second windows. Its median was 219.77 ns/day on the RX 7800 XT
Vulkan backend; the paired OpenMM 8.1.1 OpenCL mixed-precision median was
600.53 ns/day (36.6%).
An earlier fixed-row screen measured 247.28 versus 663.20 ns/day; these short
screens vary with run conditions and are diagnostics, not the full matrix.

A separate 0.308 ns explicit GPU trajectory completed all 154,000 steps with
no CPU fallback. Including initialization and scheduled output, its measured
rate was 198.82 ns/day. Static energy/force checks passed, but the predeclared
production comparison did not: mean temperature differed by 3.86 K (3 K
margin), and mean potential energy differed by 0.00891 kcal/mol/atom (0.005
margin). This implementation therefore remains experimental for dynamics; the
trajectory result is not described as OpenMM-equivalent. Raw data and the
failed comparison are preserved under
`D:\GlySys-performance-20260925\phase-e-explicit-fixed640-scalar-rerun`.

Do not treat “pending” as zero or as an extrapolated result. The runner
alternates engine order, starts repeats from the same step-zero
coordinates/velocities, excludes setup and warmup from its timed window,
records actual completed steps, and preserves raw JSON/logs plus binary,
source-diff, protocol, and input hashes.
See the qualification protocols and
[`benchmark_1crn_matrix.py`](benchmarks/dynamics/benchmark_1crn_matrix.py),
[`openmm_1crn_dynamics.py`](benchmarks/openmm_1crn_dynamics.py), and
[`validate_1crn_dynamics.py`](benchmarks/validate_1crn_dynamics.py).

Configuration can be saved as TOML or JSON and supplied with `--config`:

```toml
padding_angstrom = 12.0
salt_molar = 0.15
seed = 7
model = 1
add_water = true
add_ions = true

[protonation.residues]
"A:42" = "HID"
```

## Structure repair (`fix`)

`glysysbuilder fix` (and `StructureFixer` in the library) repairs a PDB model
without parameterizing it, so ligands, metals and unusual chemistry are kept
instead of rejected:

- selects one model and one alternate location per residue, including
  microheterogeneous sites (two residue types at one position);
- replaces modified residues by their standard parent (`MSE` → `MET`,
  `SEP` → `SER`, `PTR` → `TYR`, …) using MODRES records, PDBFixer's
  substitution table and the Chemical Component Dictionary; hydroxyproline and
  GLYCAM glycosylated residues are kept;
- models residues that are absent from the coordinates, taking their exact
  numbering from `REMARK 465` when present and otherwise aligning `SEQRES` as
  PDBFixer does; internal gaps are closed by cyclic coordinate descent, and
  numbering gaps without a physical chain break are left alone. Terminal
  segments are left out by default (`--missing-residues internal`, as
  `prepare --fix` always did): grown by beam search they are an extended
  strand pointing away from the protein, which carries no structural
  information (5OWU: 973 N-terminal residues reaching 3,416 Å).
  `--missing-residues all` models them too (PDBFixer's behaviour) and warns
  about each modelled terminal segment longer than 20 residues; `none` models
  nothing;
- removes a chain-end residue deposited with fewer than three heavy atoms
  (it cannot be placed), rebuilds a side-chain atom deposited on top of
  another atom, and keeps one copy of a group whose alternate locations were
  deposited as two residues;
- rebuilds missing heavy atoms from each atom's local template geometry and
  relieves the resulting clashes by a torsion scan and restrained L-BFGS
  minimization in which only new atoms move;
- assigns protonation states for a pH (default 7): disulfides, metal-bound
  cysteine thiolates, histidine tautomers from hydrogen bonds and metal
  coordination, and N-/O-glycosylated residues;
- completes a carbohydrate missing exocyclic atoms when its ring is complete
  (from the CCD definition's geometry; undone if a rebuilt atom would land on
  another residue);
- adds hydrogens to proteins, DNA/RNA (Amber OL15/OL3 templates), glycans
  (GLYCAM06j-1 names), waters (oriented to hydrogen bond) and ligands, then
  relaxes hydrogens that touch other atoms.

The repair gives the same coordinates on every run. Metal coordination
recorded as LINK/CONECT is written back (it documents the site) but never
used as a chemical bond.

Ligand chemistry comes from the wwPDB Chemical Component Dictionary (CCD). The
CLI downloads the definitions it needs from the RCSB (only component codes are
sent) and caches them in `~/.cache/glysys/ccd`; `--offline` and `--ccd FILE`
use local definitions only. Library callers pass definitions through
`ComponentLibrary::add_cif`, and `StructureFixer::component_requests` lists the
codes a structure needs. Output uses wwPDB names by default; `--naming amber`
writes Amber/GLYCAM residue names (`HID`, `CYX`, `NLN`, `4YB`). Every change is
listed in the JSON report.

[`benchmarks/fixer`](benchmarks/fixer) compares `fix` with OpenMM PDBFixer on 30
PDB entries covering alternate locations, NMR models, modified residues,
ligands, metals, nucleic acids, glycoproteins and a 58,000-atom assembly. On
330 entries (November 2026, on a shared machine) GlySys repaired 330 and
PDBFixer 323, in a median 2.3 s against 14.9 s; their clashscores are about the
same once both outputs' X-H bonds have their nuclear length (medians 10.6 and
11.3; PDBFixer writes them 1.19 Å long).

## Carbohydrates are read from their atoms

A carbohydrate residue is identified from its coordinates, not its name. Its
heavy-atom graph and the configuration of every stereocentre select the GLYCAM
residue, the bonds it makes to other residues select the linkage form, and its
atoms are renamed to GLYCAM's. Atoms that are not part of the GLYCAM residue
become the GLYCAM residue for an aglycone (`ROH`, `OME`) or an O-substituent
(`SO3`, `MEX`, `ACX`), and the oxygen a substituent replaces the hydrogen of
takes GLYCAM's charge correction (+0.031 for SO3, -0.039 for MEX, +0.008 for
ACX), so every system sums to an integer charge. wwPDB (CCD), GLYCAM and
CHARMM names all work, and a name that contradicts the coordinates loses.

The residue name decides only what the coordinates cannot: the anomer of a
reducing end deposited without its O1 (the oxygen is rebuilt as `ROH`) and a
centre too distorted to read. Forms with the same atoms and configuration
(protonation states, duplicate library entries) are chosen by the input's
hydrogens, else the pH 7 ionization.

The templates are GLYCAM06j-1 (AmberTools) plus the residues GLYCAM-Web adds
(`GLYCAM_06k_gmml2.lib`: galactofuranose, KDN, Kdo, ...), restricted to those
GLYCAM_06j.dat parameterizes completely. Where GLYCAM's library coordinates
contradict a residue's name (its galactofuranoses are built with C5 inverted,
L-altro), a structure that follows the library is parameterized and reported
(`glycan_stereochemistry`). On the 2,542 reference lectin-glycan sites of
SugarGLIDER, 91.8% prepare with GLYCAM alone (48.0% with 0.1.2) and 99.3% with
`--fix` and the generic force field below. These are sites (SugarGLIDER's
prepared site files), not entries: of the 949 deposited entries those sites
come from, `prepare --fix` prepares 801 whole (84.4%; 609 before this
release's preparation fixes).

A contact is a bond only where chemistry allows it: LINK and CONECT records
between residues are bonds (except metal coordination), and a contact found
from distances alone is a bond only at a sugar's anomeric carbon (to a
glycosylation site or a non-polymer residue that no record already bonds it
to) or at an oxygen GLYCAM can link or substitute. Every other contact is a
clash, reported (`contact_not_bonded`) and never bonded. A glycosidic atom
deposited twice (as the sugar's O1 and the partner's oxygen) keeps one copy
(`duplicate_atom_removed`), a stretched glycosidic bond with no record is read
as the bond it is (`stretched_glycosidic_bond`), and a residue that lacks an
atom of its CCD definition is completed (with `--fix`) or refused, never read
as another sugar. Chemistry built as deposited but unusual (an alpha
N-glycosidic bond, an alpha GlcNAc in an N-glycan, an O-glycan root of the
other anomer, an L-sugar under a D name) is reported
(`unusual_glycan_chemistry`).

## C-mannosylated tryptophan

A tryptophan whose CD1 is bonded to C1 of an alpha-D-mannopyranose (a LINK
or CONECT record, a `_struct_conn` row, or a contact within 1.75 Å) is
prepared as the lab's `TRC` and `ChA` (`data/amber/lib/cman_trp.lib`,
`parm/frcmod.cman_trp`, [`PROVENANCE.md`](data/amber/PROVENANCE.md)). `TRC` is
ff14SB's tryptophan without HD1 (CD1 type `CW`, charge -0.2062 in all), `ChA`
is GLYCAM's `0MA` with the charge of C1 0.4452 instead of 0.4330 (+0.2062),
so the pair is neutral and the system keeps an integral charge. The sugar is
read from its atoms like every carbohydrate: its configuration at C1 comes
from the coordinates, whatever the deposited name (`MAN` or `BMA`) and
whatever the ring does (the deposits hold mostly the 1C4 chair, also 4C1, half
chairs and skew boats, which GlySys keeps as deposited). A sugar read as beta-D-mannose
(GLYCAM `0MB`), as another sugar, or carrying another residue is refused with
what its atoms say, not built as alpha-D-mannose, and so is a C-mannosylated
tryptophan at a chain end (the library has no terminal `TRC`).

The library's frcmod is a dump of a prmtop and restates ff14SB and GLYCAM06j-1
terms; only the 21 lines that hold the bond `CW`-`Cg` as two bonded atoms are
loaded (one bond, 321.0 kcal/mol/Å² at 1.516 Å; five angles; fourteen torsions;
one improper), with the GLYCAM files, ff14SB and ff19SB alike. No other pair of
atom types has these terms, so no system without the link changes. The other
24 bonds, 42 angles, 64 torsions, 7 impropers, 20 masses and 20 Lennard-Jones
types equal the embedded ff14SB, ff19SB and GLYCAM06j-1 values (a test
compares them), except the torsion `O-C-CX-H1`, which the file gives as zeros
where ff14SB has 0.8, 0.0 and 0.08 kcal/mol, and six impropers with ff14SB's
parameters on a line with another atom order: loading them would change the
backbone and the improper order of every residue, so they are not loaded
(`PROVENANCE.md` lists them). With ff19SB, `TRC` keeps `CX` like GLYCAM's `NLN`
and is in no CMAP list, so tleap and GlySys give it no grid, and the residues
on either side keep theirs.

`fix` adds no HD1 and no O1, keeps the link (it infers it from the distance
when no record names it) and writes the pair as `TRP` and the deposited sugar,
or as `TRC` and `ChA` with `--naming amber`, which `prepare` reads back to the
same system. The wwPDB's `TRC` is tricarballylic acid, so a residue named `TRC`
is the amino acid only with a tryptophan's atoms; a ligand `TRC` is parameterized
as before. The manifest lists the glycan at its tryptophan (crabWURCS reads it
as a monosaccharide, `DManpa1-OH`, WURCS `a1122h-1a_1-5`, whose `-OH` ends
every reported glycan and does not describe the C-C bond) and records
`A/TRP/8 -> TRC; A/0MA/1008 -> ChA`; the manifest's carbohydrate force field
names the library and parameter files for such a system only. The pair is `ATOM`/`HETATM` records
named `TRC` and `ChA` in `system.pdb`, and residue names of the Amber and
GROMACS files.

Checked against AmberTools 24.8 (November 2026; `benchmarks/preparation/cman_parity.py`):
tleap read GlySys' own `system.pdb` for 17 systems of 85,270 atoms (a capped
and an uncapped peptide built with tleap, in ff14SB and ff19SB; a cut-out of
3T5O; 10 PDB entries with 1 to 12 sites each; 7R84 and 6OOL again in ff19SB)
with the library and the 21 lines loaded. Every charge, atom type and
Lennard-Jones parameter, every bond, angle, torsion and improper with its
parameters and atom order, and every CMAP term (2, 187 and 251 in the ff19SB
systems) equals tleap's; OpenMM's energies of the two prmtops at the same
coordinates differ by at most 8.0e-3 kcal/mol (the angle term, tleap's rounded
radian constant), 1-4 and nonbonded terms by 3e-11. With the whole frcmod
loaded in tleap instead, the three `H1-CX-C-O` torsions of the capped
peptide lose their 0.8 and 0.08 terms (0.63 kcal/mol at its geometry) and
four impropers of `TRC` change their atom order. The 44 PDB entries with a
tryptophan CD1 bonded to a C1 that the RCSB search finds (below; 277 sites,
239 deposited as `MAN` and 38 as `BMA`): `prepare --fix --no-water` prepares
31 (70.5%, 203 sites, every system with an integral charge) and refuses 13: 9
whose sugar the atoms read as beta-D-mannose (4 deposited as `BMA`, 5 as `MAN`;
the signed volume of C1 is negative, -0.3 to -3.1 Å^3, where it is +1.1 to
+2.9 for the alpha ones), 1 with the tryptophan at a chain end, and 3 for
chemistry that has nothing to do with the link (an incomplete NAG, a lone
amino acid, a sugar GLYCAM lacks). The 203 prepared rings, by their
Cremer-Pople angle: 174 1C4, 15 4C1 (3T5O, 4E0S, 6S0B, 8G04, 8U18), 10 half
chairs or envelopes and 4 boats or skew boats.
Dynamics (`benchmarks/preparation/cman_md_summary.py`, `openmm_cman.py`):
`glysys-md` ran PDB 7R85 (2 sites; ff14SB, TIP3P, 0.15 M NaCl, 21,616 atoms) for
100 ps on 6 CPU threads with the GOTW recipe at 2 fs (1,000 steepest-descent
steps, 20 ps NVT, 30 ps NPT, 50 ps production; Nose-Hoover and
Parrinello-Rahman). Over the second half of the three stages the temperature
averages 300.1, 300.0 and 299.9 K (SD 2.2, 2.1, 2.5 K), the density 1.007 g/mL
in production, and the potential energy holds (SD 139 kcal/mol over the
production stage). Of its two rings, one stays 1C4 (200 of 200 frames) and one,
deposited as a skew boat (Cremer-Pople theta 104 degrees in the first frame), goes to 1C4 within 2 ps
and stays (197 of 200 frames). A five-residue cut-out of 3T5O around a 4C1 sugar
(5,175 atoms, same protocol) holds 299.9, 300.1 and 299.4 K and keeps the ring
4C1 in 199 of 200 frames (theta 1 to 31 degrees). OpenMM 8.6.1 from the same
`system.prmtop` and `system.inpcrd` (Langevin middle, 300 K, 2 fs, PME, 20 ps,
CPU) holds 300.1 K, with the same ring in its skew boat (theta 88 to 112
degrees) where `glysys-md` relaxed it: the two engines minimize and start
differently (`glysys-md`'s first NVT frames are at 524, 189, 392 K), and 20 ps
is short for a ring flip. GROMACS 2025.4 `grompp` accepts `system.top` and
`system.gro` of both systems, and `glysys-md verify-gromacs` finds the
counts of tleap's prmtop (890 bonds, 1,608 angles, 3,906 dihedral terms, 2,347
1-4 pairs for 7R85).

## Generic force field for everything else (`prepare`)

Residues that no ff14SB, GLYCAM06j-1, OL15/OL3 or ion template covers — drug
ligands, cofactors, buffer molecules, modified residues kept as they are — are
parameterized with **OpenFF Sage 2.2.1** (SMIRNOFF: every bond, angle, torsion,
improper and van der Waals parameter is assigned by SMIRKS matching, including
MDL aromaticity) and **AM1-BCC** partial charges computed by GlySys's own AM1
implementation (MOPAC parameters) plus the original AM1-BCC bond charge
corrections. Sage is designed to be combined with Amber ff14SB, and its 1-4
scaling (0.5 / 0.8333) is Amber's.

Chemistry (bond orders, formal charges, hydrogens) comes from each residue's
Chemical Component Dictionary definition, fetched like `fix` does. Ligands
must carry their hydrogens: `prepare --fix` (or `BuildOptions::repair`) runs
the structure fixer first. Charges are computed at the deposited geometry
without optimization, and the CCD protonation state is used as-is.

Validation (`scripts/data`, 80 CCD components from the fixer benchmark; then
1,000 components of the PDB-wide sample, November 2026):

- Sage assignments are identical to the OpenFF Toolkit's `label_molecules` for
  every bond, angle, torsion, improper and vdW term (≈17,000 terms);
- AM1 heats of formation agree with AmberTools `sqm` to 0.06 kcal/mol
  (median), and AM1-BCC charges with `antechamber -c bcc` to 0.005 e RMS
  (median; 78/80 molecules within 0.05 e on every atom — nitrate and the flavin
  of FAD differ by AmberTools' resonance-form choices);
- OpenMM energies of GlySys prmtops equal OpenFF Interchange energies for the
  same charges within 0.003 kcal/mol;
- of 1,000 components, GlySys parameterizes 996 (the other four OpenFF refuses
  as well, or Sage has no bond parameter for: NO and MTN radicals, O2, CO);
  every bond, angle, torsion, improper and vdW term of the 996 equals
  `label_molecules`'; AM1-BCC against `antechamber` per-molecule RMS median
  0.0060 e, every atom within 0.05 e in 873.

Every atom takes its element's standard atomic weight (`src/elements.rs`,
IUPAC; Amber-typed atoms keep the parameter files' masses, which agree to
0.031%), and `prepare` refuses a system with an atom that does not (fluorine,
bromine and iodine in small molecules had mass 0 before; massless extra points
of four-site water excepted).

Not covered: ligands containing metals (heme and other organometallics),
ligands covalently bonded to the protein or to a glycan, and ligands whose
deposited coordinates are incomplete; these are reported per residue.

## Deposited PDB entries

`prepare --fix --no-water` of a uniform random sample of 5,137 of the 26,070
PDB entries that hold carbohydrates (November 2026; records in the paper
notes, `prep-bench.md` and `prep-chem.md`) prepares 3,588 (69.8%; 74.1% of
the 4,844 with a PDB-format file), and 801 of the 949 lectin entries of
SugarGLIDER (84.4%); before this release's chemistry fixes 2,610 (50.8%) and
609. Every prepared system has an integral charge (within 1e-6 e in all but
three, within 1e-3 in all). An entry is refused, with the residue named, for
what GlySys cannot parameterize: metal-containing or covalently bound ligands,
ligands or carbohydrates deposited incomplete, carbohydrates GLYCAM lacks
whose generic parameterization fails (often an AM1 open shell of a sugar cut
from its glycan), elements outside Sage, a free amino acid (ff14SB has no
template with both termini), a glycan bonded to an amino acid GLYCAM06j-1
has no linkage residue for (anything but Asn ND2, Ser OG, Thr OG1, Hyp OD1 and,
for an alpha-D-mannose, Trp CD1), a bond for which no force field has a parameter (named with its atoms
and residues), or two heavy atoms closer than 0.8 Å (one group deposited
twice). A ligand bonded to another residue is refused as covalently bound
before it is parameterized. On 137 systems of the prep-bench parity set, tleap 24.8
gives the same charges, types and terms with the same parameters, every
improper in the same atom order (improper energy within 1.8e-4 kcal/mol).

## Python

The `glysys` Python package (`crates/glysys-python`, PyO3) exposes repair,
inspection, preparation, energies and the native MD engine with numpy arrays,
and hands systems to OpenMM:

```python
import glysys

system = glysys.prepare(glysys.fix("1GYA"), salt=0.15)
print(system.energy(components=True))          # kcal/mol, reaction field
sim = glysys.Simulation(system, backend="auto", threads=8)
trajectory = sim.run(ps=10)                    # trajectory.coordinates: (frames, atoms, 3)
handoff = system.to_openmm()                   # openmm System, Topology, positions
```

`backend="gpu"` raises (with the reason) for a protocol the GPU engine cannot
run, where `"auto"` falls back to the CPU and says why (`sim.backend`,
`sim.fallback_reason`). `glysys.ReplicaSimulation(system, replicas=N)` runs N
seeds of one system batched on one GPU evaluator, as `glysys-md run
--replicas N`, one trajectory per replica, and writes each replica's
checkpoint in the single-run format. `prepare(hmr=True)` and
`Simulation(system, hmr=True, timestep_fs=4)`
repartition hydrogen masses as `prepare --hmr` and `glysys-md run --hmr` do,
and `to_openmm(water="glysys")` gives OpenMM GlySys' own water terms for
energy comparisons. `prepare(protein_ff="ff19sb", water_model="opc")` takes
the force-field options of `prepare --protein-ff` and `--water`; such a
system's energies (with a `cmap` term) and OpenMM handoff work, and
`Simulation` refuses it. Build it from a checkout with `maturin develop --release`
(wheels are not published yet). See [`docs/python.md`](docs/python.md).

## Rust API

```rust,no_run
use glysys::{BuildOptions, SystemBuilder};

let builder = SystemBuilder::new(BuildOptions::default())?;
let system = builder.prepare_pdb("input.pdb")?;
system.write_bundle("prepared")?;
# Ok::<(), glysys::BuildError>(())
```

`ParameterizedSystem::coordinates` and `set_coordinates` provide a checked
coordinate-update path for energy minimizers. `Structure::update_from_parameterized`
copies minimized coordinates back without a file-format round trip.

## Input contract

Structures are PDB or PDBx/mmCIF files, either optionally gzipped
(`.pdb.gz`, `.ent.gz`, `.cif.gz`); the format is recognized from the content
(an mmCIF file opens a `data_` block), so every command and every `*_str`
library entry point takes both. From mmCIF GlySys reads what it reads from a
PDB file: `_atom_site` (models, alternate locations, occupancies, insertion
codes, chain identifiers of any length, residue numbers beyond 9999), with
the author identifiers the PDB file shows (`--mmcif-ids label` for the label
identifiers; residues without a `label_seq_id` keep their author number);
SEQRES from `_pdbx_poly_seq_scheme`, REMARK 465 from
`_pdbx_unobs_or_zero_occ_residues`, MODRES from `_pdbx_struct_mod_residue`,
CRYST1 from `_cell`/`_symmetry`, and LINK/SSBOND from `_struct_conn`. mmCIF
types each connection: metal coordination (`metalc`) and hydrogen bonds are
never read as covalent bonds, whereas a PDB LINK record cannot say which it
is. Biological assemblies are not generated.

Output: `fix` writes PDB, or mmCIF for `-o name.cif`. When PDB cannot hold
the repaired structure (more than 99,999 atoms, chain identifiers longer than
one character, residue numbers outside -999 to 9999, residue names longer
than three characters, coordinates outside -999.999 to 9999.999 Å), `fix`
writes mmCIF (`_atom_site`, typed `_struct_conn`, `_cell`) to the same name
with a `.cif` extension and says so; it never writes a PDB file whose columns
run together. A prepared bundle then also holds `system.cif` with every
identifier exact; `system.pdb` keeps fixed columns by writing residue numbers
above 9999 modulo 10,000 (the GROMACS, OpenMM and cpptraj convention),
long chain identifiers as unused one-character ones, solvent in chains of
9,999 residues, and atom serials that repeat after 99,999.

`prepare` accepts structures whose heavy atoms are complete (use `--fix` for
raw PDB entries). It supports DNA and RNA (Amber OL15/OL3; a 5'-terminal
phosphate is removed), structural Mg/Ca/Zn/Mn/Fe(II)/Cu/Co/Ni/Cd/Hg ions
(Li/Merz 12-6 compromise set; coordination bonds are not modelled), small
molecules via the generic force field above, and
standard proteins, standalone GLYCAM-compatible glycans, noncovalent
lectin–glycan complexes, existing Asn/Ser/Thr/Hyp glycosylation and
C-mannosylated tryptophan.
Metal-containing ligands, covalently bound ligands, missing heavy atoms and
ambiguous covalent chemistry are rejected with residue-level diagnostics.

Proteins take ff14SB or ff19SB, the box TIP3P, OPC, OPC3, SPC/E or TIP4P-Ew,
in any combination; carbohydrates, nucleic acids and small molecules take the
same force fields whatever the choice, and the ions those of the water model
(Li/Merz 12-6 for OPC and OPC3; Joung-Cheatham and Li/Merz 12-6 for TIP3P,
SPC/E and TIP4P-Ew). Every combination is written for Amber, OpenMM and
GROMACS; GlySys' own dynamics engine runs ff14SB with TIP3P (or a dry system)
only.

Input waters and free ions are removed and rebuilt; an input holding nothing
else is refused ("no solute to prepare"). Protein hydrogens are regenerated
from the selected Amber templates. Supplied glycan hydrogens whose names are
compatible with the selected GLYCAM template retain their original
coordinates (the `input_glycan_hydrogens_preserved` warning counts them);
only absent glycan hydrogens are reconstructed.

## Licensing

This project is dual licensed.

The public source code is available under the **GNU Affero General Public
License v3.0 only (AGPL-3.0-only)**. See [`LICENSE`](LICENSE).

Organizations that require terms other than the AGPL—for example for
proprietary integration or commercial redistribution—may obtain a separate
commercial licence from the copyright holder. See
[`COMMERCIAL-LICENSE.md`](COMMERCIAL-LICENSE.md).

A separate commercial licence does not change the AGPL rights granted to users
of the public version.

Third-party dependencies remain subject to their respective licences.

Versions released before the AGPL transition remain available under their
original MIT terms.

## Data licensing

AmberTools states that force-field parameter
files in `dat/leap` are in the public domain. See
[`data/amber/PROVENANCE.md`](data/amber/PROVENANCE.md) for the pinned subset
(AmberTools 23.6, and the ff19SB and water-model files from AmberTools 24.8).

The C-mannosylated tryptophan library and parameters
(`data/amber/lib/cman_trp.lib`, `data/amber/parm/frcmod.cman_trp`) were
developed in the authors' laboratory and are distributed under this repository's
licence.

OpenFF Sage 2.2.1 parameters (`data/openff`) are CC-BY-4.0 (Open Force Field
Initiative); the AM1-BCC corrections come from openff-recharge (MIT) and the
AM1 parameters from MOPAC (Apache-2.0). See
[`data/openff/PROVENANCE.md`](data/openff/PROVENANCE.md).

The modified-residue substitution table in `src/fix/chemistry.rs` is adapted
from OpenMM PDBFixer (MIT licence, Copyright (c) 2013-2025 Stanford University
and the Authors). Chemical Component Dictionary definitions are downloaded at
run time and are not redistributed.
