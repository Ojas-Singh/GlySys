# Open work: the GPU engine at 4 fs, and GPU/CPU speed

Written 2026-11-30 for whoever picks this up on another machine. Two tasks: (A) the GPU engine gives wrong glycan
ensembles at 4 fs; (B) make GlySys faster. Do A first. Numbers are measurements unless marked as a hypothesis.

## A. Wrong ensembles on the GPU at 4 fs with HMR

### What is seen

Recipe: GOTW `md` leap-frog, 4 fs, hydrogen masses x3 (water included), PME 9 A, Nose-Hoover (two groups, tau 1 ps,
every 10 steps), Parrinello-Rahman (tau 5 ps, every 5 steps), bonds to H constrained, SETTLE water. Six glycans,
3 replicas x 67 ns each, every engine starting from the same boxes; 1 ns discarded. Build 0be3164 (GPU: GB10, Vulkan;
CPU: x86-64). The minor state of psi (C1-O4-C4-C3 in -120..-30 deg) of a beta1-4 linkage:

| glycan, linkage | reference (GROMACS database) | GPU 4 fs, replicas | CPU 4 fs, 3 x 67 ns | GROMACS 2026.1 4 fs | CPU 2 fs |
| --- | --- | --- | --- | --- | --- |
| GS00596 GlcA-b1-4-GlcNAc (3-2) | 0.053 (1.5 us) | 0.316 / 0.624 / 0.351 | 0.000 | 0.000 | 0.018 |
| GS00930 Man-b1-4-GlcNAc (4-3) | 0.025 (2 us) | 0.893 / 0.363 / 0.050 | 0.000 | 0.000 | 0.000 |

Other GPU-only deviations: GS00880, the reducing-end GlcNAc ring inverted for 63% of one replica; GS00890 small shifts
of psi and omega. GS00749 and GS00756 agree. Glycosidic torsions above their own 95th percentile of the
reference's spread: GPU 10/56, CPU 4 fs 3/56, GROMACS 1/56. (An earlier note said 1/56 for the CPU; two of its glycans
were then unfinished.)

### How strong the evidence is

Strong, not proof. The states are slow (residence 15-25 ns or more), so the GPU fractions rest on 8 sustained entries
(5 in GS00596, 3 in GS00930) in 396 ns. The CPU engine and GROMACS together had 0 in 792 ns at 4 fs. Those two
glycans were picked out of six because they looked bad.
**The GPU at 2 fs has not been tested on them** (2.5 ns runs only): the fault may not be a 4 fs fault.

### Already excluded or unlikely

- The recipe, the mass repartitioning and the coupling intervals: the CPU run used the same resolved protocol (only
  seed and length differ) and GROMACS the same masses and boxes.
- Static forces: GPU PME agrees with the CPU reference to 7.8e-6 of the RMS force on the same mesh, and
  with OpenMM, on seven systems (`notes/validation-item1.md` on the Spark).
- Heating: production T 300.0 K on both engines, density within 0.0002 g/mL; heavy-atom bond-length and angle variances
  of the glycan agree within replica scatter on GPU, CPU and GROMACS at 4 fs; X-H lengths are constrained to
  0.003 mA (GPU) and 0.001-0.0015 mA (CPU). So the fast motions look right and the fault is in something slow or rare.
- The host's stale readback (fixed before 0be3164) and lost bonds when not wrapped (fixed earlier).

### Hypotheses, most useful first

1. **Stop and resume.** The GPU replicas were stopped and resumed every 2.5 ns (27 times each, `glysys-md resume`); the
   CPU runs ran in 12 h jobs, so were resumed far fewer times. Of the 8 sustained GPU entries, 5 lie within 400 ps after
   a resume boundary (60, 230, 310, 320, 370 ps; the others 1.10, 1.36, 1.56 ns). 1.3 are expected by chance (binomial
   p about 0.003), but the window was chosen after looking. Mean T and density show nothing after a resume. If it is this,
   the fault may be in restoring velocities (half step), the coupling variables or the box velocity, or in where solute
   molecules are wrapped. An uninterrupted run is the test.
2. **Pair list at 4 fs.** The list is rebuilt when an atom has moved half the 1.5 A skin (every ~3.7 steps at 4 fs,
   ~6.8 at 2 fs). Check that the check runs before the forces that use the list, and that no pair inside the cutoff is
   ever missing. Also check the box-change allowance (`skin_margin`).
3. **Leap-frog coupling on the device** (`pbc_leapfrog.wgsl`: `couple`, `kick_drift`, `pressure`, `scale`,
   `apply_box`, `remove_com`): centre-of-mass removal of the two groups, kinetic energy with constraints, the
   scaling of constrained groups, f32 accumulation over 10^7 steps. A wrong group membership or a solute drift fits slow
   modes.
4. **f32 constraint solvers** (SETTLE, per-component X-H SHAKE in `pbc.wgsl`): tolerance and bias at 4 fs.

### How to find it without waiting for 67 ns

`benchmarks/gpu-4fs/` has the mdp files, the two start structures (GlycoShape, CC BY 4.0) and the occupancy script.

    glysysbuilder prepare benchmarks/gpu-4fs/start/GS00930.pdb --model 1 -o box --padding 12 --salt 0.2 --seed 1 --offline
    glysys-md run --input box --output run --backend vulkan --threads 8 --seed 101 --trajectory dcd --trajectory-atoms solute \
      --checkpoint-ps 50 --gromacs-mdp benchmarks/gpu-4fs/mdp-4fs-hmr/minimisation.mdp \
      --gromacs-mdp benchmarks/gpu-4fs/mdp-4fs-hmr/equilibration_nvt.mdp \
      --gromacs-mdp benchmarks/gpu-4fs/mdp-4fs-hmr/equilibration_npt.mdp --gromacs-mdp benchmarks/gpu-4fs/mdp-4fs-hmr/production.mdp
    python benchmarks/gpu-4fs/psi_occupancy.py GS00930 run

`--model k+1` with `--seed k+1` gives start k, production seeds 101+k. GS00930.pdb is the beta form, GS00596.pdb the alpha
form, as the entries. On other vendors use `--backend auto` (it prints which engine runs) and check `run.json`.

1. **Is it the engine version?** 0be3164 is older than `paper/main`, whose later fixes touch the GPU (checkpoint energy on
   box-scaling steps, SETTLE tolerance far from the origin). Repeat GS00930 start 0 on the current code first.
2. **One GPU fact at a time, GS00930 start 0 (entered at 6.4 ns):** an uninterrupted run; the same resumed every 0.5 ns;
   2 fs uninterrupted; 4 fs with v-rescale or NVT; 4 fs with the solute in one coupling group; a 3 A skin. Use
   `--replicas 8 --replica-execution batched` (a batched replica equals a single run) so that 8 x 20 ns costs about 2
   runs. Do not compare with fewer than ~8 replicas: one entry proves nothing.
3. **Direct checks.** At checkpoints along a GPU run, compare GPU forces and one integration step with the CPU engine from
   the same state, for the glycan atoms (not `checkpoint` gradients: leap-frog checkpoints leave out forces along
   constraints). Count pairs inside 9 A that are missing from the GPU list on a rebuild-free stretch.
   Run 200 ps from the same checkpoint on GPU and CPU with many random velocities and compare the psi velocity statistics.
4. **A free-energy test that does not depend on rare events.** Umbrella sampling along psi (harmonic windows, 10 deg apart,
   a few ns each) on GPU and CPU; the two curves must agree. Custom torsion restraints are not in the GPU engine
   today, so either add a minimal one or use OpenMM on the GlySys prmtop for the reference curve only.

### Done when

The cause is found and has a regression test that fails before and passes after; GS00930 and GS00596, 3 x 67 ns on the GPU
at 4 fs and at 2 fs, have psi occupancy inside the CPU/GROMACS spread; then update the manuscript's validation section.
If A turns out to be resume, check every product that resumes GPU runs (CE, GOTW).

## B. Speed

GlySys on a GPU is 48-61% of GROMACS with the same recipe (A100 647 vs 1,341, L4 845 vs 1,412 ns/day, October builds), far
behind on the CPU (about 60 ns/day per 8-thread process; GROMACS 900-1,100 on 48 cores). For GROMACS with
v-rescale and everything on the GPU the gap is 1,750-1,827. No clean wall-clock numbers exist for the November kernels:
the GB10 was never idle. **Start by timing the current code on an idle card.** Device time per step, 7,714-atom glycan
box, from GPU timestamps (README, "Throughput"): 207 us, of which pair kernel 82, PME 63 (7 launches), bonded 19,
constraints 12, checks 9, finalize 7, integration 5, list rebuild amortised 13. About 19 launches of about 3 us each.

In order of expected value:

1. **Fewer launches.** Merge the 5 small per-step kernels (check, finalize, integration, constraints) into fewer passes,
   and bonded terms with the pair kernel. About 10 launches saved is 30 us (15%) on small boxes.
2. **Batched replicas are already in** (`--replicas N`, aggregate x2.2 at 16 replicas of 7.7k atoms, x1.5 at 16k, device
   time). Time them on an idle card, and bind them in the browser. For GlycoShape production this is the number that
   counts.
3. **The pair kernel** evaluates each pair twice and lists about 5 times the atoms inside the cutoff. Half lists lost on
   the GB10 for single small boxes (28 us of integer atomics), but with batches the kernel is bound by arithmetic, so
   try again there. Smaller clusters (8 or 16) and better ordering are untried. Dynamic pruning (an outer list with a
   cheap inner one) has at most 13 us to win on small boxes, more at 100k atoms.
4. **Tile build is quadratic in blocks**: every block against every block; make it linear for >50k atoms.
5. **PME**: 7 launches; the spread is bound by atomics (10 us per replica). Try a 36 x 44 x 36 mesh with fused stages,
   or PME on a separate queue.
6. **4 fs doubles throughput** (x1.8-1.9) but is blocked by task A.
7. **CPU**: the f64/f32 kernels run 8.6-9.9 ns/day per thread and stop scaling past 8 threads: rayon regions, a serial bonded
   pass (0.3 ms), list rebuild 3-11 ms, f64 mesh. A persistent spinning team, parallel bonded terms, an AVX-512/NEON
   cluster kernel and an f32 mesh are the known levers. GROMACS on one core did 54 ns/day where GlySys did 12.6.

Tried and rejected on the GB10 (do not repeat without a new idea): half list with integer atomics or slot gather,
prefetching tile atoms, sorted atom storage, fire-and-forget bonded accumulation, a cheaper displacement check, PME
index maths without integer division, folding the far-exclusion pass into the tile build. More in
`docs/batched-replicas.md`.

Rules for both: keep every WGSL kernel race-free on every backend (a race once showed only on Metal), valid for
WebGPU limits (8 storage buffers), and correct against the CPU engine; the gates are `cargo test --workspace`, the
ignored GPU tests, fmt, clippy 1.97 `-D warnings`, the wasm32 check. A speed change that fails a CPU-GPU check is not a gain.
