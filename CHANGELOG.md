# Changelog

## Unreleased

Since 0.1.2: PDBx/mmCIF input and output, and structures beyond the PDB
format's limits; carbohydrates are read from their atoms and GLYCAM-Web's
residues are added; the preparation of deposited entries reads metal
coordination, clashes, incomplete residues and alternate copies correctly and
prepares 69.8% of a random sample of carbohydrate-containing PDB entries
(50.8% before); every atom has its element's mass; impropers are those tleap
writes; `fix` models internal gaps only unless asked; solvated boxes are clear
of clashes and the Amber files hold TIP3P as tleap writes it; ff19SB and the
OPC, OPC3, SPC/E and TIP4P-Ew water models for the files GlySys writes; the
Langevin integrators hold the bath temperature with constrained solutes; GPU
runs no longer stop on stale readbacks; hydrogen mass repartitioning allows
4 fs steps; the GPU PME mesh is the CPU's; replicas run batched on the GPU;
an explicit GPU request refuses what the GPU engine cannot run; and a Python
package.

### The docking line, cut-out regions and crabWURCS 0.4.0

- `glysys_energy::grid` (the docking grid SugarGLIDER uses),
  `ParameterizedSystem::subsystem` and `without_charges`, a fused energy and
  gradient pass and cached pair and torsion tables. A subsystem keeps its CMAP
  terms and virtual sites, and the fused pass includes them.
  Pair tables are kept up to 2,900 atoms only; past that the pairs are walked
  one after another (their table ran a WebAssembly module out of memory at
  about 12,000 atoms).
- `BuildOptions::lone_residues` takes an amino acid bonded to no other residue
  (refused otherwise), as a region cut out of a protein can leave one: the
  N-terminal template with an open carbonyl carbon, named in a `lone_residue`
  warning.
- crabWURCS 0.4.1.
- A peptide with an NME cap is prepared, its methyl carbon named C or CH3 (it
  was refused as missing that carbon).
- A missing C-terminal OXT is built opposite the carbonyl O. `prepare` without
  `--fix` superposed the template's carboxylate, which put it 0.1-0.95 A from O.

### PDBx/mmCIF and structures beyond the PDB format's limits

On 500 random carbohydrate-containing PDB entries with both formats,
`inspect`, `fix`, `prepare --fix --no-water` and `prepare --no-water` give
byte-identical results from the two files for 476, 274, 387 and 452 entries;
every other difference comes from what the PDB file loses: its untyped LINK
records turn metal coordination into covalent bonds (24, 150, 80 and 32
entries give the mmCIF result once those records are removed), or it rounds
the coordinates of newer entries to three decimals (0, 76, 33, 16 entries
give the PDB result from the rounded mmCIF). `prepare --fix` prepares 29
entries from mmCIF that fail from the PDB file, and none the other way.
Of the 293 entries of the same random sample that have no PDB-format file,
`prepare --fix` prepares 142 (48.5%; the sample's PDB-format entries 53.9%),
up to 518,640 atoms; the failures are the chemistry the PDB-format entries
fail on. The 59 sample entries whose repaired structure exceeded 99,999 atoms
all failed in glycan reading before; none does now, and 12 prepare (up to
208,880 atoms), from either file.

Output changes:

- `fix`, `inspect` and `prepare` read PDBx/mmCIF as well as PDB, either
  gzipped, recognized by content. Author identifiers by default (as the PDB
  file shows them), `--mmcif-ids label` for the label ones. `_struct_conn`
  types each connection: metal coordination (`metalc`) and hydrogen bonds no
  longer become covalent bonds, as the untyped LINK records of PDB files do.
- `fix` writes mmCIF for `-o name.cif`, and whenever PDB cannot hold the
  repaired structure (more than 99,999 atoms, chain identifiers longer than
  one character, residue numbers outside -999..9999, long names, coordinates
  outside -999.999..9999.999 A): to `name.cif`, with a notice. It no longer
  writes PDB files whose columns run together (5OWU: 973 modelled N-terminal
  residues reach x = -1007 A).
- `prepare --fix` no longer fails in glycan reading when the repaired
  structure has more than 99,999 atoms ("glycan analysis failed ... Invalid
  data in field": hybrid-36 serials reached crabWURCS).
- The prepared bundle holds `system.cif` when `system.pdb` cannot hold the
  solute. `system.pdb` writes solute residue numbers above 9999 modulo 10,000
  (they were clamped to 9999, so distinct residues shared a number), chain
  identifiers longer than one character as unused one-character ones, and
  coordinates that overflow eight columns with fewer decimals.
- The fixer's PDB output keeps CRYST1 (not the 1 A placeholder of NMR and
  EM files).
- Manifests and fix reports record `mmcif_identifiers`; fix reports
  `output_format`.
- The PDB reader takes SEQRES and REMARK 465 records from lines shorter than
  80 columns; such files (written without trailing blanks) lost both records
  and `fix` found no gap. wwPDB files are padded and unaffected.

Changes:

- `src/cif.rs` (CIF 1.1 reader, values as spans of the text), `src/mmcif.rs`
  (mmCIF to the PDB reader's model: `_atom_site`, `_pdbx_poly_seq_scheme`,
  `_pdbx_unobs_or_zero_occ_residues`, `_pdbx_struct_mod_residue`,
  `_struct_conn`, `_cell`, `_symmetry`), `src/glycan_view.rs` (the PDB text
  crabWURCS reads glycans from, for anything outside PDB columns; residues
  renamed and attachment sites translated back) and `src/writers/mmcif.rs`.
  The PDB reader's residue assembly is shared (`pdb::ModelAssembler`), and
  both readers keep every declared connection, typed
  (`RawModel::connections`).
- API: `StructureFormat`, `MmcifIdentifiers`, `FixOptions::{mmcif_identifiers,
  output_format}`, `FixedStructure::format`, `BuildOptions::mmcif_identifiers`,
  `ParameterizedSystem::{mmcif_string, pdb_limits}`,
  `write_mmcif`/`write_mmcif_string`, `io::read_structure_text`,
  `io::decode_structure_bytes`, `io::mmcif`.
- flate2 (pure-Rust backend) is a direct dependency; it was already in the
  tree through pdbtbx.
- Inferring glycosylation links looks up the declared inter-residue bonds
  once instead of scanning every CONECT record per residue pair: a repaired
  315,200-atom structure (9LE7) spent over 20 minutes there, now 44 s in
  all of `prepare`.

### Structure repair (`fix`)

Output changes:

- `fix` models internal gaps only by default (`--missing-residues internal`,
  `FixOptions::default()`, Python `fix(missing_residues="internal")`), as
  `prepare --fix` always did. A terminal segment is grown as an extended
  strand pointing away from the protein, which carries no structural
  information: 5OWU's 973 unobserved N-terminal residues reached 3,416 Å from
  the protein (and broke the PDB columns, see above). `--missing-residues all`
  models terminal segments too, as PDBFixer does, and warns about every
  modelled terminal segment longer than 20 residues; on 5OWU it adds 1,048
  residues and warns twice, the default adds the 11 of the internal gaps.
- `fix` and `prepare --fix` give the same coordinates on every run: clash
  relief built its restraints in hash-map order, which changes from process
  to process (1UTE: three runs, three files).
- A chain-end residue deposited with fewer than three heavy atoms (an
  N-terminal or C-terminal residue with only its N, a nucleotide with only
  O3') cannot be placed and is removed, as the unobserved residues beyond it
  are; it was kept and `prepare` failed on its missing atoms (1HKD).
- A side-chain (or base) atom deposited within 0.8 Å of another heavy atom is
  rebuilt from the template and relaxed (7R4R, 8R1C, 1RZM ... were prepared
  with a near-infinite repulsion before).
- A missing backbone atom at a junction no longer breaks the chain: `fix`
  links across a missing C or N when the next backbone atom is at peptide
  distance and removes a terminal OXT it built on a residue that continues
  the chain (4U61, 1H3T).
- Carbohydrates missing exocyclic atoms of their CCD definition are completed
  from the definition's geometry when their ring is complete and no missing
  atom hangs on a linked atom; a completion that would put a rebuilt atom
  closer than 2.0 Å to another residue is undone and reported (1Q7T).
- Metal coordination records (LINK/CONECT with a metal or monatomic ion at
  either end) are written back but never used as bonds (1BCJ's coordinating
  GalNAc now gets its hydroxyl hydrogens); glycan bonds are inferred from
  distance at the anomeric carbon only; a sugar's leaving O1 is removed when a
  record bonds its anomeric carbon to another residue; a glycosidic atom
  deposited twice keeps one copy; of two residues that are alternate copies of
  one group (split alternate locations) the more occupied is kept.

### Carbohydrates

Carbohydrates are read from their atoms, and GLYCAM-Web's residues are added.
On the 2,542 reference lectin-glycan sites of SugarGLIDER, `inspect` now
parameterizes 91.8% with GLYCAM (0.1.2: 48.0%), 99.3% with `prepare --fix`.
These are sites (SugarGLIDER's prepared site files), not entries: of the 949
deposited entries they come from, `prepare --fix` prepares 801 whole (84.4%),
609 before this release's preparation fixes (below).

Output changes:

- Carbohydrate residues get the GLYCAM residue their coordinates fit, with
  GLYCAM atom names, whatever they were called. A GLYCAM name that
  contradicts the coordinates is corrected (a beta GlcNAc named `0YA` becomes
  `0YB`); 0.1.2 picked the alpha template for `GAL` on a tie and the beta one
  for `XYS` (alpha in the CCD).
- Methyl glycosides split into the sugar and `OME`, sulfate, methyl and
  acetyl groups into `SO3`, `MEX` and `ACX`, with GLYCAM's charge correction on
  the oxygen they replace the hydrogen of. Sulfated GAGs now sum to an
  integer charge (a heparin fragment was -8.124), and the 0.15 e tolerance
  for them is gone.
- PREP templates are rebuilt with correct torsions: every internal coordinate
  was placed 180 degrees off its torsion (ring-closing bonds up to 4.9 A),
  which moved hydrogens built from template geometry.
- A free reducing end without O1 gets it back as `ROH`, for the anomer the
  residue name gives.
- GLYCAM-Web's galactofuranose templates (`xLU`, `xLD`) are corrected when
  they are loaded: as shipped they are beta/alpha-L-altrofuranose (C5
  inverted, and C1 anomeric relative to that wrong C5, so both centres differ
  from the residue named; crabWURCS reads `LAltf`). After the correction
  crabWURCS reads `0LU` as `DGalfb` and `0LD` as `DGalfa`, and a deposited
  D-galactofuranose gets the anomer its coordinates have. An input built by
  GLYCAM-Web (beta/alpha-L-altrofuranose under a GLYCAM Galf name, which is
  every galactofuranose GLYCAM-Web builds) is rebuilt from the corrected
  template: superposed on its anomeric carbon and the atom it is bonded to (so
  the glycosidic bond is kept) and on its ring, with the residues bonded to it
  moved rigidly with the atom they hang on; a warning says so.
- Bond perception: LINK/CONECT records between residues are bonds, except
  metal coordination; a contact found from distances alone (covalent radii +
  0.25 Å) is a bond only at the anomeric carbon (to a glycosylation site or a
  non-polymer residue, when no record bonds that carbon) or at an exocyclic
  oxygen GLYCAM can link or substitute; every other contact is a clash,
  reported (`contact_not_bonded`) and never bonded. Clashes read as bonds made
  the reading fail before (6MMT: a GlcNAc methyl 1.37 Å from an Asp oxygen).
  Two heavy atoms of different residues closer than 0.8 Å are one atom
  deposited twice: the copy on the anomeric side is removed
  (`duplicate_atom_removed`). A sugar whose anomeric carbon is bonded to
  nothing and whose rebuilt anomeric oxygen would lie on a free O/N of another
  residue is bonded to that atom (`stretched_glycosidic_bond`; 6X3K, 5NLN,
  6CBP, 7CZV, 9RNZ: stretched glycosidic bonds of 1.68-1.99 Å).
- A carbohydrate that lacks a heavy atom of its CCD definition (other than
  leaving atoms and atoms a linkage replaced) is incomplete: completed by
  `--fix` or refused, never read as another sugar (a GLC without O6 was read
  as quinovose, 6GFJ; a BMA without O6 as rhamnose, 6WEZ).
- Only a glycosyl residue (C1 bonded to a ring oxygen) is taken for an
  unrecorded Asn/Ser/Thr glycan (8C7F: an MPD near an Asn).
- A ketose's anomeric configuration is read from all four substituents of the
  centre, not from a nearly flat triple (3GVJ: a distorted sialic acid read
  alpha, beta now).
- New warning `unusual_glycan_chemistry`, one per residue, nothing corrected:
  an alpha N-glycosidic bond to Asn, an alpha GlcNAc in an N-glycan, an
  O-glycan root of the other anomer than the natural one, a reading in the
  other enantiomeric series than the wwPDB name means (3GHG: 11 warnings;
  2W08: an L-GalNAc on Asn).
- `input_glycan_hydrogens_preserved` counts the hydrogens a GLYCAM residue
  keeps; it counted every non-protein hydrogen (a methanol given with its
  hydrogens reported "4 supplied glycan hydrogen ... retained").

Changes:

- `glysys_energy::grid::DockingGrid`: the glycan-receptor interaction of a prepared
  system tabulated on a grid for a rigid receptor (Amber/GLYCAM Lennard-Jones
  per ligand atom class, Coulomb potential per unit charge, constant or
  Mehler-Solmajer distance-dependent screening), with trilinear energies and
  gradients. A search tool: on the lectin pocket test it agrees with the exact
  evaluator to 0.7 kcal/mol on average for poses below +10 kcal/mol. The
  Lennard-Jones grids hold `asinh(E)`, which halves the error of storing `E`.
- `GridOptions::flexible_hydroxyls`: receptor O-H and S-H hydrogens are carried as 12 rotamers
  about their C-O axis, left out of the tabulated potential, and enter the docking energy as a
  Boltzmann-weighted minimum over the rotamers. GlySys places hydroxyl hydrogens where they are
  farthest from their neighbours, which turns a donor away from its acceptor: in prepared deposited
  glycan complexes only half of the close donor-acceptor pairs keep a hydrogen-bonding geometry. On 40 development
  lectin sites it did not improve redocking over letting the glycan's own hydroxyl rotations vary (17 vs 19 sites with
  the deposited pose within 2 A; an oracle placement of the receptor hydroxyls gave 20), so it is opt-in.
- `GridOptions::extra_sources`: point sources that are not atoms of the system (a Lennard-Jones sphere with an optional charge, and whether it counts
  as a polar N or O for the polar reward), for example crystal waters the structure fixer removed. Default none.
- `GridOptions::lj_cap` and `GridOptions::polar_reward`: a ceiling on the van der Waals energy a ligand atom feels at a grid
  point (a soft wall for tight contacts) and a Gaussian reward for each ligand O or N atom near receptor N and O atoms,
  tabulated as one extra scalar grid. Both default off. Empirical terms, in the spirit of docking scoring functions; they
  change the energy and gradient of the grid only.
- `GridOptions::metal_coordination`: a Gaussian reward for ligand oxygens at coordination distance of a receptor
  metal ion, added to the generic terms. Under the distance-dependent screening a metal-bound sugar is held by
  the attraction of its oxygens but pushed off by the ion's repulsion of the neighbouring carbons and hydroxyl hydrogens,
  and the deposited pose of calcium-dependent lectin sites drifts 3-4 A when relaxed; the depth is an empirical,
  tunable parameter.
- `ScreenedInternal` and `ParameterizedSystem::without_charges`: the electrostatic energy among the atoms of one
  molecule with the same distance-dependent screening a `DockingGrid` uses for its receptor interaction (non-excluded
  pairs, 1-4 pairs scaled by `scee`). With a constant screening it reproduces the exact evaluator. A docked glycan then
  pays the same for a hydrogen bond to itself as to the protein; a constant dielectric inside and a sigmoidal one outside
  rewards folding hydroxyls back onto the sugar.
- `ParameterizedSystem::subsystem`: a system of chosen atoms with the terms among
  them, so a docked glycan's internal energy is that of its own small system.
- `src/carbohydrate.rs`: carbohydrate identification by induced subgraph
  match, stereocentre configuration, linkage form and aglycone/substituent
  split. It replaces the 12-name CCD table in `prepare` and in the fixer.
- GLYCAM-Web's residues missing from GLYCAM06j-1 (538, from GMML's
  `GLYCAM_06k_gmml2.lib`), and its corrections of `3dR`, `4AE` and `WdR`; see
  `data/amber/PROVENANCE.md`. Templates GLYCAM_06j.dat cannot parameterize
  completely are never chosen.
- Fructose of sucrose and raffinose (`2CU`, the residue holds its own
  glycosidic oxygen) and the other closed anomeric forms.
- New warnings: `glycan_stereochemistry` (an input follows a GLYCAM library
  coordinate error, e.g. GLYCAM-Web galactofuranose with C5 inverted) and
  `unsupported_residue` (why `inspect` lists a residue).
- `inspect` decides support with the same carbohydrate reading as `prepare`.
- Removed: the reducing-O1 splitter that moved any atom named O1 (a ketose's
  C1 hydroxyl) into `ROH`.

### C-mannosylated tryptophan

A tryptophan whose CD1 is bonded to C1 of an alpha-D-mannopyranose is
prepared, fixed and written like an N- or O-glycosylated residue: `prepare`
refused it before ("glycosylation at Trp CD1 ... is not supported") and `fix`
put an HD1 on the CD1 that carries the sugar. Of the 44 PDB entries the RCSB
search finds with a tryptophan CD1 bonded to a C1 (277 sites), `prepare --fix
--no-water` now prepares 31 (70.5%, 203 sites, an integral charge in every one)
and refuses 13: 9 whose sugar the atoms read as beta-D-mannose (4 deposited as
BMA, 5 as MAN), 1 with the tryptophan at a chain end and 3 for chemistry that
has nothing to do with the link. Nothing changes for a system without the link:
the outputs of 15 systems (glycoproteins, tryptophan-rich proteins, ff19SB with
OPC, an entry with the wwPDB's `TRC` ligand) are byte-identical to the build
before.

Output changes:

- The pair is `TRC` (ff14SB's tryptophan without HD1, charge -0.2062) and `ChA`
  (GLYCAM's `0MA` with the charge of C1 0.4452 instead of 0.4330, +0.2062) in
  every file, with the lab's library in `data/amber/lib/cman_trp.lib` and
  parameters in `data/amber/parm/frcmod.cman_trp`; the link has the terms of
  its bond `CW`-`Cg` (321.0 kcal/mol/Å² at 1.516 Å, 5 angles, 14 torsions, 1
  improper). A sugar read from its atoms as beta-D-mannose (GLYCAM `0MB`),
  another sugar, or a mannose with another residue on it is refused with what
  the atoms say; so is the tryptophan at a chain end (no terminal `TRC`).
- `fix` keeps the link, infers it from the distance when no record names it,
  adds no HD1 and no O1 and does not read the C-C bond as a clash; with
  `--naming amber` it writes `TRC` and `ChA`, which `prepare` reads back to the
  same system as from the `TRP` and `MAN` it wrote without.
- The manifest lists the glycan at its tryptophan (`A/TRP/8`; crabWURCS reads a
  monosaccharide, `DManpa1-OH`) and a `glycan_name_normalized` warning records
  `A/TRP/8 -> TRC; A/0MA/1008 -> ChA`. The `carbohydrate` entry of the
  manifest's force-field versions names `cman_trp.lib` and `frcmod.cman_trp` for
  such a system only.
- A residue named `TRC` is the amino acid only if it has a tryptophan's atoms:
  the wwPDB's `TRC` is tricarballylic acid, still a ligand for the generic force
  field, and `TRC` is not in the list of protein residue names.

Changes:

- The frcmod restates ff14SB and GLYCAM06j-1 terms taken from a prmtop; only
  its lines with the bond `CW`-`Cg` are loaded (`forcefield::linkage_lines`),
  with the GLYCAM files, for ff14SB and ff19SB. A test compares every other line
  with the embedded ff14SB, ff19SB and GLYCAM06j-1 parameters: they are
  identical except the torsion `O-C-CX-H1` (zeros in the file; 0.8, 0.0, 0.08 in
  ff14SB) and six impropers on a line with another atom order, which loading
  would change for every residue.
- `ChA` is a GLYCAM template but not a carbohydrate-reading core: the sugar is
  read as `0MA` and named `ChA` when its C1 is bonded to Trp CD1.
  `pdb::is_c_mannosyl_trp`, `carbohydrate::c_glycosyl_form`, `prepare`'s
  `c_glycosylation`; a tryptophan's CD1 joins the glycosylation sites
  (`inferred_glycosylation_links`, `glycan_reports`, the `Structure` metadata).
- ff19SB: `TRC` keeps `CX`, is in no CMAP list and gets no grid, as tleap gives
  none to GLYCAM's `NLN`; its neighbours keep theirs.
- Tests: `tests/cman_trp.rs` (cut-outs of 3T5O and 3OJY, two tleap-built
  peptides), `glysys-energy/tests/c_mannosylated_tryptophan.rs` (energy against
  OpenMM's on the same prmtop, analytic gradient at the link), and an ignored
  GPU energy test. `benchmarks/preparation`: `cman_parity.py`, `cman_survey.py`,
  `cman_peptide.py`, `ring_pucker.py`, `openmm_cman.py`, `identity_check.py`.

Checked against AmberTools 24.8 on 17 systems of 85,270 atoms (a capped and an
uncapped peptide in ff14SB and ff19SB, a 3T5O cut-out, 10 PDB entries with 1 to
12 sites, two of them also in ff19SB): every charge, atom type and
Lennard-Jones parameter, every bond, angle, torsion and improper with its
parameters and atom order, and every CMAP term equals tleap's; OpenMM's
energies of the two prmtops at the same coordinates differ by at most 8.0e-3
kcal/mol (angles; tleap's rounded radian constant).
Dynamics: `glysys-md` ran 7R85 (2 sites, 21,616 atoms) for 100 ps on the CPU at
300.1, 300.0 and 299.9 K in its NVT, NPT and production stages, and a 5,175-atom
cut-out of 3T5O around a 1C4 sugar (the ring stays 1C4 in 199 of 200 frames);
OpenMM from the prmtop holds 300.1 K; `grompp` (GROMACS 2025.4) accepts the
files.

### Preparation of deposited entries

`prepare --fix --no-water` of a uniform random sample of 5,137 of the 26,070
carbohydrate-containing PDB entries prepares 3,588 (69.8%; 50.8% before; 74.1%
of the 4,844 with a PDB-format file), and 801 of SugarGLIDER's 949 lectin
entries (84.4%; 64.2% before). The 43 entries prepared before and refused now
(33 of the sample, 11 lectin entries, one in both) were all built wrong
before: 34 free amino acids with a dangling carbonyl, 7 systems with heavy
atoms within 0.8 Å, and two sugars deposited without their aglycone read as
other molecules. Prepared systems
hold 43,742 GLYCAM residues (32,283 before). Records in the paper notes
(`prep-bench.md`, `prep-chem.md`); a 200-entry slice of the sample rerun on
the final code gives the same outcome for 197 entries, and for 3 the outcome
of the large-structure glycan reading above (8EM4 now prepares 134,288 atoms).

Output changes:

- Masses: one table of IUPAC standard atomic weights (`src/elements.rs`,
  `glysys::standard_atomic_weight`) gives every small-molecule atom its mass
  (fluorine, bromine and iodine had 0: 139 of 990 generic-force-field
  components of the sample; carbon 12.011 where it was 12.01) and the element
  column of `system.pdb` (X for Br and most ions before). Amber-typed atoms
  keep the parameter files' masses (within 0.031% of the table). `prepare`
  refuses a system with an atom whose mass is not its element's standard
  weight to 0.1%; the massless extra points of four-site water are virtual
  sites and pass. Amber type C0 (GLYCAM's calcium) is calcium, not carbon.
- Impropers as tleap writes them: one parameter line per centre (the most
  specific; ties to the first found, files searched from the last read), the
  atoms in that line's order the first time a line is used in a residue and
  in its sorted form later, residues' atoms met from last to first, wildcard
  and same-type atoms by index; a line read again from a later file takes
  that file's place. GlySys wrote every line of equal specificity (an
  N-sulfated glucosamine got two impropers) in another atom order (improper
  energy up to 17.8 kcal/mol off tleap's on the parity set). On prep-bench's
  137 parity systems every improper now has tleap's atoms in tleap's order
  (improper energy within 1.8e-4 kcal/mol), and so do ff19SB + OPC and ff14SB
  + TIP3P nucleic-acid and glycoprotein systems (1AAY, 1BNA, 1RNA, 5DZX, 7PYH).
- Metal coordination records never become bonds (D1: a GalNAc coordinating
  Ca2+ read as a 3,4-linked form with charge 10.836; a Thr coordinating Na+
  turned into a glycosylated OLT).
- CONECT records inside a residue are not bonds; bonds inside a residue come
  from its template or chemical component (1UWF: a distorted glycerol got a
  bond its Sage terms lacked).
- Protein caps (ACE, NME, NH2 bonded to their chain) take ff14SB's ACE, NME
  and NHE; a monatomic ion residue takes its Amber ion template (iodide,
  bromide, Cs+, Sr2+, Fe3+, Eu3+ ...; ions without TIP3P parameters, Cu+, Ag+
  and Tl+, are refused with that reason); free nucleobases and CHES are small
  molecules. They were sent to the carbohydrate reader before.
- The generic force field's terms follow their atoms when molecules are
  regrouped (6ESJ failed "covalently bound small molecules" for a ligand
  listed before the glycans).
- A hydrogen bonded to an absent leaving atom leaves with it (a CCD
  definition flags the leaving O but not its H).
- A cysteine sulfur bonds one other (closest first; 1IGY had an S-S-S).
- An amino acid bonded to no other residue of its chain is refused by name
  ("ff14SB has no template for a free amino acid"); it was built with one
  terminus and a two-bonded carbonyl carbon.
- Two heavy atoms closer than 0.8 Å in the built system are refused ("atoms X
  and Y overlap"); two heterogen residues that are alternate copies of one
  group keep the more occupied copy (`alternate_location_selected`), and at
  full occupancy are refused.
- Covalently bound small molecules are named by residue and atom at both
  ends; a sugar not read as GLYCAM that then fails as a small molecule says
  why the reading failed.
- Generic force field: MDL aromaticity counts a double bond to a fused ring
  (RDKit's rule) and the `r<n>` primitive is the smallest ring's size; on
  1,000 components of the sample the Sage terms now equal OpenFF's
  `label_molecules` for 996 of 996 prepared (970 of 990 before). A
  four-connected phosphorus gets its AM1-BCC bond corrections (9G1).
- An input holding only water and monatomic ions is refused ("no solute to
  prepare"); it gave an empty bundle and exit 0.
- Found by the final preparation benchmark (`notes/fixes-3.md` in the paper
  notes): `fix` placed two or three hydrogens of one atom at one point (a
  methyl next to a nitrile, a sulfonamide N taken for a planar amide N, and
  every definition hydrogen kept on an atom with a covalent bond to another
  residue); a contact one carbohydrate takes for a clash no longer makes the
  other a linked form (an unbalanced -0.194); a CONECT record between two
  atoms of one deposited residue stays inside it when a sugar is split into
  its GLYCAM residue and an aglycone, and no record bonds two oxygens of a
  carbohydrate (five entries had an ROH O1 bonded to their sugar's own ring
  or hydroxyl O); an ACE or NME deposited away from its chain moves next to
  the residue it caps (`fix` no longer builds an OXT on a residue a record
  bonds to its NH2 or NME), and a cap bonded to nothing is its chemical
  component with that component's hydrogens. Refusals: a small molecule
  bonded to another residue is refused as covalently bound before it is
  parameterized alone (it failed on the symptoms of its absent leaving
  atoms), a missing parameter names the atoms and residues of its term, and
  a glycan bonded to an amino acid GLYCAM has no linkage residue for (Gln
  NE2, Asp/Glu, Cys, Tyr) is refused by name rather than as a non-integral
  charge.

### Solvation, salts and the Amber files

Solvated boxes are clear of clashes by the minimum image and start at the
water template's density, and the Amber files hold TIP3P as tleap writes it
and can be read by sander. Measured on 25 boxes (the dipeptide, 1CRN, the two
GOTW glycans `example/gotw-a9e1ab91.pdb` and 1ogg_4ogg_5ogg, and
`example/glycoprotein.pdb`, at 8, 9, 10, 12 and 15 Å padding; record and
scripts in the paper notes, `solvation.md`).

Output changes (every solvated system changes):

- Waters were tiled from Amber's TIP3P box and cut at the box faces without
  looking at their periodic images. The tiling repeats every 18.77 Å, not
  every box length, so across each pair of faces it met its own image out of
  register, and each tile started 0.7-0.9 Å inside the box. The 25 boxes had
  14-1,960 contacts under 1.6 Å between molecules by the minimum image
  (closest 0.21 Å; 3-479 heavy-atom pairs under 2.2 Å) and started at
  0.915-0.966 g/mL; 14 of them started at a positive energy (CPU, reaction
  field, 9 Å; up to 2.2e8 kcal/mol, the 9 Å dipeptide 843,907), with forces
  up to 1.9e7 kcal/mol/Å. Every distance is now taken by the minimum
  image: waters that clash with the solute (oxygen within 2.4 Å of a solute
  atom, now also a hydrogen within 1.6 Å) are left out, of the waters that
  clash with each other (oxygens under 2.5 Å, a hydrogen under 1.6 Å) the one
  in the most clashes is removed until none is left, and the seams are
  refilled from shifted copies of the template up to the number of waters
  the tiling put clear of the solute. The same boxes have no contact under
  1.6 Å (closest heavy-atom pair 2.40 Å), start at 0.960-0.992 g/mL, at
  negative energies, with forces of 86-267 kcal/mol/Å (the glycoprotein's
  5,063 is its own, at every padding). After the standard minimisation, 5 ps
  NVT and 40 ps NPT (leap-frog, Nose-Hoover and Parrinello-Rahman, reaction
  field) the dipeptide, 1CRN and both glycan boxes (12 Å) reach 0.998-1.012
  g/mL from either start; 1 ps into NPT the old boxes were at 0.950-0.973
  g/mL, the new ones at 0.992-0.997.
- `prepare` checks the box as written and refuses one in which two heavy
  atoms of different molecules, or of a molecule and its own periodic image,
  are closer than 2.2 Å (`BuildError::BoxContact`; the dipeptide at 0.2 Å
  padding has two oxygens 1.80 Å from their images). The report and
  `manifest.json` give `closest_contact`, `closest_heavy_atom_contact`
  (distance and atoms) and `density_g_ml`, absent for a dry system.
- Ions keep 5 Å from the solute by the minimum image; the distance was taken
  within the box, and at 3 Å padding and 0.5 M an ion went 3.66-4.96 Å from
  the solute's image in 24 of 57 seeded boxes. SLTCAP's N0 is counted from
  the waters left once the ions have taken their place, as documented; 3 of
  the 25 boxes (the glycoprotein at 9, 12 and 15 Å) had one ion pair more.
  The seed still moves only the ions.
- `system.prmtop`: TIP3P waters are written as tleap writes them, O-H, O-H
  and H-H bonds (HW-HW 553.0, 1.5136 Å) and no H-O-H angle. Without the H-H
  bond OpenMM's `rigidWater`/`HBonds` made 2 constraints per water and left
  the angle free (102.5 ± 3.0° after 1 ps at 2 fs; now 3 constraints and
  104.49° as with tleap's file), and sander refused the file ("not defined by
  a triangle of three bonds"). The topology now has `%FLAG TITLE`, a record
  in every empty section and tleap's `RADIUS_SET` text: sander stopped at the
  missing title before, and now runs it with SETTLE on every water. GlySys'
  own model (snapshot), the exclusions and the GROMACS files (SETTLE, water
  hydrogens excluded from each other; checked with grompp 2025.4) are
  unchanged. `benchmarks/glysys_water.py` gives the OpenMM parity scripts
  GlySys' water from either kind of prmtop.
- Divalent salts: `cacl2_molar` / `--cacl2` and `mgcl2_molar` / `--mgcl2` add
  Ca2+ and Mg2+ (Li/Merz 12-6, TIP3P) with two Cl- each, counted from the
  water like the NaCl, on top of the NaCl that neutralizes the solute. The
  report gives `calcium_ions` and `magnesium_ions`.
- Electronic continuum correction: `ecc` / `--ecc` with the conventions of
  prosECCo75 (Nencini et al. 2024; ions v20221028): Na+, K+, Cl-, Ca2+ and Mg2+
  become the scaled-charge models Na_s, K_s, Cl_s, Ca_s and Mg_ss (charges 0.75
  and 1.5 e, their own Lennard-Jones parameters), and every charged
  carbohydrate block carries 0.75 of its charge: the terminal oxygens of a
  carboxylate, sulfate or phosphate (or the hydrogens of an ammonium) are
  scaled by 0.75 and the central atom takes the rest, removing a quarter of
  the residue's integer charge (GLYCAM's sulfation correction still cancels in
  the sugar-SO3 pair; heparin 1HPN, -24, goes to -18 exactly). Water stays
  TIP3P; protein residues are not scaled (a `charge_scaling` warning lists
  them).
- Writing the Amber and GROMACS files of a solvated box is linear in its
  size again: both writers looked for an H-H bond of every water among all
  bonds of the system. `prepare --fix` with the solvated defaults: 9VG7
  (370,564 atoms) 32.5 -> 8.8 s, 3GHG (1,745,170) 1,312 -> 20.8 s, 8EM4
  (2,178,167) 4,173 -> 41 s, outputs byte-identical.

### Protein force fields and water models

New options; without them nothing changes (when they were added, `prepare` of
the dipeptide, 1CRN, the GOTW glycan, 1CRN dry, the example glycoprotein, 1CRN
with `--hmr --cacl2 0.05`, and three nucleic-acid entries with `--fix` gave 57
files byte for byte as before):

- `prepare --protein-ff ff19sb` (config `protein_force_field`, Python
  `prepare(protein_ff=...)`): Amber ff19SB as `leaprc.protein.ff19SB` loads it
  (`parm19.dat`, `frcmod.ff19SB`, `amino19.lib`, the ff14SB termini), with its
  16 residue-specific CMAP grids assigned as tleap assigns them (C-N-CA-C-N of
  every residue in a grid's residue list with both neighbours; GLYCAM's NLN,
  OLS, OLT and OLP get none, as in tleap). The OL15/OL3 and GLYCAM parameter
  files are applied after ff19SB, as tleap applies them when those leaprc files
  are sourced after `leaprc.protein.ff19SB`, and only to a system that needs
  them: both redefine the sulfur Lennard-Jones parameters of ff19SB.
- `prepare --water opc|opc3|spce|tip4pew` (config `water_model`, Python
  `prepare(water_model=...)`): the model's Amber box, waters as tleap writes
  them (O-H, O-H and H-H bonds, no angle) and the ion files of
  `leaprc.water.<model>` (Li/Merz 12-6 for OPC and OPC3). OPC's and
  TIP4P-Ew's extra point is a massless site placed from O, H1 and H2.
- Files: the prmtop gets tleap's `CMAP_COUNT`, `CMAP_RESOLUTION`,
  `CMAP_PARAMETER_nn`, `CMAP_INDEX` and `NUMEXTRA`; the GROMACS topology
  `cmaptypes`/`cmap` (the CA of each residue with a CMAP term gets its own atom
  type, `XC_ALA`, since GROMACS finds a grid by atom types only),
  `virtual_sites3` and SETTLE at the model's distances; the snapshot keeps the
  terms and is written as version 2 when it holds them; the manifest records
  the options and force-field versions. `--ecc` is refused with another water
  model than TIP3P. The data files are unmodified copies of AmberTools 24.8
  `dat/leap` (public domain; `data/amber/PROVENANCE.md`).
- `glysys-energy` evaluates CMAP terms (component `cmap`) and virtual sites in
  `EnergyEvaluator` and `PbcForceField`. GlySys' dynamics engine does not
  integrate either yet: `glysys-md`, `SimulationSession` and the CPU
  integrators refuse a system with CMAP terms, virtual sites or water of another
  model than TIP3P ("prepared for export; run it in OpenMM, Amber or
  GROMACS").
- Fixed on the way: a later parameter file's improper now replaces an earlier
  one of the same atom types (ff19SB with nucleic acids, which loads
  `parm10.dat` after `parm19.dat`, wrote 417 impropers of 1AAY twice).

Checked against AmberTools 24.8 tleap on GlySys' own solvated systems: 52
systems (proteins, glycoproteins, lectin-glycan complexes, nucleic acids with
and without protein, glycans) in each of ff19SB + OPC, ff19SB + OPC3, ff14SB +
OPC and ff14SB + TIP3P, 13 in ff14SB + SPC/E and ff19SB + TIP4P-Ew: charges,
types, Lennard-Jones parameters, masses, and every bond, angle, torsion and
CMAP term identical in all 234; OpenMM energies of the two prmtops equal to
4e-7 kcal/mol for bonds, 1-4 and nonbonded terms and exactly for CMAP (angles
and proper torsions to 0.008 and 0.002 kcal/mol from tleap's degree
conversion; the impropers then differed in atom order, which the preparation
fixes above remove: rechecked on the final code for five systems in ff19SB +
OPC and ff14SB + TIP3P, every term equals tleap's). GROMACS 2025.4 and
2026.0 reproduce OpenMM's per-term energies of the same systems (CMAP to
4e-5 kcal/mol). A 200 ps OpenMM NPT run of an ff19SB + OPC glycoprotein holds
300.7 K with rigid OPC water; an OPC water box settles at 0.9991 g/mL.
Records in the paper notes (`ff19sb.md`).

### Dynamics

- Explicit-water BAOAB (the Langevin method; CPU and GPU) ran a constrained
  solute cold: its half-step SHAKE corrected the X-H bonds along the drifted
  bond, which drains the bonds' rotation. A glycan sat 60-70 K below its
  water and the GOTW glycan box 6-7 K below 300 K (NVT and NPT alike); the
  correction now runs along the bonds the drift starts from, as SETTLE,
  LF-middle and the leap-frog integrator do (the CPU NVE step too). BAOAB
  also reports the temperature of the velocities of the middle of the step:
  those it stores, after the closing half kick, read 1.8 K low for rigid
  water at 2 fs. Same box after both: 299.5 K (NVT) and 299.8 K (NPT,
  density 1.0089 g/mL, was 1.0116). Trajectories of BAOAB with a
  constrained solute change; checkpoints stay compatible.
- A leap-frog state taken right after a Parrinello-Rahman step is judged
  with that step's box scaling undone (the barostat scales the coordinates
  after the constraints), so a GPU batch may end on such a step while the
  box compresses fast.
- `glysys-md` observables report the temperature its frames report
  (`ExecutionSession::reported_kinetic_energy`).
- Implicit-solvent BAOAB (CPU and GPU) reports the temperature of the middle
  of its step as well (`CpuSimulation::reported_kinetic_energy`); a stiff
  harmonic mode at omega dt/2 = 0.3 read 272.5 K from the stored velocities,
  299.5 K now, in a 300 K bath.
- LF-middle Langevin takes NPT stages with the Monte Carlo barostat (explicit
  solvent, reaction field, on the CPU), OpenMM's usual NPT pairing. The
  dipeptide in 2,394 atoms (9 Å, dispersion correction, 300 K, 1 bar, a move
  every 25 steps) settles at 0.9993 ± 0.0014 g/mL over 200 ps; OpenMM
  8.6.1's LangevinMiddleIntegrator with its MonteCarloBarostat and the same
  model gives 0.9981 ± 0.0006 g/mL over 1 ns.
- The preparation minimiser moves no atom more than 0.1 Å per steepest-descent
  trial (GROMACS' default `emstep`), nor any coordinate more than 0.1 Å in an
  L-BFGS line search along a steepest-descent direction
  (`LbfgsConfig::max_coordinate_step`). Its trials moved atoms by 0.01-0.1
  times their gradient, several Å out of the strongest contacts of a
  clash-free box, and reached 5.4e4-2.9e12 kcal/mol on 20 solvated boxes
  (dipeptide, 1CRN, two GOTW glycans, 8-15 Å padding); now -46,000 to
  -2,080 kcal/mol, at most 259 above the start, with final energies within
  -0.35% and +0.19% of before after 500 iterations, for 20-40% more
  evaluations.
- Checkpoints written by earlier builds resume again: the dynamics
  checkpoints hash the `Debug` text of their system, and the new report and
  option fields (box contacts, density, hydrogen mass repartitioning) are left
  out of it while they hold the values an earlier build had.
- Energy conservation, measured (100 ps NVE at 2 fs, dipeptide in 2,394 atoms,
  9 Å cutoff): velocity Verlet with reaction field gains 0.015 kT per ns and
  degree of freedom, OpenMM 0.012 (Reference) and 0.017 (CPU, mixed) from
  the same state; that is the unswitched cutoff, in either engine. The
  leap-frog integrator with PME conserves energy (+0.0001 kT/ns/DOF with one
  centre-of-mass group, -0.001 without removal; OpenMM PME +0.00004), but
  the GOTW recipe removes the centre-of-mass motion of the water and of the
  solute separately (`comm-grps`), every 100 steps, and in NVE each removal
  takes the solute's centre-of-mass kinetic energy out of the system:
  -1.54 kT/ns/DOF on this box, and -0.196 on the 16,273-atom glycan box on
  the GPU, which gains +0.0078 with one group (OpenMM on that box: +0.030 in
  single and +0.0005 in mixed precision). GROMACS does the same; use one
  group to test energy conservation.
- An explicit GPU request (`glysys-md --backend vulkan`, Python
  `backend="gpu"`, `BackendPreference::Gpu`) refuses a protocol the GPU
  engine has no path for, naming it (`glysys_runtime::gpu_unsupported_reason`:
  restraints, Langevin NPT, Langevin with PME or with the dispersion
  correction, ...; error kind `UnsupportedModel`), as the runtime documents;
  it ran such protocols on the CPU with the reason only in `run.json`, for new
  runs and for checkpoints. `auto` still falls back, and `glysys-md` now
  prints one line saying why.
- Checkpoints take a longer schedule: `glysys_dynamics::explicit::reschedule`
  checks a state against its own schedule, lets only stage lengths and the
  frame interval change, and re-signs it. `glysys-md benchmark
  --starting-checkpoint` uses it, and so do the Python checkpoints (written
  with the planned schedule, restored open-ended): a leap-frog checkpoint
  failed "checkpoint chemistry fingerprint mismatch" in the benchmark, a
  glysys-md checkpoint in Python and a Python checkpoint in `glysys-md
  resume`. Fingerprints are unchanged.
- A checkpoint whose energy does not match the system says both energies.
- Large boxes: glysys-md read no snapshot above 256 MiB (about 0.74-0.92M
  atoms) and said only "invalid prepared-system snapshot"; native builds now
  read any size (WebAssembly builds keep the bound,
  `glysys::WASM_SNAPSHOT_LIMIT_BYTES`; `from_snapshot_json_limited` takes
  another), and every refusal says what failed. The export check, the
  writers' water loop and the rigid-water targets looked at every term of
  the system for each water; each is one pass now. The GPU constraint
  checks (X-H bonds, SETTLE) allow for the rounding of f32 positions far from
  the origin (a coordinate above 256 A is held to 1.5e-5 A, so a distance to
  5e-5 A, beyond their 2e-5 relative tolerance); such a box stopped on its
  first step ("GPU SETTLE position projection failed its geometry check").
  8EM4 (2,178,167 atoms) loads and runs on the CPU (20 minimisation
  iterations and 10 steps in 280 s on 4 threads) and on the GB10 (10 steps
  in 1.9 s after a 356 s set-up and CPU minimisation; 3.6 GB on the device).
- The leap-frog integrator's default coupling intervals are GROMACS' (2025,
  `nsttcouple = -1`, `nstpcouple = -1`): 100 steps, or the largest divisor of
  100 that leaves 20 steps per Nose–Hoover period and 200 per
  Parrinello–Rahman period (`glysys_dynamics::coupling::
  default_temperature_interval`, `default_pressure_interval`; grompp 2025.4
  gives the same on 27 time step and coupling time combinations). For the
  GOTW recipe (τ_T 1 ps, τ_p 5 ps) that is 25 and 10 steps at 2 fs, as
  before, and 10 and 5 steps at 4 fs, where GlySys used 12 and 10. With its
  own 4 fs intervals the pressure-ensemble check of a water box (400 bar
  apart) deviated by 6.7 sigma, with GROMACS' by 2.7 sigma (GROMACS 1.0).
  `glysys-md` writes the intervals into the protocol it resolves from .mdp
  files; intervals a file or protocol sets are kept. A leap-frog checkpoint
  of an earlier build whose protocol sets no interval resumes with these
  defaults.

### Hydrogen mass repartitioning and 4 fs steps

- `prepare --hmr [FACTOR]` (`mass_repartition_factor`, default off) gives
  every hydrogen FACTOR x 1.008 Da (3: 3.024 Da) and takes the difference
  from the heavy atom it is bonded to, as ParmEd's `HMassRepartition` does;
  water is left alone unless `--hmr-water` (`mass_repartition_water`) is
  given, which is GROMACS' rule. A heavy atom that would end up lighter than
  its hydrogens is refused. The masses are written to the prmtop, the GROMACS
  topology and the snapshot, and `manifest.json` records the options and a
  `mass_repartition` entry. On a 16,273-atom glycan box and on 1CRN the
  masses equal those of ParmEd 4.3.1 and of OpenMM 8.6.1's `hydrogenMass`
  exactly; without `--hmr` every output is byte for byte unchanged.
- Protocols take `massRepartitionFactor` and `massRepartitionWater`; the
  session repartitions its system before it builds an integrator, on a new
  run and on a resume, and the integrators refuse a system whose masses
  differ. `glysys-md run --hmr [FACTOR] [--hmr-water [true|false]]
  [--timestep-fs DT]` sets them for a new run, and `resolve-mdp` maps GROMACS'
  `mass-repartition-factor` (water included, as GROMACS applies it).
- Explicit-solvent protocols may ask for up to 4 fs; the engine allows more
  than 2 fs only for a box with constrained bonds to hydrogen whose hydrogens
  outside rigid water carry at least 3.024 Da. The GPU LF-middle integrator
  takes 4 fs. Implicit solvent stays at 2 fs.
- With the leap-frog Nose–Hoover recipe above 2 fs, water whose hydrogens
  keep 1.008 Da runs cold: on the glycan box at 4 fs it translates at
  298.1 K and rotates at 301.8 K (299.6 K and 300.3 K at 2 fs), and the box
  is 0.1% denser than at 2 fs; with the water repartitioned too the two are
  299.5 K and 300.5 K. `glysys-md run --hmr` therefore repartitions the water
  too for that integrator above 2 fs (GROMACS' rule) and leaves it alone
  otherwise (ParmEd's rule, which `prepare --hmr` keeps); `--hmr-water
  true|false` decides it explicitly, and `glysys-md` notes a leap-frog run
  above 2 fs with 1.008 Da water hydrogens.
- BAOAB holds the bath at 4 fs as at 2 fs with the BAOAB fix above (GOTW
  example box, 8,097 atoms, reaction field, 20 ps after 10 ps): reported
  299.8 K (CPU) and 299.0 K (GPU) at 2 fs, 299.9 K (CPU) and 299.3 K
  (GPU) at 4 fs with `--hmr`.

### GPU engine

- PME on the GPU transforms meshes of any size with prime factors 2, 3, 5
  and 7 (8 to 256 points per axis) and takes the protocol's mesh as it is;
  it rounded every axis up to a power of two before (a 7,714-atom glycan box:
  35 x 45 x 35 now, 64 x 64 x 64 before), so GPU runs now evaluate the same
  mesh as CPU runs. The splines are laid from the origin of the box frame,
  which matters for odd mesh sizes.
- The tiled pair kernel spreads a block's tiles over several workgroups
  (`PbcPacking::pair_list_splits`, chosen from the system size).
- Batched replicas (`docs/batched-replicas.md`): one resident evaluator holds
  R replicas of one system (own coordinates, velocities, box, thermostat and
  barostat variables, random words and status word each), and every
  dispatch covers all of them, the replica being the dispatch's z index. A
  single system's pipelines are compiled with the shader defaults (one
  replica), so its kernels are unchanged (device time per step of the
  7,714-atom box 206.9 µs against 207.2 µs before, interleaved). Pair lists
  are rebuilt per replica; boxes diverge per replica under NPT; a replica may
  run at its own temperature. Replica r of a batch is bitwise the same as
  that replica run alone with the same pair-kernel splits (GPU tests: PME NPT
  and reaction-field NVT leap-frog, LF-middle; and `glysys-md run --replicas
  3` against three single runs: identical checkpoints, frames and DCD), and
  no replica can change another (a replica started from a clash or a NaN
  reports its own status, the others are unchanged). On the GB10 the NVIDIA
  driver compiled identical shaders to other code after about 17 device
  contexts in one process (two single runs of a small box then differ in the
  last bit, before batching too); the GPU tests accept that much.
  `ResidentPbc::with_context_replicas`, `max_batch_replicas` (the device's
  buffer and binding limits: 240 replicas of the glycan box natively, 15 at
  WebGPU's default limits), `glysys_runtime::ReplicaBatchSession`. Device
  time per replica-step on a GB10 (shared with other jobs; per-stage minima,
  rebuilds amortised): 7,714 atoms 205 µs alone, 102 at 8 replicas, 93 at 16
  (2.2 times the throughput); 16,273 atoms 293 µs alone, 192-200 at 8-16
  (1.5 times). The pair kernel then sets the step. A 1 ns NPT run of 8
  batched replicas of the glycan box: every replica at 299.5-300.6 K,
  densities 1.0082-1.0099 g/mL (mean 1.0090; GROMACS 1.0089).
- `glysys-md run --replicas N` and `benchmark --replicas N` run the replicas
  batched when the protocol has a batched GPU form, as sessions sharing one
  device otherwise (`--replica-execution auto|batched|sessions`; a line says
  which). Each replica keeps its own `replica-NNN` directory and checkpoints,
  resumable alone or with `resume --replicas N`; a replica that fails stops
  alone. One preparation minimisation per batch
  (`ExplicitSimulation::new_replicas`). `--explicit-gpu-pair-splits`.
- The GPU stage profile writes timestamps between the dispatches of one pass
  and keeps per-step stage times (`take_gpu_stage_samples_us`).
- GPU readbacks record the transfer-to-host barrier wgpu 26 leaves out
  (`make_copies_host_visible`, Vulkan). Without it the host now and then read
  part or all of a snapshot from the staging buffer's previous contents: runs
  stopped with one water 0.5-2.2 Å off its geometry or every water's
  velocities off their constraints, while the device state was right. On the
  GB10 with other jobs on it: 6 of 30 example-box runs stopped without the
  barrier, none of 30 with it; a buffer stamped and read 20,000 times showed
  8 and 9 stale reads without it, 2 with the wait for the queue the
  readbacks did before (now removed), none with it.
- The tile engines flag an energy or force beyond the range of their
  fixed-point sums (2^31 kcal/mol) instead of returning a clamped or wrapped
  value: the explicit engine through its status word (GPU-scored
  minimisation of a freshly solvated box ended at 1e11-1e14 kcal/mol because
  of it), the implicit one through the LF-middle batch status.
- Metal on Apple targets and DX12 next to Vulkan on Windows (wgpu features);
  Linux keeps Vulkan alone. Compile-checked for aarch64-apple-darwin and
  x86_64-pc-windows-gnu, not run.

### Python package

- New `glysys` Python package (`crates/glysys-python`, PyO3 and maturin, one
  abi3 wheel for CPython 3.9+; outside the Cargo workspace, so `cargo test
  --workspace` needs no Python): `fix`, `inspect`, `prepare`, `load`,
  `fetch`; `System` with numpy arrays, bundle and Amber/GROMACS files,
  `energy`/`gradient` through `glysys-energy` and `to_openmm()`;
  `Simulation` around the `glysys-md` engine (CPU/GPU, protocols, GOTW
  `.mdp` recipes, numpy frames, v3 checkpoints) and `devices()`. Errors are
  Python exceptions with the residue at fault; long calls release the GIL.
  See `docs/python.md`.
- `prepare(hmr=..., hmr_water=...)` and `Simulation(hmr=..., hmr_water=...,
  timestep_fs=...)` as `prepare --hmr` and `glysys-md run --hmr`;
  `System.to_openmm(water="glysys")` gives GlySys' own water terms (H-O-H
  angle, no H-H spring) for comparisons with the GlySys energy, since the
  prmtop now holds TIP3P as tleap writes it.
- `Simulation(backend="gpu")` raises `SimulationError` (kind
  `unsupported-model`) at construction for a protocol the GPU engine cannot
  run, as documented; it ran on the CPU. `backend="auto"` falls back, and
  `sim.backend` and `sim.fallback_reason` say which engine runs and why.
- `ReplicaSimulation(system, replicas=N, seeds=None, ...)`: N replicas of one
  system batched on one GPU evaluator (`glysys_runtime::ReplicaBatchSession`),
  one `Trajectory` per replica, stopped replicas reported while the others go
  on, per-replica checkpoints in the single-run format.

## 0.1.2 - 2026-10-15

Everything since 0.1.1 (2026-09-24). The main additions are a
PDBFixer-equivalent structure fixer (`glysysbuilder fix`), small molecules
with OpenFF Sage 2.2.1 and AM1-BCC charges, DNA/RNA and structural metal ions
in `prepare`, and explicit-solvent dynamics with the GOTW (GROMACS) recipe,
particle-mesh Ewald with Nose-Hoover and Parrinello-Rahman coupling, on the
CPU and resident on the GPU. GlySys now builds against crabWURCS 0.3.3.

Output changes (the same input can give different files than 0.1.1):

- Ion counts follow SLTCAP and ions are spread through the solvent with
  `--seed` selecting the placement.
- GROMACS topologies write 1-4 pairs with their own scale factors
  (function 2) and exclude water hydrogens from each other.
- 1-4 interactions across five-membered rings are excluded as in tleap.
- Glycans in the preparation report are read from the coordinates
  (crabWURCS 0.3.3), and their GLYCAM names carry the reducing end.

### Changes

- crabWURCS 0.3.3 (tag `v0.3.3`). The glycans of the report are read from
  the coordinates: every residue whose atoms form a sugar ring is a sugar
  whatever it is called, and its configuration, anomer and substituents are
  those of its atoms, with the residue name used only where the atoms cannot
  tell. The report changes where a file's residue names and atoms disagree:
  GLYCAM-coded L-iduronic acid is `LIdopA` (was `DIdopA`), an `NDG`-named
  Asn-linked GlcNAc reads `b` (`example/glycoprotein.pdb`), and a GlycoShape
  Level 1 file whose reducing residue keeps the other anomer's code reads the
  anomer of its atoms. Glycans that were split at a residue crabWURCS did not
  know as a sugar (`RHM`, GLYCAM letter codes, `SO3`) are one glycan, with
  the attachment site of its root. GLYCAM-coded and wwPDB-coded files of the
  same structure now give the same glycans.
- crabWURCS 0.3.2 (tag `v0.3.2`). The GLYCAM name of a glycan in the report
  carries its reducing end when the structure declares it (`DGlcpNAcb1-OH`,
  was `DGlcpNAc`), lists substituents the GLYCAM way (`DNeup5Ac[9A]`,
  `DGalp[3S,6S]`), names furanoses and non-default configurations
  (`LAraf`, `DGalf`, `LTalp`) and the configuration of N-sulfated
  glucosamine (`DGlcpNS`). The WURCS of the report is unchanged. crabWURCS
  0.3.2 trims the records it hands to its PDB parser, which rejects an atom
  record that ends before the element columns, so GlySys now writes the
  element it reads for an atom into the view of the file crabWURCS receives
  when the input leaves those columns blank; before, padding the line was
  enough.
- Ions are spread through the solvent. Each ion replaces a water taken in a
  seeded pseudo-random order, at least 5 Å from the solute and from every
  other ion (by the minimum image). Ions used to go where the solute's own
  electrostatic potential was lowest (sodium) or highest (chloride), without
  the potential of the ions already placed: around a charged solute every
  counter-ion started on its surface and every co-ion in one cluster in the
  far corner of the box (17 chloride ions 4.6 Å apart for a glycan of charge
  −4). The numbers of ions are unchanged; `--seed` now selects the placement.
- The GOTW recipe runs on the GPU: particle-mesh Ewald (direct-space term in
  the tile kernel, reciprocal space on a mesh transformed on the device,
  corrections for excluded pairs), and the leap-frog integrator with
  Nose–Hoover and Parrinello–Rahman coupling, the pressure from the atomic
  virial with constraint forces, and center-of-mass removal per group, all
  resident on the device (`glysys-md run --backend vulkan --gromacs-mdp ...`).
  The device follows the CPU integrator step for step (box, pressure and
  thermostat variables to 4-6 digits over 200 steps on the same mesh).
  Molecules are wrapped into the box on the device, so a long run keeps
  single-precision bond lengths. `pmeGrid` in a protocol sets the PME mesh
  (GROMACS `fourier-nx/ny/nz`); the device rounds each axis up to a power of
  two.
- Ion counts follow SLTCAP (Schmit et al., J. Chem. Theory Comput. 2018, 14,
  1823). The salt is counted from the water molecules of the box (N0 pairs at
  the requested concentration) and a solute of charge Q gets
  sqrt(N0² + Q²/4) ∓ Q/2 ions of each sign, so the box matches a bath of that
  concentration. Preparation used to neutralize the solute and then add one
  pair per volume of the box as built, which gave about 10% more salt than
  asked for (the box is built slightly under liquid density and holds the
  solute too) and more again around a charged solute: a glycan of charge −4
  in 5,291 waters at 0.2 M now gets 21 Na⁺ and 17 Cl⁻ instead of 25 and 21.
  A neutral solute gets N0 pairs; without salt only the neutralizing
  counter-ions are added, as before.
- Explicit-solvent dynamics on the CPU gains what the GOTW (GROMACS) recipe
  uses: smooth particle-mesh Ewald electrostatics (`glysys_energy::pme`, a PME
  mode of the cluster-pair kernel), Nose–Hoover temperature coupling per group
  and isotropic Parrinello–Rahman pressure coupling in a leap-frog integrator
  that follows GROMACS' `md`, with center-of-mass motion removed per group.
  Checked against OpenMM (PME energies and forces) and GROMACS (thermostat
  response, density).
- `glysys-md --gromacs-mdp` can be given once per file: a minimisation and one
  stage per dynamics file. `--trajectory dcd`, `--trajectory-atoms solute` and
  `--checkpoint-ps` write compact output for long runs.
- GROMACS topology: 1-4 pairs carry their own scale factors (function 2).
  They were written with function 1, so GROMACS applied the ff14SB factors
  (Lennard-Jones 0.5, electrostatics 1/1.2) to GLYCAM06 pairs, which are not
  scaled. The Amber files and the native engines were not affected. The
  hydrogens of a water are now excluded from each other as well.
- Faster explicit CPU steps: force buffers combined over the slots a chunk
  writes, pair lists kept across small box changes and rebuilt faster, SETTLE
  solved in place, step buffers reused.
- The preparation report lists a branched GLYCAM-Web glycan (letter-coded
  branch residues written as ATOM records) as one glycan.
- A barostat pressure computed from forces takes the virial of the truncated
  Lennard-Jones tail (`PbcForceField::dispersion_pressure_coefficient`).

- Add `glysysbuilder fix` / `StructureFixer`, a PDBFixer-equivalent structure
  repair: alternate-location and microheterogeneity resolution, modified-residue
  replacement (MODRES, PDBFixer table, CCD parents), missing-residue modelling
  from REMARK 465 or SEQRES with loop closure and terminal growth, missing
  heavy-atom reconstruction with clash relief, pH-dependent protonation
  (disulfides, metal sites, histidine tautomers, glycosylated residues), and
  hydrogens for proteins, nucleic acids, glycans, waters and CCD-defined
  ligands, with a JSON report of every change.
- Add Amber OL15 DNA and OL3 RNA residue templates (used by the fixer).
- PDB reading: hybrid-36 serials and residue numbers, duplicate serials,
  microheterogeneous residues, TER-separated segments, element inference for
  two-letter elements, and REMARK 465/SEQRES/MODRES records.
- Add the `benchmarks/fixer` comparison with OpenMM PDBFixer.
- `prepare` parameterizes small molecules with OpenFF Sage 2.2.1 and AM1-BCC
  charges (SMIRKS/SMARTS engine, MDL and AM1-BCC aromaticity, a native AM1
  implementation), validated against the OpenFF Toolkit, AmberTools and
  OpenFF Interchange.
- `prepare` supports DNA/RNA (OL15/OL3), keeps structural divalent metal ions
  (Li/Merz 12-6), caps chain breaks, honours protonation states written as
  hydrogens (e.g. by `fix`), infers undeclared glycosidic and N/O-glycan
  bonds, represents free reducing sugars with GLYCAM's ROH, and names the
  residues responsible for a fractional total charge.
- `prepare --fix` / `BuildOptions::repair` repairs the input first;
  `SystemBuilder::component_requests` lists the CCD definitions it can use.
- Add `ParameterizedSystem::solute` (the solvated system's dry solute).
- The aligned heavy-atom RMSD of a trajectory frame is taken over the solute
  only (`analysis::rmsd_atoms`): water and single-atom ions are left out. In a
  water box it used to measure the solvent's diffusion. Add
  `ParameterizedSystem::solute_atom_count`.
- Fix a data race in the tiled explicit kernels that made them wrong on Metal
  (Safari): the sorted slots of four atoms shared one `vec4` and were stored
  one component at a time, so slots were lost, far exclusions (disulfides,
  glycan and other inter-residue links) were not applied, and bonded atoms
  repelled each other. Each atom now has its own element. Other devices were
  not affected.
- In a browser, `GpuContext::uncaptured_errors` keeps what the device raised
  outside an error scope (a shader the browser's compiler rejected leaves an
  invalid pipeline whose passes silently do nothing).
- Add `glysys_gpu::selftest::bit_patterns`: a device self-test that copies
  integer bit patterns through float lanes the way the kernels do (buffer
  loads, rebuilt locals, workgroup memory, `select`, store and rewrite) and
  reports the ones that come back different.
- A failed solute constraint on the GPU names its constraint group and says
  when the reported error is saturated; the group index no longer spills into
  the error kind for solutes with more than 4,095 groups.
- The no-cutoff energy no longer allocates every atom pair (large systems
  ran out of memory, notably in WebAssembly) and is about twice as fast,
  with bit-identical results.
- Fix 1-4 interactions for atoms that are also 1-3 neighbours across a
  five-membered ring (proline, histidine, tryptophan, furanoses, nucleic-acid
  sugars): they are now excluded as in tleap, in the Amber and GROMACS writers
  and in the CPU and GPU energy code.
- Explicit GPU dynamics use a new tiled nonbonded engine by default
  (`PbcKernel::Tiles`): Hilbert-ordered 32-atom blocks with bounding-box tile
  lists rebuilt on the GPU, full-list tiles without atomics, and deterministic
  64-bit fixed-point bonded/energy accumulation. Integration packets are
  encoded in one compute pass with up to two in flight, and energies are
  evaluated only on each packet's final step. The CSR and fixed-row kernels stay selectable
  through `ResidentPbc::with_context_kernel`; `with_context_variant(true)`
  still selects fixed rows.
- Implicit GPU LF-middle dynamics use 32×32 OBC2 tiles for Born radii, their
  adjoints and forces, with per-term bonded forces.
- `GpuContext` turns off wgpu's indirect-dispatch validation, which re-encoded
  every indirect dispatch on native backends (browsers validate on their own).
- CPU explicit dynamics evaluate reaction-field nonbonded forces with an f32
  8-atom cluster-pair engine (explicit AVX2 with a bit-identical portable
  fallback, reused Verlet cluster lists); SETTLE and the LF-middle updates run
  in parallel, and unobserved steps skip energies.
- CPU implicit dynamics evaluate the no-cutoff Lennard-Jones/Coulomb and OBC2
  forces with an f32 engine (AVX2 with a bit-identical portable fallback;
  results do not depend on the thread count). Set
  `GLYSYS_CPU_REFERENCE_PAIRS` to use the f64 reference forces in dynamics.
- Torsion gradients use the closed-form expression instead of dual numbers
  (same angle bits, gradients equal to ~1e-9), roughly halving bonded cost.
- Implicit checkpoint restore compares forces with a scale-aware tolerance, so
  single-precision GPU checkpoints restore.
- `benchmarks/openmm_1crn_dynamics.py` accepts `--allow-unpinned-openmm` and
  the CUDA platform (mixed precision); `aggregate_1crn_replicas.py` accepts
  `--expected-backend CPU`; `openmm_force_snapshot.py` and
  `compare_force_snapshots.py` accept `--allow-unpinned-openmm`.
- crabWURCS is now taken from its GitHub repository at a release tag instead
  of a sibling `../crabWURCS` checkout, so clean clones and CI build without
  it; the published crates depend on the matching crabwurcs release on
  crates.io (0.3.3 for this release).
- Add `benchmarks/openmm_replica_control.py` (the replica-aggregation gate
  applied to two independent replica sets, e.g. OpenMM against OpenMM) and the
  1 ns explicit validation protocol
  `benchmarks/dynamics/1crn-explicit-lf-middle-2fs-1ns-validation.json`.

### Earlier in this cycle (2026-09-25)

- Add explicit LF-middle NVT integration, hydrogen-bond constraints, and v3
  checkpoint velocity-convention validation while preserving legacy BAOAB
  checkpoint behavior.
- Add native benchmark controls, output-boundary scheduling, scalar-only
  thermodynamic observations, and GPU execution/readback diagnostics.
- Improve resident explicit/implicit GPU execution and explicit neighbor/force
  evaluation; add WASM-compatible RNG dependencies for browser builds.
- Add reproducible 1CRN OpenMM comparison and trajectory-validation scripts.

### Validation status (2026-09-25, LF-middle integrator)

The full explicit 1CRN GPU run completed 0.308 ns at 2 fs without CPU fallback,
and the tested initial-state energy/force comparisons passed. The independent
production-statistics check did not meet its predeclared margins (temperature
mean difference 3.86 K; potential-energy mean difference 0.00891 kcal/mol per
atom). Treat dynamics as experimental and do not interpret this release as
OpenMM-equivalent. The latest short explicit GPU benchmark median was 219.77
ns/day versus 600.53 ns/day for OpenMM 8.1.1 OpenCL mixed precision.
