# Amber force-field data provenance

These files are an unmodified subset of AmberTools 23.6 `dat/leap`, copied
from the conda-forge `ambertools-23.6` package. AmberTools states that the
force-field parameter files under `dat/leap` have been placed in the public
domain by their authors.

The subset supplies:

- Amber ff14SB amino-acid residue templates and parameters
- GLYCAM06j-1 carbohydrate and glycosylated-amino-acid templates/parameters
- TIP3P solvent geometry and parameters
- Joung-Chetham monovalent TIP3P ion parameters
- Li-Merz 12-6 divalent/trivalent/tetravalent TIP3P ion parameters
  (`frcmod.ions234lm_126_tip3p`), used for Mg2+, Ca2+, Zn2+ and other
  structural metal ions kept by `prepare`
- Amber OL15 DNA (`DNA.OL15.lib`) and OL3 RNA (`RNA.lib`) residue templates,
  used by the structure fixer for nucleic-acid atoms and hydrogens, and the
  OL15 DNA parameter modifications (`frcmod.DNA.OL15`) used by `prepare`

Files remain in their native Amber formats so their provenance is auditable
and the Rust parsers can be tested against the original source representation.

## ff19SB and the other water models (AmberTools 24.8)

These files are unmodified copies of AmberTools 24.8 `dat/leap`, from the
conda-forge `ambertools-24.8` package (linux-aarch64). Its `LICENSE` states:
"The force field parameter files in the "../dat/leap" subdirectory have been
placed in the public domain by their authors." The 18 files of the AmberTools
23.6 subset above are byte-identical in AmberTools 24.8.

- `parm/parm19.dat`, `parm/frcmod.ff19SB` (with the 16 residue-specific
  CMAP grids) and `lib/amino19.lib`: what `leaprc.protein.ff19SB` loads, with
  `aminont12.lib` and `aminoct12.lib` from the subset above (ff19SB keeps the
  ff14SB termini)
- `parm/frcmod.opc`, `parm/frcmod.ionslm_126_opc` and `lib/opcbox.off`
  (`leaprc.water.opc`: OPC, Li/Merz 12-6 ions for OPC, HFE set for monovalent
  and CM set for multivalent ions)
- `parm/frcmod.opc3`, `parm/frcmod.ionslm_126_opc3` and `lib/opc3box.off`
  (`leaprc.water.opc3`)
- `parm/frcmod.spce`, `parm/frcmod.ionsjc_spce`,
  `parm/frcmod.ions234lm_126_spce` and `lib/spcebox.off` (`leaprc.water.spce`)
- `parm/frcmod.tip4pew`, `parm/frcmod.ionsjc_tip4pew`,
  `parm/frcmod.ions234lm_126_tip4pew` and `lib/tip4pewbox.off`
  (`leaprc.water.tip4pew`)

The water residues of `solvents.lib` (OPC, OP3, SPC, T4E), which these leaprc
files also load, hold the same atoms, types and charges as the waters of the
box files, so `solvents.lib` (3.3 MB) is not copied. Two of the boxes are not
what their names say: `spcebox.off` holds the coordinates of `tip3pbox.off`
(TIP3P geometry; constraints give the waters SPC/E's at the first step, as
with tleap's own SPC/E boxes), and `tip4pewbox.off` places its extra points
0.150 Å from the oxygen (TIP4P) where TIP4P-Ew puts them at 0.125 Å, and two
of its waters overlap across the faces of its box (closest pair 1.27 Å by the
minimum image). GlySys places every extra point from its own water's
geometry, and removes the overlapping water as it removes those at the seams
of the tiling.


## GLYCAM-Web additions

`lib/GLYCAM_06k_gmml2_additions.lib` holds the entries of GLYCAM-Web's
library `GLYCAM_06k_gmml2.lib` (GLYCAM-Web/gmml, `dat/CurrentParams`, commit
`4e4184a4`, 2024-06-28, sha256 `ce2df67c…`) that GLYCAM06j-1 lacks, plus three
entries that correct GLYCAM06j-1: `3dR` (methyl hydrogens typed `Hc`), `4AE`
(06j-1 bonds H5, O5 and C6 to themselves) and `WdR` (06j-1 bonds O3 to C2).
The 1,474 other residues both files hold are identical. Entries are copied
unmodified by `scripts/data/extract_glycam_gmml2.py`, which checks the source
checksum. The GMML repository is licensed LGPL-3.0, unlike the AmberTools
files above; this matters for the commercial licence route.

GlySys never chooses a template that GLYCAM_06j.dat does not parameterize
completely (atom types, bonds, angles, torsions); 48 are excluded this way,
among them the L-IdoA ring conformers typed `CG`/`OS`/`OH`, the ammonium
(`N3`) and protonated-acid forms, and the GAG Delta-4,5 uronates.

Library coordinates that contradict the residue they name, found by reading
every template with crabWURCS: GLYCAM-Web's galactofuranoses (`xLU`, `xLD`)
have C5 inverted (L-altro), and `xYn` (named beta-D-GlcpN, charged unlike
`xYN`) is built alpha. These centres do not decide the residue and are
reported when an input follows them (`carbohydrate::LIBRARY_STEREO_ERRORS`).


## C-mannosylated tryptophan (the authors' laboratory)

These parameters were developed in the authors' laboratory and are distributed
under this repository's licence (AGPL-3.0-only, with the commercial-licence
option of `COMMERCIAL-LICENSE.md`), unlike the AmberTools files above. They
build on ff14SB and GLYCAM06j-1, whose terms they restate.

Two files are copied unmodified:

| file | sha256 | holds |
|---|---|---|
| `lib/cman_trp.lib` | `ba07aefd810e8109b334cb7c67b2b19d10e20ac88872b384690f4f4a87335526` | OFF units `TRC` and `ChA` |
| `parm/frcmod.cman_trp` | `26f480e570ce6ddbba32fc11707453bed3fad77f1b2ef0e1303d14bc50b50bc2` | frcmod, title "Force field parameters from C-man_trp.prmtop" |

- `TRC` is ff14SB's tryptophan without HD1: its CD1 (type `CW`) is the atom
  that bonds to the sugar, head N and tail C as in `amino12.lib`, all atoms,
  types and charges equal to `TRP`'s except that HD1 (type H4, charge 0.2062)
  is absent, so the residue sums to -0.2062. It has no N- or C-terminal form.
- `ChA` is the alpha-D-mannopyranosyl residue whose C1 bonds to CD1: GLYCAM
  06j-1's `0MA` (same atoms, names, types and order; `H1` on C1 typed `H2`,
  other C-H hydrogens `H1`, charge 0 on hydrogens bonded to carbon as GLYCAM
  has them) with the charge of C1 0.4452 instead of 0.4330, so it sums to
  +0.2062, which makes the pair neutral. It has no head or tail atom: the
  C1-CD1 bond is made by `bond` in LEaP, here by the link between the two
  residues.
- The frcmod is a ParmEd-style dump of that prmtop (IDIVF 1, the barrier per
  term, SCEE/SCNB on every torsion line) and restates ff14SB and GLYCAM06j-1
  terms. GlySys loads **only the lines that hold the bond CW-Cg as two bonded
  atoms** (`forcefield::linkage_lines`): 1 bond (`Cg-CW` 321.0 kcal/mol/A^2,
  1.516 A), 5 angles (`C*-CW-Cg`, `CW-Cg-Cg`, `CW-Cg-Os`, `NA-CW-Cg`,
  `CW-Cg-H2`), 14 torsions (four of them, with CT-C*, CB-C*, CN-NA, H-NA on
  the CW side, equal what ff14SB's wildcard torsions `X-C*-CW-X` and
  `X-CW-NA-X` give) and 1 improper (`C*-NA-CW-Cg`). They are the only terms
  with the pair `CW`-`Cg`, which no other residue combination produces, so
  loading them changes no system without a C-mannosylated tryptophan.
- The other lines (24 bonds, 42 angles, 64 torsions, 7 impropers, 20 masses,
  20 Lennard-Jones types) restate ff14SB/GLYCAM06j-1 and are not loaded. A test
  (`cman_frcmod_other_lines_restate_the_base_parameters`) compares each with
  the embedded parameters, ff14SB and ff19SB: all are identical except
  (a) the torsion `O-C-CX-H1`, which the file gives as three terms of zero
  (n = 1, 2, 3) where ff14SB and ff19SB give 0.8 (n = 1), 0.0 (n = 2) and 0.08
  (n = 3, phase 180), and (b) six impropers (`CA-CB-CN-NA`, `C*-CA-CB-CN`,
  `CN-CW-NA-H`, `CA-CN-CA-HA`, `CA-CA-CA-HA`, `CA-CB-CA-HA`) that have
  ff14SB's parameters on a line with the outer atoms in another order, or on
  the wildcard line, so that loading them would change the atom order tleap
  writes for every tryptophan. Neither is part of the link, and the file's
  zeros look like three terms of one pattern collapsed when the frcmod was
  written; ff14SB's values are kept.
- The atom types are GLYCAM06j-1's (`Cg`, `Os`, `Oh`, `Ho`, `H1`, `H2`) and
  ff14SB's, so no atom type is added.
