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
