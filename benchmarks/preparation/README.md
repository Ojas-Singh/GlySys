# Preparation benchmarks

Scripts behind the preparation results of the GlySys paper: from a raw PDB
entry to a parameterized system, checked against independent tools. Every
script documents its rules in its docstring; data and results stay outside
the repository. `R` below is the results directory, `BIN` the
`glysysbuilder` under test.

Environments used (aarch64, conda-forge via micromamba): AmberTools 24.8 +
OpenMM 8.6.1 + PDBFixer 1.12 + ParmEd 4.3.1 + gemmi (`AMBER`), OpenFF
Toolkit 0.19 + RDKit (`OPENFF`), GROMACS 2025.4. The Amber force-field files
GlySys embeds are byte-identical to AmberTools 24.8's `dat/leap` copies (see
`data/amber/CHECKSUMS.sha256`). Clashscores use the Richardson lab's
`probe` built from github.com/rlabduke/probe.

```console
# CCD copy used offline by every GlySys run
python3 ccd_tools.py split R/ccd/components.cif.gz R/ccd/cache
python3 ccd_tools.py saccharides R/ccd/components.cif.gz R/ccd/saccharides.json

# 1. every PDB entry with a carbohydrate (random order; any prefix is a uniform sample)
python3 pdbwide_list.py --out R/pdbwide/entries.json --lectins /data/projects/sugarglider/build/sites.tsv
python3 pdbwide_run.py --entries R/pdbwide/entries.json --results R/pdbwide/dry.jsonl --glysys BIN \
    --ccd-cache R/ccd/cache --saccharides R/ccd/saccharides.json --pdb-dir R/pdbwide/pdb --set lectins
python3 pdbwide_run.py ... --set order                      # then the random order
python3 pdbwide_run.py ... --results R/pdbwide/solvated.jsonl --set order --limit 500 --solvated
python3 pdbwide_summary.py --entries R/pdbwide/entries.json --results R/pdbwide/dry.jsonl \
    --saccharides R/ccd/saccharides.json --pdb-dir R/pdbwide/pdb --out R/pdbwide/summary \
    --solvated R/pdbwide/solvated.jsonl

python3 pdbwide_inspect.py --entries R/pdbwide/entries.json --glysys BIN --saccharides R/ccd/saccharides.json \
    --pdb-dir R/pdbwide/pdb --out R/inspect/order.jsonl --limit 6000           # per-residue GLYCAM reading
python3 defect_retest.py --mode ligands-last --results R/pdbwide/dry.jsonl ... --match "covalently bound" "no small-molecule bond"
python3 defect_retest.py --mode fixed-no-metal-links --results R/pdbwide/dry.jsonl ... --match "not within tolerance" ...
python3 defect_table.py --entries R/pdbwide/entries.json --results R/pdbwide/dry.jsonl --saccharides R/ccd/saccharides.json \
    --pdb-dir R/pdbwide/pdb --retest-ligands R/retest/ligands_last.jsonl --retest-metal R/retest/no_metal_links.jsonl --out R/defects

# 2. carbohydrate reading against deposited names and coordinates
AMBER/bin/python carb_check.py --dry R/pdbwide/dry.jsonl --pdb-dir R/pdbwide/pdb --ccd-cache R/ccd/cache \
    --saccharides R/ccd/saccharides.json --entries R/pdbwide/entries.json --set order --out R/carb/order

# 3. parameter parity with tleap
python3 parity_spec.py --glycoshape GLYCOSHAPE_DIR --pdb-dir R/pdbwide/pdb --dry R/pdbwide/dry.jsonl \
    --entries R/pdbwide/entries.json --census CENSUS.csv --out R/parity/spec.json
AMBER/bin/python parity.py build --spec R/parity/spec.json --out R/parity/systems --glysys BIN \
    --glysys-data ../../data/amber --amberhome AMBER --ccd-cache R/ccd/cache
AMBER/bin/python parity.py compare --spec R/parity/spec.json --out R/parity/systems --report R/parity/parity

# 4. raw entry to glycoprotein system with other tools
python3 baselines.py sample --census CENSUS.csv --entries R/pdbwide/entries.json --n 200 --out R/baselines/sample.json
python3 baselines.py run --sample R/baselines/sample.json --out R/baselines --cache R/pdbwide/pdb \
    --saccharides R/ccd/saccharides.json --tool amber --amberhome AMBER        # also: openmm, gromacs, glysys
python3 baselines.py summarize --sample R/baselines/sample.json --out R/baselines

# 5. structure repair on 330 entries
python3 fixer_extended.py sample --out R/fixer/sample.json
python3 fixer_extended.py run --sample R/fixer/sample.json --out R/fixer --cache R/pdbwide/pdb --glysys BIN \
    --ccd-cache R/ccd/cache --python AMBER/bin/python --probe PROBE
python3 fixer_extended.py rescore --out R/fixer --probe PROBE           # clashscore with X-H set to nuclear lengths
python3 fixer_extended.py summarize --sample R/fixer/sample.json --out R/fixer

# 6. generic force field on 1,000 CCD components
python3 sage_check.py sample --ccd-cache R/ccd/cache --out R/sage/sample.json
python3 sage_check.py glysys --sample R/sage/sample.json --ccd-cache R/ccd/cache --glysys BIN --out R/sage
OPENFF/bin/python sage_check.py openff --sample R/sage/sample.json --ccd-cache R/ccd/cache --out R/sage
python3 sage_check.py antechamber --sample R/sage/sample.json --ccd-cache R/ccd/cache --amberhome AMBER --out R/sage
AMBER/bin/python sage_check.py compare --sample R/sage/sample.json --out R/sage
```

## Final run on the merged tree (mmCIF input, both missing-residue modes, force-field x water parity, entry to MD)

```console
# 1. PDB-wide, entries without a PDB-format file from their mmCIF file
python3 pdbwide_run.py --entries R/pdbwide/entries.json --results F/dry.jsonl --glysys BIN --ccd-cache R/ccd/cache \
    --saccharides R/ccd/saccharides.json --pdb-dir R/pdbwide/pdb --cif-dir F/cif --set lectins   # then --set order --limit 5137
python3 pdbwide_run.py ... --results F/twostep_all.jsonl --set order --limit 1000 --two-step-fix="--missing-residues all"
python3 pdbwide_final.py --entries R/pdbwide/entries.json --saccharides R/ccd/saccharides.json --pdb-dir R/pdbwide/pdb \
    --census CENSUS.csv --final F/dry.jsonl --solvated F/solvated.jsonl --run OLD=old.jsonl ... --out F/summary
AMBER/bin/python carb_check.py --dry F/dry.jsonl ... --cif-dir F/cif --set order --out F/carb/order

# 3. tleap parity per protein force field and water model
AMBER/bin/python ffparity.py build --spec spec.json --out runs --combo ff19sb-opc --glysys BIN --glysys-data ../../data/amber \
    --amberhome AMBER --ccd-cache R/ccd/cache
AMBER/bin/python ffparity.py compare --spec spec.json --out runs --combo ff19sb-opc
AMBER/bin/python ffreport.py runs ff19sb-opc ff19sb-opc3 ff14sb-opc ff14sb-tip3p ff14sb-spce ff19sb-tip4pew > report.md

# 5. fixer with an option set: --glysys-args "--missing-residues all", or one tool only: --tools glysys

# 7. one entry per kind of system, from the raw entry to dynamics
python3 entry_to_simulation.py select --entries R/pdbwide/entries.json --dry F/dry.jsonl --census CENSUS.csv \
    --ccd-cache R/ccd/cache --max-dry-atoms 4000 --out selection.json
python3 entry_to_simulation.py prepare --selection selection.json --out runs --glysys BIN --ccd-cache R/ccd/cache \
    --pdb-dir R/pdbwide/pdb --cif-dir F/cif
python3 entry_to_simulation.py md --selection selection.json --out runs --glysys-md GLYSYS_MD --mdp MIN NVT NPT PROD --threads 8
AMBER/bin/python entry_to_simulation.py openmm --selection selection.json --out runs --ps 1
python3 entry_to_simulation.py grompp --selection selection.json --out runs --gmx GMX
python3 entry_to_simulation.py summarize --selection selection.json --out runs
```

## C-mannosylated tryptophan (TRC, ChA)

```console
# 1. the entries: RCSB search (UniProt C-linked (Man) accessions, text, sequence motif, non-polymer MAN/BMA), struct_conn, coordinates
python3 cman_survey.py candidates --out S && python3 cman_survey.py verify --out S
AMBER/bin/python cman_survey.py coordinates --out S      # then S/final_list.json = the union of S/entries.json and S/entries_by_coordinates.json
python3 cman_survey.py run --out S --glysys BIN --ccd-cache R/ccd/cache      # prepare --fix --no-water on each entry -> S/runs.json

# 2. test peptides (tleap + the library's pose + OpenMM minimization) and tleap parity
AMBER/bin/python cman_peptide.py --out P/capped --amberhome AMBER --data ../../data/amber        # --uncapped for NALA-ALA-TRC-ALA-CALA
AMBER/bin/python cman_parity.py build --name NAME --input P/capped/relaxed.pdb --out OUT --glysys BIN \
    --glysys-data /abs/path/to/data/amber --amberhome AMBER --fix --ff ff14sb|ff19sb --ccd-cache R/ccd/cache   # --frcmod full: the whole file
AMBER/bin/python cman_parity.py compare --name NAME --out OUT

# 3. rings and dynamics: Cremer-Pople puckering, glysys-md run summary, OpenMM from the prmtop
AMBER/bin/python ring_pucker.py FILE.pdb
MD/bin/python cman_md_summary.py RUN_DIR --out summary.json        # RUN_DIR of `glysys-md run ... --trajectory dcd --trajectory-atoms solute`
AMBER/bin/python openmm_cman.py PREPARED_DIR --ps 20 --platform CPU --out openmm.json

# 4. outputs of systems without C-mannose, byte for byte, between two builds
python3 identity_check.py --old OLD_BIN --new NEW_BIN --out OUT --ccd-cache R/ccd/cache --list spec.json
```
