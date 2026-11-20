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
