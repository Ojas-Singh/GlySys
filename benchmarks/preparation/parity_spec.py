#!/usr/bin/env python3
"""Choose the systems of the tleap parity benchmark (parity.py) by fixed rules.

    parity_spec.py --glycoshape DIR --pdb-dir DIR --dry RUN.jsonl --entries entries.json \
        --census entries.csv --out spec.json

* free glycans: every GlycoShape `topology.pdb` (GLYCAM-named, all hydrogens)
  under --glycoshape, one per glycan;
* glycoproteins: the first 15 entries, in the random order of
  pdbwide_list.py, that are in the glycosylation census, that GlySys prepared
  in the PDB-wide run (pdbwide_run.py) with no residue on the generic force
  field and no more than 20,000 atoms;
* lectin-glycan complexes: the first 10 such entries of the SugarGLIDER
  reference set that are not in the glycosylation census;
* proteins and nucleic acids: fixed lists of classic entries (no ligands)
  from the fixer benchmark and the nucleic-acid literature.
"""
import argparse
import csv
import json
from pathlib import Path

PROTEINS = ["1CRN", "1UBQ", "1PGA", "6LYZ", "1EJG", "1L2Y", "1D3Z", "1A62", "132L", "1CA2", "2PTC"]
NUCLEIC = ["1BNA", "355D", "1AAY", "1RNA", "1D66", "3BSE"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--glycoshape", required=True)
    parser.add_argument("--pdb-dir", required=True, help="raw PDB files (ID.pdb.gz), shared with pdbwide_run.py")
    parser.add_argument("--dry", required=True)
    parser.add_argument("--entries", required=True)
    parser.add_argument("--census", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--glycoproteins", type=int, default=15)
    parser.add_argument("--lectins", type=int, default=10)
    parser.add_argument("--max-atoms", type=int, default=20000)
    args = parser.parse_args()
    systems = []
    seen = set()
    for path in sorted(Path(args.glycoshape).rglob("topology.pdb")):
        name = path.parent.name
        if name in seen:
            continue
        seen.add(name)
        systems.append({"name": f"glycan_{len(seen):03d}", "kind": "glycan", "glycan": name, "source": str(path)})
    entries = json.loads(Path(args.entries).read_text())
    with open(args.census) as handle:
        census = {row["entry"] for row in csv.DictReader(handle)}
    results = {}
    for line in Path(args.dry).read_text().splitlines():
        row = json.loads(line)
        results[row["id"]] = row

    def eligible(pdb_id):
        row = results.get(pdb_id)
        return (row is not None and row["status"] == "ok" and not row["result"]["sage_residues"]
                and row["result"]["total_atoms"] <= args.max_atoms)

    glycoproteins = [i for i in entries["order"] if i in census and eligible(i)][:args.glycoproteins]
    lectin_set = set(entries["lectin_reference_entries"])
    lectins = [i for i in entries["order"] if i in lectin_set and i not in census and eligible(i)][:args.lectins]
    for kind, ids in (("glycoprotein", glycoproteins), ("lectin", lectins), ("protein", PROTEINS), ("nucleic", NUCLEIC)):
        for pdb_id in ids:
            systems.append({"name": f"{kind}_{pdb_id}", "kind": kind, "pdb_id": pdb_id,
                            "source": str(Path(args.pdb_dir) / f"{pdb_id}.pdb.gz"), "fix": True})
    Path(args.out).write_text(json.dumps({"rules": __doc__, "systems": systems}, indent=1))
    counts = {}
    for system in systems:
        counts[system["kind"]] = counts.get(system["kind"], 0) + 1
    print(f"{len(systems)} systems: {counts} -> {args.out}")


if __name__ == "__main__":
    main()
