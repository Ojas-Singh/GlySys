#!/usr/bin/env python3
"""Rank the GlySys defects of the preparation benchmarks by the entries they cost.

    defect_table.py --entries entries.json --results run.jsonl --saccharides saccharides.json --pdb-dir DIR \
        --retest-ligands retest/ligands_last.jsonl --retest-metal retest/no_metal_links.jsonl --out defects

Counts are given for the uniform random sample (complete prefix of the random
order) and for the lectin set. A defect is charged with an entry only by the
rule written next to it: either the error text that defect produces, or a
re-test (defect_retest.py) in which removing only the defect's trigger lets
the entry prepare ("rescued") or fail later with another error ("moved on").
"""
import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

SUGAR_ENGINE_ERRORS = ("AM1 needs a closed-shell", "AM1 SCF did not converge", "no AM1-BCC bond correction")


def altloc_split(text, saccharides):
    """True if two carbohydrate residues of different numbers are altloc A and altloc B at one place (D2)."""
    residues = defaultdict(list)
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("HETATM") and line[17:20].strip() in saccharides:
            residues[(line[21], line[22:27])].append((line[16], (float(line[30:38]), float(line[38:46]), float(line[46:54]))))
    alts = {k: {a for a, _ in v} for k, v in residues.items()}
    centre = {k: [sum(p[1][i] for p in v) / len(v) for i in range(3)] for k, v in residues.items()}
    a_only = [k for k, s in alts.items() if s == {"A"}]
    b_only = [k for k, s in alts.items() if s == {"B"}]
    return any(math.dist(centre[a], centre[b]) < 1.5 for a in a_only for b in b_only if a != b)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--saccharides", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--retest-ligands")
    parser.add_argument("--retest-metal")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    entries = json.loads(Path(args.entries).read_text())
    saccharides = set(json.loads(Path(args.saccharides).read_text()))
    rows = {json.loads(l)["id"]: json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()}
    prefix = []
    for pdb_id in entries["order"]:
        if pdb_id not in rows:
            break
        prefix.append(rows[pdb_id])
    lectins = [rows[i] for i in entries["lectin_reference_entries"] if i in rows]

    def retest(path):
        out = {}
        if path and Path(path).exists():
            for line in Path(path).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
        return out

    ligands, metal = retest(args.retest_ligands), retest(args.retest_metal)

    def outcome(test, row):
        r = test.get(row["id"])
        if r is None:
            return None
        if r["ok"]:
            return "rescued"
        return "same error" if (r.get("error") or "")[:50] == (row.get("error") or "")[:50] else "moved on"

    rules = [
        ("D16 generic-FF terms not remapped after atoms are regrouped (re-test: unlinked ligands moved last)",
         lambda r, e: outcome(ligands, r) in ("rescued", "moved on")),
        ("D1 metal LINK read as a covalent bond (re-test: metal LINK records dropped)",
         lambda r, e: outcome(metal, r) in ("rescued", "moved on")),
        ("D15 no PDB-format file (GlySys reads PDB only; mmCIF gives 'selected model contains no atoms')",
         lambda r, e: r["status"] == "mmcif_only"),
        ("D6 >99,999 atoms after hydrogens: hybrid-36 serials unreadable for crabWURCS",
         lambda r, e: "failed to parse structure file" in e),
        ("D2 altloc A/B of one sugar split over two residue numbers, both kept",
         lambda r, e: r["status"] == "error" and r.get("_altloc_split")),
        ("D14 sugar not read as GLYCAM (clash or duplicated atom read as a bond), then generic-FF/AM1 failure",
         lambda r, e: any(x in e for x in SUGAR_ENGINE_ERRORS) and r.get("_named_sugar")),
        ("D4 non-carbohydrate residue (caps ACE/NH2, ions BR/IOD/CS/FE...) failed as a carbohydrate",
         lambda r, e: "too few heavy atoms for a carbohydrate" in e),
        ("D5 residue with missing backbone atoms left by --fix", lambda r, e: "is missing heavy atoms" in e),
        ("D18 fix/prepare disagree on ligand hydrogens", lambda r, e: "hydrogens are missing" in e),
        ("D19 spurious CONECT bond from fix ('no small-molecule bond')", lambda r, e: "no small-molecule bond" in e),
        ("D20 cysteine in two SSBOND records (S-S-S)", lambda r, e: "S-S-S" in e),
        ("D13 fix/prepare disagree on a terminus (OXT)", lambda r, e: "OXT is not present" in e),
        ("D3 bond between GLYCAM/ff14SB and generic-FF residues has no parameters",
         lambda r, e: re.search(r"no parameter for \w+ atom types \S*s\d+", e) is not None),
        ("D12 incomplete carbohydrate residue not completed by --fix",
         lambda r, e: "incomplete ligand" in e and r.get("_named_sugar")),
    ]

    def annotate(row):
        error = row.get("error") or ""
        m = re.search(r"([A-Za-z0-9]{0,4})/([A-Z0-9]{1,3})/(-?\d+)", error)
        row["_named_sugar"] = bool(m and m.group(2) in saccharides)
        row["_altloc_split"] = False
        if row["status"] == "error":
            path = Path(args.pdb_dir) / f"{row['id']}.pdb.gz"
            if path.exists():
                row["_altloc_split"] = altloc_split(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"), saccharides)

    report, lines = {}, ["# GlySys defects ranked by the entries they cost", ""]
    for name, sample in (("random sample", prefix), ("lectin set", lectins)):
        failed = [r for r in sample if r["status"] != "ok"]
        for r in failed:
            annotate(r)
        counts, examples = {label: 0 for label, _ in rules}, {label: [] for label, _ in rules}
        for r in failed:  # first matching rule wins, so no entry is counted twice
            label = next((label for label, rule in rules if rule(r, r.get("error") or "")), None)
            if label:
                counts[label] += 1
                examples[label].append(r["id"])
        report[name] = {"entries": len(sample), "failed": len(failed), "counts": counts, "examples": examples,
                        "retested_ligands": sum(1 for r in failed if r["id"] in ligands),
                        "retested_metal": sum(1 for r in failed if r["id"] in metal)}
        lines += [f"## {name}: {len(sample)} entries, {len(failed)} not prepared", "",
                  "| defect | entries | % of sample | examples |", "|---|---|---|---|"]
        for label, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {label} | {n} | {100 * n / max(len(sample), 1):.1f} | {' '.join(examples[label][:6])} |")
        lines += ["", f"Each failed entry is charged to the first rule it matches, in the order of the script; "
                      f"{len(failed) - sum(counts.values())} failed entries match no defect rule (documented limitations: "
                      f"metal-containing or covalent ligands, incomplete ligands, ...).", ""]
    Path(args.out + ".json").write_text(json.dumps(report, indent=1))
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
