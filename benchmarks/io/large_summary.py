#!/usr/bin/env python3
"""Summarize runs on large entries (the D6 class: repaired structure beyond 99,999 atoms).

    large_summary.py --results OUT/results.jsonl --baseline dry.jsonl --out OUT/summary

For every entry: the prep-bench outcome (17913a2, `--baseline`, the PDB file) and the outcome
of `prepare --fix --no-water` on the PDB and mmCIF files with this build, with the number of
atoms prepared; failures are classified with the rules of mmcif_only_summary.py.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmcif_only_summary import classify  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    baseline = {}
    for line in Path(args.baseline).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            baseline.setdefault(row["id"], row)
    rows = {}
    for line in Path(args.results).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[(row["id"], row["variant"], row["command"])] = row
    ids = sorted({key[0] for key in rows})
    table = ["| entry | atoms (deposited) | 17913a2 | PDB file | mmCIF file | atoms prepared |", "|---|---|---|---|---|---|"]
    counts = Counter()
    classes = Counter()
    glycan_failures = 0
    for entry in ids:
        old = baseline.get(entry, {})
        cells = []
        for variant in ("pdb", "cif"):
            row = rows.get((entry, variant, "prepare_fix"))
            if row is None:
                cells.append("not run")
                continue
            if row["exit"] == 0:
                cells.append("prepared")
                counts[(variant, "prepared")] += 1
            else:
                label = classify(row.get("error") or "")
                cells.append(label)
                counts[(variant, "failed")] += 1
                if variant == "pdb":
                    classes[label] += 1
                glycan_failures += "glycan analysis failed" in (row.get("error") or "")
        atoms = next((rows[(entry, v, "prepare_fix")].get("total_atoms") for v in ("pdb", "cif")
                      if (entry, v, "prepare_fix") in rows and rows[(entry, v, "prepare_fix")].get("total_atoms")), "")
        table.append(f"| {entry} | {(old.get('meta') or {}).get('atoms', '')} | {old.get('status', '')} | "
                     f"{cells[0]} | {cells[1]} | {atoms} |")
    prepared = [rows[key].get("total_atoms") for key in rows
                if key[1] == "pdb" and key[2] == "prepare_fix" and rows[key]["exit"] == 0]
    lines = [f"# Large entries: {len(ids)}", "",
             f"prepare --fix --no-water: PDB file {counts[('pdb', 'prepared')]} prepared / "
             f"{counts[('pdb', 'failed')]} failed; mmCIF file {counts[('cif', 'prepared')]} / "
             f"{counts[('cif', 'failed')]}. Glycan reading failures: {glycan_failures}.",
             f"Prepared from the PDB file: {sorted(prepared)}", "",
             "Failures of the PDB-file runs by class: " + ", ".join(f"{k} {v}" for k, v in classes.most_common()),
             ""] + table
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
