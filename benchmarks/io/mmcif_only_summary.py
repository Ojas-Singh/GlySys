#!/usr/bin/env python3
"""Summarize GlySys on the entries that have no PDB-format file.

    mmcif_only_summary.py --results OUT/results.jsonl --entries entries.json --out OUT/summary
        [--command prepare_fix] [--variant cif] [--cif-dir DIR]

Failures are classified from the error text, first matching rule, with the rules of the
prep-bench PDB-wide summary (benchmarks/preparation/pdbwide_summary.py) where they apply.
Why each entry has no PDB file is read from its mmCIF (`--cif-dir`): more than 99,999 atoms,
a chain identifier longer than one character, or neither.
"""
import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RULES = [
    ("timeout", lambda e: e == "timeout"),
    ("ligand containing a metal or other element outside the generic force field",
     lambda e: "covers H, C, N, O" in e or "unknown element" in e),
    ("covalently bound ligand (or unrecognized carbohydrate bonded to another residue)",
     lambda e: "covalently bound small molecules are not supported" in e),
    ("non-integral charge", lambda e: "not within tolerance of an integer" in e),
    ("incomplete coordinates: polymer residue still missing heavy atoms after --fix",
     lambda e: "is missing heavy atoms" in e),
    ("incomplete coordinates: ligand or carbohydrate missing atoms", lambda e: "incomplete ligand" in e),
    ("non-carbohydrate residue taken for a carbohydrate", lambda e: "too few heavy atoms for a carbohydrate" in e),
    ("generic force field: AM1 open-shell molecule", lambda e: "closed-shell" in e),
    ("generic force field: AM1 SCF did not converge", lambda e: "SCF did not converge" in e),
    ("generic force field: no AM1-BCC bond-charge correction", lambda e: "no AM1-BCC bond correction" in e),
    ("no parameter for a bond/angle across force fields (GLYCAM/ff14SB to generic)",
     lambda e: re.search(r"no parameter for \w+ atom types \S*s\d+", e) is not None),
    ("no GLYCAM/ff14SB parameter", lambda e: "no parameter for" in e),
    ("generic force field: no Sage parameter", lambda e: "no Sage" in e),
    ("input atom names do not match the CCD definition",
     lambda e: re.search(r"is not in the \S+ chemical component definition", e) is not None),
    ("CCD definition: bond missing", lambda e: "no small-molecule bond" in e),
    ("hydrogens still missing after --fix", lambda e: "hydrogens are missing" in e),
    ("terminal OXT not in the residue template", lambda e: "OXT is not present" in e),
    ("atoms overlap", lambda e: "atoms overlap" in e),
    ("glycan reading failed", lambda e: "glycan analysis failed" in e),
    ("mmCIF reading failed", lambda e: "mmCIF" in e or "invalid PDB" in e),
    ("other", lambda e: True),
]


def classify(error):
    return next(name for name, rule in RULES if rule(error))


def why_mmcif_only(path):
    """Atoms of model 1, longest chain identifier, largest residue number (author)."""
    if not path.exists():
        return None
    text = gzip.open(path, "rt", errors="replace").read()
    tags, rows, in_loop = [], 0, False
    atoms, chain_length, largest, name_length = 0, 0, 0, 0
    columns = {}
    for line in text.splitlines():
        if line.startswith("_atom_site."):
            columns[line.split()[0][len("_atom_site."):]] = len(columns)
            in_loop = True
            continue
        if in_loop and line.startswith(("ATOM", "HETATM")):
            fields = line.split()
            if len(fields) != len(columns):
                continue  # quoted fields with spaces are rare; skip
            if fields[columns.get("pdbx_PDB_model_num", 0)] not in ("1",):
                continue
            atoms += 1
            chain_length = max(chain_length, len(fields[columns["auth_asym_id"]]))
            name_length = max(name_length, len(fields[columns["auth_comp_id"]]))
            try:
                largest = max(largest, int(fields[columns["auth_seq_id"]]))
            except ValueError:
                pass
        elif in_loop and columns and line.startswith("#"):
            if atoms:
                break
    return {"atoms": atoms, "longest_chain_id": chain_length, "largest_residue_number": largest,
            "longest_residue_name": name_length}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--entries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--command", default="prepare_fix")
    parser.add_argument("--variant", default="cif")
    parser.add_argument("--cif-dir")
    args = parser.parse_args()
    meta = json.loads(Path(args.entries).read_text())["meta"]
    rows = {}
    for line in Path(args.results).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["command"] == args.command and row["variant"] == args.variant:
                rows[row["id"]] = row
    ok = [r for r in rows.values() if r["exit"] == 0]
    failed = [r for r in rows.values() if r["exit"] != 0]
    classes = Counter()
    examples = defaultdict(list)
    for row in failed:
        label = classify(row.get("error") or ("timeout" if row["exit"] == "timeout" else ""))
        row["class"] = label
        classes[label] += 1
        examples[label].append(row["id"])
    reasons = Counter()
    by_reason = defaultdict(lambda: [0, 0])
    sizes = []
    for entry, row in rows.items():
        info = why_mmcif_only(Path(args.cif_dir) / f"{entry}.cif.gz") if args.cif_dir else None
        row["why"] = info
        if info is None:
            continue
        reason = ("more than 99,999 atoms" if info["atoms"] > 99_999 else
                  "chain identifier longer than one character" if info["longest_chain_id"] > 1 else
                  "residue name longer than three characters (CCD codes since 2023)"
                  if info["longest_residue_name"] > 3 else
                  "residue number beyond 9999" if info["largest_residue_number"] > 9999 else
                  "no PDB-format limit in the coordinates (wwPDB pdb_format_compatible N)")
        reasons[reason] += 1
        by_reason[reason][0] += 1
        by_reason[reason][1] += row["exit"] == 0
    methods = Counter()
    method_ok = Counter()
    for entry, row in rows.items():
        method = ", ".join((meta.get(entry) or {}).get("methods") or ["?"])
        methods[method] += 1
        method_ok[method] += row["exit"] == 0
    atoms_ok = sorted(r["total_atoms"] for r in ok if r.get("total_atoms"))
    lines = [f"# GlySys `{args.command}` on {len(rows)} mmCIF-only entries ({args.variant})", "",
             f"Prepared: {len(ok)} / {len(rows)} ({100 * len(ok) / max(len(rows), 1):.1f}%). "
             f"Failed: {len(failed)}.", ""]
    if atoms_ok:
        lines += [f"Prepared systems: median {atoms_ok[len(atoms_ok) // 2]} atoms, max {atoms_ok[-1]}; "
                  f"{sum(1 for a in atoms_ok if a > 99_999)} above 99,999 atoms.", ""]
    if reasons:
        lines += ["## Why the entry has no PDB-format file (from its mmCIF, model 1)", "",
                  "| reason | entries | prepared |", "|---|---|---|"]
        for reason, (count, prepared) in sorted(by_reason.items(), key=lambda kv: -kv[1][0]):
            lines.append(f"| {reason} | {count} | {prepared} |")
        lines.append("")
    lines += ["## By method", "", "| method | entries | prepared |", "|---|---|---|"]
    for method, count in methods.most_common():
        lines.append(f"| {method} | {count} | {method_ok[method]} |")
    lines += ["", "## Failures (first matching rule)", "", "| class | entries | examples |", "|---|---|---|"]
    for label, count in classes.most_common():
        lines.append(f"| {label} | {count} | {' '.join(examples[label][:8])} |")
    lines.append("")
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    Path(args.out + ".json").write_text(json.dumps({
        "entries": len(rows), "prepared": len(ok), "failed": len(failed), "classes": dict(classes),
        "examples": dict(examples), "reasons": {k: v for k, v in by_reason.items()},
        "rows": {entry: {k: row.get(k) for k in ("exit", "error", "class", "total_atoms", "seconds", "why")}
                 for entry, row in rows.items()},
    }, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
