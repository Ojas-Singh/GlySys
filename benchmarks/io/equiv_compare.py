#!/usr/bin/env python3
"""Classify differences between GlySys runs on the PDB and mmCIF files of an entry.

    equiv_compare.py --results OUT/results.jsonl --out OUT/summary [--ids LIST]

For every entry and command the PDB-file run (`pdb`) is compared with the mmCIF run (`cif`):

  identical      everything the user gets is the same (report/manifest without the input
                 digest, every output file byte for byte, exit code and error)
  metal          the PDB file's metal-coordination LINK/CONECT records explain it: the PDB file
                 without them (`pdbnm`) gives what the mmCIF file gives (mmCIF types them
                 `metalc`, the PDB LINK record cannot)
  precision      the mmCIF file's extra decimals explain it: the mmCIF file rounded to PDB
                 precision (`cif3`) gives what the PDB file gives (or what `pdbnm` gives)
  other          none of these; listed for inspection

The outcome comparison is coarser: same success or failure, and on success the same number of
atoms, solute charge and glycans (inspect: same glycans, unsupported residues and solute atoms).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

COMMANDS = ("inspect", "fix", "prepare_fix", "prepare")


def fingerprint(row):
    if row is None:
        return None
    keys = ("exit", "error", "report_sha", "output_sha", "manifest_sha")
    value = tuple(row.get(key) for key in keys)
    return value + (json.dumps(row.get("outputs"), sort_keys=True),)


def outcome(row):
    if row is None:
        return None
    if row["exit"] != 0:
        return ("error", row.get("error"))
    if row["command"] == "inspect":
        summary = row.get("summary") or {}
        return ("ok", summary.get("solute_atoms"), json.dumps(summary.get("glycans")),
                json.dumps(summary.get("unsupported_residues")))
    if row["command"] == "fix":
        return ("ok", row.get("atoms_out"))
    return ("ok", row.get("total_atoms"), round(row.get("solute_charge") or 0, 4), json.dumps(row.get("glycans")))


def classify(runs):
    pdb, cif = runs.get("pdb"), runs.get("cif")
    if pdb is None or cif is None:
        return "incomplete"
    fp = {variant: fingerprint(row) for variant, row in runs.items()}
    if fp["pdb"] == fp["cif"]:
        return "identical"
    if "pdbnm" in fp and fp["pdbnm"] == fp["cif"]:
        return "metal"
    if "cif3" in fp and (fp["cif3"] == fp["pdb"] or fp["cif3"] == fp.get("pdbnm")):
        return "precision"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ids")
    args = parser.parse_args()
    runs = defaultdict(dict)
    for line in Path(args.results).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            runs[(row["id"], row["command"])][row["variant"]] = row
    ids = sorted({entry for entry, _ in runs})
    if args.ids:
        wanted = [line.strip() for line in Path(args.ids).read_text().split() if line.strip()]
        ids = [entry for entry in wanted if any((entry, command) in runs for command in COMMANDS)]
    report = {"entries": len(ids), "commands": {}}
    lines = ["# GlySys on PDB-format vs mmCIF files of the same entries", "",
             f"{len(ids)} entries. Classes: identical / metal (PDB metal LINK records) / precision (mmCIF decimals) "
             "/ other.", ""]
    for command in COMMANDS:
        classes = Counter()
        outcomes = Counter()
        examples = defaultdict(list)
        status = Counter()
        for entry in ids:
            variants = runs.get((entry, command), {})
            label = classify(variants)
            classes[label] += 1
            examples[label].append(entry)
            if "pdb" in variants and "cif" in variants:
                same = outcome(variants["pdb"]) == outcome(variants["cif"])
                outcomes["same outcome" if same else "different outcome"] += 1
                if not same:
                    examples["different outcome"].append(entry)
                status[("ok" if variants["pdb"]["exit"] == 0 else "error",
                        "ok" if variants["cif"]["exit"] == 0 else "error")] += 1
        report["commands"][command] = {
            "classes": dict(classes), "outcomes": dict(outcomes),
            "status_pdb_cif": {f"{a}/{b}": n for (a, b), n in status.items()},
            "examples": {label: entries for label, entries in examples.items()},
        }
        lines += [f"## {command}", "", "| class | entries | examples |", "|---|---|---|"]
        for label in ("identical", "metal", "precision", "other", "incomplete"):
            if classes[label]:
                lines.append(f"| {label} | {classes[label]} | {' '.join(examples[label][:8])} |")
        lines += ["", f"Outcome: {dict(outcomes)}; status pdb/cif: "
                      f"{ {f'{a}/{b}': n for (a, b), n in status.items()} }", ""]
        if examples["different outcome"]:
            lines.append(f"Different outcome: {' '.join(examples['different outcome'])}")
            lines.append("")
    Path(args.out + ".json").write_text(json.dumps(report, indent=1))
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
