#!/usr/bin/env python3
"""Measure how many entries a suspected GlySys defect costs, by re-running edited inputs.

    defect_retest.py --mode MODE --results run.jsonl --pdb-dir DIR --glysys BIN --ccd-cache DIR \
        --saccharides saccharides.json --out retest.jsonl [--match TEXT ...] [--workers 2]

Entries of a PDB-wide run (pdbwide_run.py) whose GlySys error contains one of
--match are prepared again (`prepare --fix --no-water --offline`) from an
edited copy of the raw file. The edit removes only the trigger of the
suspected defect, never chemistry:

* `ligands-last`   — the HETATM records of residues that no LINK record
  bonds to anything (free ligands, free sugars, detergents; not water, metal
  ions or standard residues) are moved to the end of the coordinate section
  (same atoms, other file order); tests the regrouping of atoms around
  generic-force-field ligands (D16);
* `no-metal-links` — LINK records with a metal ion partner and metal atoms in
  CONECT records are dropped from the raw file;
* `fixed-no-metal-links` — the raw file is repaired with `fix` exactly as
  `prepare --fix` does (internal gaps, water removed), the metal bonds `fix`
  writes into the repaired file (LINK records with a metal partner, metal
  atoms in CONECT records) are dropped, and that file is prepared
  (`prepare --no-water`); the metal ions themselves stay. Tests D1, since `fix`
  writes metal coordination as LINK/CONECT even when the deposit has none.

An entry that then prepares, or fails with another error, was costing its
failure to the defect.
"""
import argparse
import gzip
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

METALS = {"CA", "MG", "ZN", "MN", "FE", "FE2", "CU", "CU1", "CO", "NI", "CD", "HG", "NA", "K", "SR", "BA", "LI",
          "CS", "RB", "YB", "GD", "TB", "EU", "SM", "LA", "PB", "AL", "GA", "IN", "TL", "AG", "AU", "PT", "PD", "IR"}
STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
               "DA DC DG DT A C G U HOH DOD WAT".split())


def strip_metal_bonds(text):
    """Drop LINK records with a metal partner and metal atoms from CONECT records."""
    lines = text.splitlines(True)
    metal = {line[6:11].strip() for line in lines if line.startswith(("HETATM", "ATOM  ")) and line[17:20].strip() in METALS}
    out = []
    for line in lines:
        if line.startswith("LINK") and (line[17:20].strip() in METALS or line[47:50].strip() in METALS):
            continue
        if line.startswith("CONECT"):
            fields = [line[i:i + 5].strip() for i in range(6, len(line.rstrip("\n")), 5)]
            fields = [f for f in fields if f]
            if not fields or fields[0] in metal:
                continue
            partners = [f for f in fields[1:] if f not in metal]
            if not partners:
                continue
            line = "CONECT" + "".join(f"{f:>5}" for f in [fields[0]] + partners) + "\n"
        out.append(line)
    return "".join(out)


def edit(text, mode, saccharides):
    lines = text.splitlines(True)
    if mode == "no-metal-links":
        return strip_metal_bonds(text)
    # Move the ligand HETATM records of the first model to the end of that model's coordinates.
    first_end = next((i for i, l in enumerate(lines) if l.startswith("ENDMDL")), None)
    last_coordinate = max((i for i, l in enumerate(lines[:first_end] if first_end is not None else lines)
                           if l.startswith(("ATOM  ", "HETATM", "TER"))), default=len(lines) - 1)
    linked = set()
    for line in lines:
        if line.startswith("LINK"):
            for chain, number, name in ((line[21], line[22:27], line[17:20]), (line[51], line[52:57], line[47:50])):
                if name.strip() not in METALS:
                    linked.add((chain, number))
    moved, out = [], []
    for i, line in enumerate(lines):
        within = i <= last_coordinate
        name = line[17:20].strip()
        if within and line.startswith("HETATM") and name not in STANDARD and name not in METALS \
                and (line[21], line[22:27]) not in linked:
            moved.append(line)
        else:
            out.append(line)
        if i == last_coordinate:
            out.extend(moved)
    return "".join(out)


def run_one(job):
    pdb_id, args = job
    text = gzip.decompress((Path(args["pdb_dir"]) / f"{pdb_id}.pdb.gz").read_bytes()).decode("utf-8", errors="replace")
    with tempfile.TemporaryDirectory(dir=args["tmp"]) as tmp:
        source = Path(tmp, f"{pdb_id}.pdb")
        started = time.time()
        if args["mode"] == "fixed-no-metal-links":
            # `fix` itself writes LINK records for metal coordination: repair as `prepare --fix` does, drop those
            # records from the repaired file, then prepare it.
            source.write_text(text)
            fixed = Path(tmp, "fixed.pdb")
            subprocess.run([args["glysys"], "fix", str(source), "-o", str(fixed), "--missing-residues", "internal",
                            "--remove-water", "--ccd-cache", args["ccd_cache"], "--offline"], capture_output=True,
                           timeout=args["timeout"])
            if not fixed.exists():
                return {"id": pdb_id, "mode": args["mode"], "ok": False, "error": "fix failed", "seconds": 0}
            source = Path(tmp, f"{pdb_id}.edited.pdb")
            source.write_text(strip_metal_bonds(fixed.read_text()))
            command = [args["glysys"], "prepare", str(source), "--no-water"]
        else:
            source.write_text(edit(text, args["mode"], args["saccharides"]))
            command = [args["glysys"], "prepare", str(source), "--fix", "--no-water"]
        process = subprocess.Popen(command + ["-o", str(Path(tmp, "out")), "--ccd-cache", args["ccd_cache"], "--offline"],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out, err = process.communicate(timeout=args["timeout"])
            code = process.returncode
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            code, err = None, "timeout"
    errors = [l for l in err.splitlines() if l.startswith("Error:")]
    return {"id": pdb_id, "mode": args["mode"], "ok": code == 0, "seconds": round(time.time() - started, 2),
            "error": None if code == 0 else (errors[-1] if errors else err.strip()[-300:])[:600]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["ligands-last", "no-metal-links", "fixed-no-metal-links"])
    parser.add_argument("--results", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--glysys", required=True)
    parser.add_argument("--ccd-cache", required=True)
    parser.add_argument("--saccharides", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--match", nargs="+", required=True)
    parser.add_argument("--ids", help="JSON list of entry IDs to consider (default: all failed entries)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--tmp", default=tempfile.gettempdir())
    args = parser.parse_args()
    keep = set(json.loads(Path(args.ids).read_text())) if args.ids else None
    rows = [json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()]
    chosen = [r["id"] for r in rows if r["status"] in ("error", "panic") and (keep is None or r["id"] in keep)
              and any(m in (r.get("error") or "") for m in args.match)]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    shared = {"pdb_dir": args.pdb_dir, "glysys": str(Path(args.glysys).resolve()), "ccd_cache": str(Path(args.ccd_cache).resolve()),
              "saccharides": set(json.loads(Path(args.saccharides).read_text())), "mode": args.mode,
              "timeout": args.timeout, "tmp": args.tmp}
    todo = [i for i in chosen if i not in done]
    print(f"{len(chosen)} entries match; {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, out.open("a") as sink:
        for future in as_completed([pool.submit(run_one, (i, shared)) for i in todo]):
            row = future.result()
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(row["id"], "ok" if row["ok"] else (row["error"] or "")[:120], flush=True)


if __name__ == "__main__":
    main()
