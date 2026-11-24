#!/usr/bin/env python3
"""Per-residue carbohydrate reading on raw PDB entries with `glysysbuilder inspect`.

    pdbwide_inspect.py --entries entries.json --results run.jsonl --glysys BIN --saccharides saccharides.json \
        --pdb-dir DIR --out inspect.jsonl [--limit N] [--workers 2]
    pdbwide_inspect.py --summarize --entries entries.json --out inspect.jsonl --saccharides saccharides.json

`prepare` fails a whole entry when any residue fails, so its success rate
says little about the carbohydrates of entries that fail on something else.
`inspect` reads the raw file (no repair, no AM1) and reports, for every
carbohydrate residue, the GLYCAM residue its atoms were read as, or why it
is unsupported. This is run on the entries of the PDB-wide run's random
order that have a PDB-format file (the first --limit of them).
"""
import argparse
import gzip
import json
import os
import re
import signal
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

NOTE = re.compile(r"^(?P<chain>[^/]*)/(?P<name>[^/]+)/(?P<number>-?\d+)\S*\s*: read from its atoms as GLYCAM (?P<template>\S+?)(;|$| )")
UNSUPPORTED = re.compile(r"^(?P<chain>[^/]*)/(?P<name>[^/]+)/(?P<number>-?\d+)\S*\s*: (?P<reason>.*)$")


def run_one(job):
    pdb_id, args = job
    path = Path(args["pdb_dir"]) / f"{pdb_id}.pdb.gz"
    with tempfile.TemporaryDirectory(dir=args["tmp"]) as tmp:
        source = Path(tmp, f"{pdb_id}.pdb")
        source.write_bytes(gzip.decompress(path.read_bytes()))
        process = subprocess.Popen([args["glysys"], "inspect", str(source)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
        try:
            out, err = process.communicate(timeout=args["timeout"])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return {"id": pdb_id, "ok": False, "error": "timeout"}
    if process.returncode != 0:
        errors = [l for l in err.splitlines() if l.startswith("Error:")]
        return {"id": pdb_id, "ok": False, "error": (errors[-1] if errors else err.strip()[-300:])[:600],
                "panic": "panicked at" in err}
    report = json.loads(out)
    read, unsupported = [], []
    for warning in report.get("warnings", []):
        message = warning.get("message") or ""
        if warning.get("code") == "glycan_name_normalized":
            m = NOTE.match(message)
            if m:
                read.append([m.group("chain"), m.group("name"), m.group("number"), m.group("template")])
        elif warning.get("code") == "unsupported_residue":
            m = UNSUPPORTED.match(message)
            if m and m.group("name") in args["saccharides"]:
                unsupported.append([m.group("chain"), m.group("name"), m.group("number"), m.group("reason")[:300]])
    return {"id": pdb_id, "ok": True, "read": read, "unsupported_saccharides": unsupported}


def reason_class(reason):
    if "is bonded to another residue" in reason or "bonds to another residue" in reason or "more than one outside bond" in reason:
        return "bonded to another residue in a way no GLYCAM form allows (links to aglycones, clashes, metal LINKs)"
    if "no GLYCAM residue has this heavy-atom graph" in reason:
        return "heavy-atom graph not in GLYCAM (missing atoms or a monosaccharide GLYCAM lacks)"
    if "has no GLYCAM residue" in reason:
        return "substituent group with no GLYCAM residue"
    if "no form linked at" in reason:
        return "GLYCAM lacks the linkage form"
    if "too few heavy atoms" in reason:
        return "too few heavy atoms"
    if "overlap" in reason:
        return "atoms overlap"
    return "other: " + reason[:80]


def summarize(args):
    rows = [json.loads(l) for l in Path(args.out).read_text().splitlines() if l.strip()]
    if args.limit:
        keep = set(json.loads(Path(args.entries).read_text())["order"][:args.limit])
        rows = [r for r in rows if r["id"] in keep]
    ok = [r for r in rows if r["ok"]]
    read = sum(len(r["read"]) for r in ok)
    unsupported = sum(len(r["unsupported_saccharides"]) for r in ok)
    classes = Counter(reason_class(u[3]) for r in ok for u in r["unsupported_saccharides"])
    by_name = Counter(u[1] for r in ok for u in r["unsupported_saccharides"])
    lines = ["# Carbohydrate residues read by `glysysbuilder inspect` on raw entries", "",
             f"Entries inspected: {len(ok)} of {len(rows)} (failed: {len(rows) - len(ok)}: "
             f"{dict(Counter((r.get('error') or '')[:60] for r in rows if not r['ok']).most_common(5))})",
             f"Carbohydrate residues read as GLYCAM: {read}; reported unsupported: {unsupported}; "
             f"read fraction {read / max(read + unsupported, 1):.4f}", "",
             "| reason (unsupported carbohydrate residues) | residues |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in classes.most_common()]
    lines += ["", f"Most frequent unsupported codes: {dict(by_name.most_common(15))}"]
    entries_all_read = sum(1 for r in ok if r["read"] and not r["unsupported_saccharides"])
    with_sugar = sum(1 for r in ok if r["read"] or r["unsupported_saccharides"])
    lines.append(f"Entries whose carbohydrates are all read as GLYCAM: {entries_all_read}/{with_sugar}")
    text = "\n".join(lines) + "\n"
    Path(args.out).with_suffix(".md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", required=True)
    parser.add_argument("--results")
    parser.add_argument("--glysys")
    parser.add_argument("--saccharides", required=True)
    parser.add_argument("--pdb-dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--tmp", default=tempfile.gettempdir())
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args)
        return
    entries = json.loads(Path(args.entries).read_text())
    order = entries["order"][:args.limit] if args.limit else entries["order"]
    order = [i for i in order if (Path(args.pdb_dir) / f"{i}.pdb.gz").exists()]
    out = Path(args.out)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    shared = {"pdb_dir": args.pdb_dir, "glysys": str(Path(args.glysys).resolve()), "timeout": args.timeout, "tmp": args.tmp,
              "saccharides": set(json.loads(Path(args.saccharides).read_text()))}
    todo = [i for i in order if i not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, out.open("a") as sink:
        for future in as_completed([pool.submit(run_one, (i, shared)) for i in todo]):
            sink.write(json.dumps(future.result()) + "\n")
            sink.flush()


if __name__ == "__main__":
    main()
