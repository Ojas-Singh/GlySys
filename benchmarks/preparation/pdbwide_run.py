#!/usr/bin/env python3
"""Run `glysysbuilder prepare --fix` on PDB entries that contain carbohydrates.

Entries come from `pdbwide_list.py` (its random order, so any prefix is a
uniform random sample). For each entry the PDB-format file is downloaded
from files.rcsb.org (entries without one are recorded as mmCIF-only), the
carbohydrate residues of its first model are counted from the CCD saccharide
table, and GlySys prepares it from the raw file:

    glysysbuilder prepare ID.pdb --fix --no-water -o OUT --ccd-cache CCD --offline

(`--solvated` drops `--no-water` to time the whole path; `--two-step-fix OPTIONS`
runs `glysysbuilder fix ... OPTIONS` and then `prepare` without `--fix` on the
repaired file, e.g. to model terminal tails with `--missing-residues all`,
which `prepare --fix` never does; times and memory are summed / maxed over
both steps.) With `--cif-dir`,
an entry without a PDB-format file is prepared from its PDBx/mmCIF file
(`ID.cif.gz` in that directory, downloaded when absent) with the same
command, and its row says `"format": "mmcif"`; without it such entries are
recorded as `mmcif_only` and not run. One JSON line per
entry is appended to the results file; finished entries are skipped, so the
run can be stopped and resumed. The prepared bundle is deleted after its
manifest has been read.

    pdbwide_run.py --entries entries.json --results run.jsonl --glysys BIN \
        --ccd-cache ccd/cache --saccharides ccd/saccharides.json --pdb-dir pdb \
        [--workers 6] [--limit N] [--set order|lectins] [--timeout 1800] [--solvated] [--cif-dir cif]
"""
import argparse
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

GLYCAM_NOTE = re.compile(
    r"^(?P<chain>[^/]*)/(?P<name>[^/]+)/(?P<number>-?\d+)(?P<icode>.?)\s*: read from its atoms as GLYCAM "
    r"(?P<template>\S+?)(?: \+ (?P<fragments>[^;]+))?(?:;(?P<rest>.*))?$")
SMALL_MOLECULE = re.compile(r"^(?P<chain>[^/]*)/(?P<name>[^/]+)/(?P<number>-?\d+)(?P<icode>.?)\s*: (?P<what>.*)$")


def download(pdb_id, pdb_dir):
    """Path of the gzipped PDB-format file, or None when the RCSB has none."""
    path = Path(pdb_dir) / f"{pdb_id}.pdb.gz"
    missing = Path(pdb_dir) / f"{pdb_id}.missing"
    if path.exists():
        return path
    if missing.exists():
        return None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.pdb.gz", timeout=300) as response:
                data = response.read()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            return path
        except urllib.error.HTTPError as error:
            if error.code == 404:
                missing.write_text("404\n")
                return None
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download of {pdb_id} failed")


def download_cif(pdb_id, cif_dir):
    """Path of the gzipped PDBx/mmCIF file (every entry has one)."""
    path = Path(cif_dir) / f"{pdb_id}.cif.gz"
    if path.exists():
        return path
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=300) as response:
                data = response.read()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            return path
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download of {pdb_id}.cif failed")


CIF_TOKEN = re.compile(r"'[^']*'(?=\s|$)|\"[^\"]*\"(?=\s|$)|\S+")


def input_census_cif(text, saccharides):
    """input_census for a PDBx/mmCIF file: the `_atom_site` loop of the first model (author identifiers)."""
    lines = text.splitlines()
    columns, start = [], None
    for index, line in enumerate(lines):
        if line.startswith("_atom_site."):
            columns.append(line.split()[0][len("_atom_site."):])
            start = index + 1
        elif columns:
            break
    col = {name: i for i, name in enumerate(columns)}
    get = lambda fields, *names: next((fields[col[n]] for n in names if n in col), "?")
    residues, sugars, atoms, hetero, model = set(), {}, 0, set(), None
    for line in lines[start or len(lines):]:
        if not line.startswith(("ATOM", "HETATM")):
            if line.startswith(("#", "_", "loop_")):
                break
            continue
        fields = [t.strip("'\"") if t[:1] in "'\"" else t for t in CIF_TOKEN.findall(line)]
        if len(fields) != len(columns):
            continue
        number = get(fields, "pdbx_PDB_model_num")
        model = model or number
        if number != model:
            break
        if get(fields, "label_alt_id") not in (".", "?", "A", "1"):
            continue
        atoms += 1
        insertion = get(fields, "pdbx_PDB_ins_code")
        key = (get(fields, "auth_asym_id", "label_asym_id"), get(fields, "auth_seq_id", "label_seq_id"),
               "" if insertion in (".", "?") else insertion)
        name = get(fields, "auth_comp_id", "label_comp_id")
        residues.add(key)
        if name in saccharides:
            sugars[key] = name
        elif fields[0] == "HETATM" and name not in ("HOH", "DOD"):
            hetero.add((key, name))
    hetero_names = {}
    for _, name in hetero:
        hetero_names[name] = hetero_names.get(name, 0) + 1
    return {"atoms_model1": atoms, "residues_model1": len(residues), "saccharide_residues": len(sugars),
            "saccharide_names": sorted(set(sugars.values())), "other_hetero_residues": hetero_names}


def input_census(text, saccharides):
    """Residues, atoms and carbohydrate residues of the first model."""
    residues, sugars, atoms, hetero = set(), {}, 0, set()
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line[16] not in (" ", "A", "1"):
            continue
        atoms += 1
        key = (line[21], line[22:26].strip(), line[26].strip())
        name = line[17:20].strip()
        residues.add(key)
        if name in saccharides:
            sugars[key] = name
        elif line.startswith("HETATM") and name not in ("HOH", "DOD"):
            hetero.add((key, name))
    hetero_names = {}
    for _, name in hetero:
        hetero_names[name] = hetero_names.get(name, 0) + 1
    return {"atoms_model1": atoms, "residues_model1": len(residues), "saccharide_residues": len(sugars),
            "saccharide_names": sorted(set(sugars.values())), "other_hetero_residues": hetero_names}


def parse_manifest(manifest, saccharides):
    glycam, sage, warnings = [], [], {}
    for warning in manifest.get("warnings", []):
        code, message = warning.get("code"), warning.get("message") or ""
        warnings[code] = warnings.get(code, 0) + 1
        if code == "glycan_name_normalized":
            match = GLYCAM_NOTE.match(message)
            if match:
                rest = match.group("rest") or ""
                glycam.append({
                    "chain": match.group("chain"), "name": match.group("name"),
                    "number": match.group("number"), "icode": match.group("icode").strip(),
                    "template": match.group("template"), "fragments": (match.group("fragments") or "").split(" + ")
                    if match.group("fragments") else [],
                    "anomer_from_name": "residue name decided" in rest or "the residue name gives" in rest,
                    "rebuilt_o1": "rebuilt as ROH" in rest,
                })
        elif code == "small_molecule_parameterized":
            match = SMALL_MOLECULE.match(message)
            if match:
                sage.append({"chain": match.group("chain"), "name": match.group("name"),
                             "number": match.group("number"), "what": match.group("what"),
                             "saccharide": match.group("name") in saccharides})
    return {
        "total_atoms": manifest.get("total_atoms"), "solute_atoms": manifest.get("solute_atoms"),
        "residues": manifest.get("residues"), "solute_charge": manifest.get("solute_charge"),
        "waters": manifest.get("waters"), "sodium": manifest.get("sodium_ions"), "chloride": manifest.get("chloride_ions"),
        "box": manifest.get("box_angstrom"),
        "glycans": [{"wurcs": g.get("wurcs"), "glycam": g.get("glycam"), "site": g.get("attachment_site"),
                     "residues": g.get("residue_count")} for g in manifest.get("glycans", [])],
        "glycam_residues": glycam, "sage_residues": sage, "warning_counts": warnings,
        "unsupported_residues": manifest.get("unsupported_residues"),
        "structure_repaired": next((w["message"] for w in manifest.get("warnings", [])
                                    if w.get("code") == "structure_repaired"), None),
    }


def timed(command, work, timeout):
    """Run under /usr/bin/time: (exit code or None on timeout, stdout, stderr, wall s, {cpu, rss, note})."""
    timing = work / "time.txt"
    if timing.exists():
        timing.unlink()
    full = ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(timing)] + command
    t0 = time.time()
    process = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        code = process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)  # the whole group: `time` and glysysbuilder
        process.communicate()
        code, stdout, stderr = None, "", ""
    seconds = time.time() - t0
    usage = {}
    if timing.exists():
        parts = timing.read_text().split()
        try:
            usage["rss"] = int(parts[-1])
            usage["cpu"] = float(parts[-3]) + float(parts[-2])
        except (ValueError, IndexError):
            pass
        if "signal" in timing.read_text():
            usage["note"] = timing.read_text().strip()[:200]
    return code, stdout, stderr, seconds, usage


def run_entry(job):
    pdb_id, args = job
    row = {"id": pdb_id}
    started = time.time()
    try:
        path = download(pdb_id, args["pdb_dir"])
    except Exception as error:
        row.update(status="download_failed", error=str(error))
        return row
    suffix = "pdb"
    if path is None:
        if not args.get("cif_dir"):
            row.update(status="mmcif_only")
            return row
        try:
            path = download_cif(pdb_id, args["cif_dir"])
        except Exception as error:
            row.update(status="download_failed", error=str(error))
            return row
        suffix = "cif"
    row["format"] = "pdb" if suffix == "pdb" else "mmcif"
    text = gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")
    row["input"] = (input_census if suffix == "pdb" else input_census_cif)(text, args["saccharides"])
    work = Path(tempfile.mkdtemp(prefix=f"pb-{pdb_id}-", dir=args["tmp"]))
    try:
        source = work / f"{pdb_id}.{suffix}"
        source.write_text(text)
        out = work / "out"
        common = ["--ccd-cache", args["ccd_cache"], "--offline"]
        fix_args = args.get("fix_args")
        total_seconds, cpu, rss, stdout, stderr = 0.0, 0.0, 0, "", ""
        if fix_args is not None:
            # two steps: `fix` with the given options, then `prepare` (no --fix) on the repaired file
            fixed = work / "fixed.pdb"
            fix_command = [args["glysys"], "fix", str(source), "-o", str(fixed), "--report", str(work / "fix.json")] \
                + common + fix_args
            row["fix_command"] = " ".join(["glysysbuilder", "fix", f"{pdb_id}.{suffix}", "-o", "FIXED.pdb"] + common[:1]
                                          + ["CCD", "--offline"] + fix_args)
            code, stdout, stderr, seconds, usage = timed(fix_command, work, args["timeout"])
            total_seconds += seconds
            cpu += usage.get("cpu", 0.0)
            rss = max(rss, usage.get("rss", 0))
            row["fix_exit_code"] = code
            if (work / "fix.json").exists():
                report = json.loads((work / "fix.json").read_text())
                row["fix_report"] = {k: report.get(k) for k in ("atoms_in", "atoms_out", "residues_added",
                                                                "heavy_atoms_added", "hydrogens_added", "remaining_clashes")
                                     if k in report}
                row["fix_report"]["missing_residues"] = len(report.get("missing_residues") or [])
                row["fix_warnings"] = [w.get("message", "")[:300] if isinstance(w, dict) else str(w)[:300]
                                       for w in (report.get("warnings") or [])][:20]
            repaired = fixed if fixed.exists() else fixed.with_suffix(".cif")
            if code != 0 or not repaired.exists():
                row["seconds"] = round(total_seconds, 3)
                row["cpu_seconds"], row["max_rss_kb"] = round(cpu, 3), rss
                row["exit_code"] = code
                row["status"] = "timeout" if code is None else ("panic" if "panicked at" in stderr else "error")
                error_lines = [line for line in stderr.splitlines() if line.startswith("Error:")]
                row["error"] = "fix: " + (error_lines[-1] if error_lines else (stderr.strip().splitlines() or [f"exit {code}"])[-1])[:2000]
                return row
            row["repaired_format"] = repaired.suffix[1:]
            command = [args["glysys"], "prepare", str(repaired), "-o", str(out)] + common
            if not args["solvated"]:
                command.append("--no-water")
            row["command"] = " ".join(["glysysbuilder", "prepare", f"FIXED.{repaired.suffix[1:]}", "-o", "OUT"] + command[5:])
        else:
            command = [args["glysys"], "prepare", str(source), "--fix", "-o", str(out)] + common
            if not args["solvated"]:
                command.append("--no-water")
            row["command"] = " ".join(command[:2] + [f"{pdb_id}.{suffix}"] + command[3:4] + ["-o", "OUT"] + command[6:])
        code, stdout, stderr, seconds, usage = timed(command, work, args["timeout"])
        row["seconds"] = round(total_seconds + seconds, 3)
        if "cpu" in usage:
            row["max_rss_kb"] = max(rss, usage["rss"])
            row["cpu_seconds"] = round(cpu + usage["cpu"], 3)  # user + system
        if usage.get("note"):
            row["time_note"] = usage["note"]
        row["exit_code"] = code
        row["stderr_tail"] = "\n".join(stderr.strip().splitlines()[-12:])[-3000:]
        row["stdout_tail"] = stdout.strip()[-500:]
        if code is None:
            row["status"] = "timeout"
        elif code == 0 and (out / "manifest.json").exists():
            row["status"] = "ok"
            row["result"] = parse_manifest(json.loads((out / "manifest.json").read_text()), args["saccharides"])
        else:
            row["status"] = "panic" if "panicked at" in stderr else "error"
            error_lines = [line for line in stderr.splitlines() if line.startswith("Error:")]
            row["error"] = error_lines[-1][:2000] if error_lines else (stderr.strip().splitlines() or [f"exit {code}"])[-1][:2000]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    row["wall_seconds"] = round(time.time() - started, 3)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--glysys", required=True)
    parser.add_argument("--ccd-cache", required=True)
    parser.add_argument("--saccharides", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--tmp", default=tempfile.gettempdir())
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="process only the first N entries of the set")
    parser.add_argument("--set", choices=["order", "lectins"], default="order")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--solvated", action="store_true")
    parser.add_argument("--stop-file", help="stop submitting new entries when this file exists")
    parser.add_argument("--cif-dir", help="prepare entries without a PDB-format file from ID.cif.gz here (downloaded when absent)")
    parser.add_argument("--two-step-fix", metavar="OPTIONS", help="instead of `prepare --fix`: `glysysbuilder fix` with these "
                        "options (e.g. '--missing-residues all'; '' for its defaults), then `prepare` on the repaired file")
    args = parser.parse_args()
    entries = json.loads(Path(args.entries).read_text())
    ids = entries["order"] if args.set == "order" else entries["lectin_reference_entries"]
    if args.limit:
        ids = ids[:args.limit]
    done = set()
    results = Path(args.results)
    if results.exists():
        for line in results.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    todo = [pdb_id for pdb_id in ids if pdb_id not in done]
    Path(args.pdb_dir).mkdir(parents=True, exist_ok=True)
    if args.cif_dir:
        Path(args.cif_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    saccharides = set(json.loads(Path(args.saccharides).read_text()))
    shared = {"pdb_dir": args.pdb_dir, "glysys": str(Path(args.glysys).resolve()), "ccd_cache": str(Path(args.ccd_cache).resolve()),
              "saccharides": saccharides, "timeout": args.timeout, "solvated": args.solvated, "tmp": args.tmp,
              "cif_dir": args.cif_dir, "fix_args": None if args.two_step_fix is None else args.two_step_fix.split()}
    print(f"{len(ids)} entries in the set, {len(done)} done, {len(todo)} to run with {args.workers} workers", flush=True)
    counts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, results.open("a") as sink:
        pending = set()
        queue = iter(todo)

        def submit():
            if args.stop_file and Path(args.stop_file).exists():
                return False
            pdb_id = next(queue, None)
            if pdb_id is None:
                return False
            pending.add(pool.submit(run_entry, (pdb_id, shared)))
            return True

        for _ in range(args.workers * 2):
            if not submit():
                break
        while pending:
            finished = next(as_completed(pending))
            pending.discard(finished)
            row = finished.result()
            row["meta"] = entries["meta"].get(row["id"])
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            counts[row["status"]] = counts.get(row["status"], 0) + 1
            total = sum(counts.values())
            if total % 50 == 0:
                print(f"{total}/{len(todo)} {counts}", flush=True)
            submit()
    print(f"finished: {counts}", flush=True)


if __name__ == "__main__":
    main()
