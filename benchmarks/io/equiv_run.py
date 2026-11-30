#!/usr/bin/env python3
"""Run GlySys on the PDB-format and mmCIF files of the same entries.

    equiv_run.py --ids LIST --pdb-dir DIR --cif-dir DIR --glysys BIN --ccd-cache DIR \
        --gemmi-python PY --out DIR [--workers 6] [--timeout 1800] [--variants pdb,pdbnm,cif,cif3]
        [--commands inspect,fix,prepare_fix,prepare]

Variants of each entry:
  pdb    the PDB-format file (ID.pdb.gz)
  pdbnm  the PDB file without metal-coordination LINK/CONECT records (strip_metal_links.py);
         only run when the entry has such records
  cif    the mmCIF file (ID.cif.gz)
  cif3   the mmCIF file rounded to PDB precision (round_cif.py: coordinates 3 decimals,
         occupancy and B 2), i.e. the information of the PDB file's coordinate records

Commands (offline CCD cache, as the prep-bench benchmark):
  inspect      glysysbuilder inspect IN
  fix          glysysbuilder fix IN -o fixed.pdb --report fix.json
  prepare_fix  glysysbuilder prepare IN --fix --no-water -o OUT
  prepare      glysysbuilder prepare IN --no-water -o OUT

One JSON line per (entry, variant, command) in OUT/results.jsonl: exit code, last error line,
seconds, and digests of everything a user gets (report/manifest JSON without input digests,
output files). Finished jobs are skipped on a re-run. Large outputs are deleted after hashing;
reports and manifests are kept under OUT/work/ID/.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(report):
    """A report or manifest without what depends on the input bytes."""
    report = dict(report)
    report.pop("input_sha256", None)
    return report


def prepare_inputs(entry, args, work):
    """Paths of the variants of one entry; creates pdbnm and cif3 on demand."""
    work.mkdir(parents=True, exist_ok=True)
    variants = {}
    pdb = Path(args.pdb_dir) / f"{entry}.pdb.gz"
    cif = Path(args.cif_dir) / f"{entry}.cif.gz"
    wanted = args.variants.split(",")
    if "pdb" in wanted and pdb.exists():
        variants["pdb"] = pdb
    if "pdbnm" in wanted and pdb.exists():
        target = work / "pdbnm.pdb"
        if not target.exists():
            removed = subprocess.run(["python3", "-I", str(HERE / "strip_metal_links.py"), str(pdb), str(target)],
                                     capture_output=True, text=True, check=True).stdout.strip()
            (work / "pdbnm.removed").write_text(removed + "\n")
        if (work / "pdbnm.removed").read_text().strip() != "0":
            variants["pdbnm"] = target
    if "cif" in wanted and cif.exists():
        variants["cif"] = cif
    if "cif3" in wanted and cif.exists():
        target = work / "cif3.cif"
        if not target.exists():
            subprocess.run([args.gemmi_python, "-I", str(HERE / "round_cif.py"), str(cif), str(target)],
                           capture_output=True, text=True, check=True)
        variants["cif3"] = target
    return variants


RESOURCES = {}


def run(command, timeout, timing=None):
    """Run a command; with `timing` (a path), /usr/bin/time records peak RSS and CPU time there."""
    start = time.time()
    if timing is not None and os.path.exists("/usr/bin/time"):
        command = ["/usr/bin/time", "-f", "%M %U %S", "-o", str(timing)] + command
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                 preexec_fn=lambda: os.nice(5))
        code, stdout, stderr = process.returncode, process.stdout, process.stderr
    except subprocess.TimeoutExpired:
        code, stdout, stderr = "timeout", "", ""
    RESOURCES.clear()
    if timing is not None and os.path.exists(timing):
        try:
            rss, user, system = open(timing).read().split()[-3:]
            RESOURCES.update(max_rss_kb=int(rss), cpu_seconds=round(float(user) + float(system), 2))
        except ValueError:
            pass
    return code, stdout, stderr, round(time.time() - start, 2)


def error_line(stderr):
    lines = [line for line in stderr.splitlines() if line.startswith("Error")]
    return lines[-1] if lines else (stderr.strip().splitlines()[-1] if stderr.strip() else "")


def job(entry, variant, path, command, args):
    work = Path(args.out) / "work" / entry / variant / command
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    ccd = ["--ccd-cache", args.ccd_cache, "--offline"]
    row = {"id": entry, "variant": variant, "command": command}
    if command == "inspect":
        code, stdout, stderr, seconds = run([args.glysys, "inspect", str(path)], args.timeout)
        row.update(exit=code, seconds=seconds, error=error_line(stderr) if code != 0 else "")
        if code == 0:
            report = normalized(json.loads(stdout))
            (work / "inspect.json").write_text(json.dumps(report, indent=1))
            row["report_sha"] = sha(json.dumps(report, sort_keys=True).encode())
            row["summary"] = {key: report.get(key) for key in
                              ("chains", "solute_atoms", "residues", "solute_charge", "unsupported_residues",
                               "missing_heavy_atoms")}
            row["summary"]["glycans"] = [[g.get("attachment_site"), g.get("residue_count"), g.get("wurcs")]
                                         for g in report.get("glycans", [])]
    elif command == "fix":
        code, stdout, stderr, seconds = run(
            # the recorded comparison ran fix with all missing residues (then the default)
            [args.glysys, "fix", str(path), "-o", str(work / "fixed.pdb"), "--report", str(work / "fix.json"),
             "--missing-residues", "all"] + ccd,
            args.timeout)
        row.update(exit=code, seconds=seconds, error=error_line(stderr) if code != 0 else "")
        if code == 0:
            report = normalized(json.loads((work / "fix.json").read_text()))
            report.pop("output_sha256", None)
            (work / "fix.json").write_text(json.dumps(report, indent=1))
            row["report_sha"] = sha(json.dumps(report, sort_keys=True).encode())
            output = work / "fixed.pdb" if (work / "fixed.pdb").exists() else work / "fixed.cif"
            row["output_format"] = output.suffix[1:]
            row["output_sha"] = sha(output.read_bytes())
            row["atoms_out"] = report.get("atoms_out")
            if args.keep_outputs:
                shutil.copy(output, work / ("kept" + output.suffix))
            output.unlink()
    else:
        out = work / "out"
        extra = ["--fix"] if command == "prepare_fix" else []
        code, stdout, stderr, seconds = run(
            [args.glysys, "prepare", str(path)] + extra + ["--no-water", "-o", str(out)] + ccd, args.timeout,
            work / "time.txt" if args.resources else None)
        row.update(exit=code, seconds=seconds, error=error_line(stderr) if code != 0 else "", **RESOURCES)
        if code == 0:
            manifest = normalized(json.loads((out / "manifest.json").read_text()))
            files = manifest.pop("output_sha256", {})
            # The snapshot embeds the report, input digest included.
            snapshot = json.loads((out / "system.snapshot.json").read_text())
            snapshot["report"] = normalized(snapshot.get("report", {}))
            snapshot["report"].pop("output_sha256", None)
            files["system.snapshot.json"] = sha(json.dumps(snapshot, sort_keys=True).encode())
            row["outputs"] = files
            row["manifest_sha"] = sha(json.dumps(manifest, sort_keys=True).encode())
            row["total_atoms"] = manifest.get("total_atoms")
            row["solute_charge"] = manifest.get("solute_charge")
            row["glycans"] = [[g.get("attachment_site"), g.get("residue_count"), g.get("wurcs")]
                              for g in manifest.get("glycans", [])]
            (work / "manifest.json").write_text(json.dumps(manifest, indent=1))
            if args.keep_outputs:
                for name in ("system.pdb", "system.cif"):
                    if (out / name).exists():
                        shutil.copy(out / name, work / name)
            shutil.rmtree(out, ignore_errors=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--cif-dir", required=True)
    parser.add_argument("--glysys", required=True)
    parser.add_argument("--ccd-cache", required=True)
    parser.add_argument("--gemmi-python", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--variants", default="pdb,pdbnm,cif,cif3")
    parser.add_argument("--commands", default="inspect,fix,prepare_fix,prepare")
    parser.add_argument("--keep-outputs", action="store_true")
    parser.add_argument("--resources", action="store_true",
                        help="record peak RSS and CPU time of prepare commands with /usr/bin/time")
    parser.add_argument("--only", help="file of 'ID COMMAND' lines: run only these (entry, command) pairs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = set()
    if results.exists():
        for line in results.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["id"], row["variant"], row["command"]))
    ids = [line.strip() for line in Path(args.ids).read_text().split() if line.strip()]
    only = None
    if args.only:
        only = {tuple(line.split()[:2]) for line in Path(args.only).read_text().splitlines() if line.strip()}
    jobs = []
    for entry in ids:
        variants = prepare_inputs(entry, args, out / "inputs" / entry)
        for variant, path in variants.items():
            for command in args.commands.split(","):
                if only is not None and (entry, command) not in only:
                    continue
                if (entry, variant, command) not in done:
                    jobs.append((entry, variant, str(path), command))
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(args.workers) as pool, results.open("a") as handle:
        futures = [pool.submit(job, entry, variant, path, command, args) for entry, variant, path, command in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if count % 50 == 0:
                print(f"{count}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
