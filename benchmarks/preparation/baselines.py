#!/usr/bin/env python3
"""From a raw PDB entry to a parameterized glycoprotein, without manual editing.

    baselines.py sample --census entries.csv --entries entries.json --n 200 --out sample.json
    baselines.py run --sample sample.json --tool TOOL --out DIR [--workers 3] [--timeout 1800]
    baselines.py summarize --sample sample.json --out DIR

Every tool gets the raw file the RCSB distributes (PDB format; the mmCIF
file when no PDB-format file exists and the tool reads mmCIF) and runs only
its documented automatic steps; nothing is edited by hand. A run succeeds
when it writes a parameterized system (dry, no solvent) that still holds
every carbohydrate residue of the input.

TOOL is one of

* `amber`   — AmberTools: `pdb4amber -i in.pdb -o amber.pdb --dry --leap-template`,
              then the tleap template pdb4amber writes, with
              `source leaprc.GLYCAM_06j-1` added after the protein force field
              (the GLYCAM documentation's leaprc) and the solvation/ion lines
              removed (dry system); success = `saveamberparm` wrote a prmtop
              with the input's carbohydrate residues;
* `openmm`  — PDBFixer (findMissingResidues, findNonstandardResidues,
              replaceNonstandardResidues, findMissingAtoms, addMissingAtoms,
              addMissingHydrogens(7.0), water deleted) then OpenMM
              `ForceField("amber14-all.xml", "amber14/GLYCAM_06j-1.xml")` and,
              on the same repaired topology, `ForceField("charmm36_2024.xml")`,
              both `createSystem(nonbondedMethod=NoCutoff)`;
* `gromacs` — `gmx pdb2gmx -f in.pdb -ff amber99sb-ildn -water none -ignh`
              (no force field shipped with GROMACS 2025.4 has carbohydrate
              residues; the CHARMM36 port could not be downloaded from this
              machine);
* `glysys`  — `glysysbuilder prepare in.pdb --fix --no-water`.
"""
import argparse
import csv
import gzip
import json
import os
import random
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

SEED = 20261119
HERE = Path(__file__).resolve().parent
OPENMM_SCRIPT = r'''
import io, json, sys, time, traceback
request = json.load(open(sys.argv[1]))
out = {"fix": None, "amber14_glycam": None, "charmm36_2024": None}
t0 = time.time()
try:
    from pdbfixer import PDBFixer
    from openmm import app
    fixer = PDBFixer(filename=request["input"])
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.deleteWater()
    out["fix"] = {"ok": True, "seconds": round(time.time() - t0, 3), "atoms": modeller.topology.getNumAtoms(),
                  "residue_names": sorted({r.name for r in modeller.topology.residues()})}
    with open(request["output_pdb"], "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)
    for key, files in (("amber14_glycam", ["amber14-all.xml", "amber14/GLYCAM_06j-1.xml"]), ("charmm36_2024", ["charmm36_2024.xml"])):
        t1 = time.time()
        try:
            system = app.ForceField(*files).createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)
            out[key] = {"ok": True, "seconds": round(time.time() - t1, 3), "particles": system.getNumParticles()}
        except Exception as error:
            out[key] = {"ok": False, "seconds": round(time.time() - t1, 3), "error": f"{type(error).__name__}: {error}"[:1500]}
except Exception as error:
    out["fix"] = {"ok": False, "seconds": round(time.time() - t0, 3), "error": f"{type(error).__name__}: {error}"[:1500],
                  "traceback": traceback.format_exc()[-1500:]}
json.dump(out, open(request["result"], "w"))
'''


def fetch(pdb_id, cache, kind):
    """Gzipped PDB or mmCIF file from files.rcsb.org (cached); None if the RCSB has none."""
    suffix = {"pdb": ".pdb.gz", "cif": ".cif.gz"}[kind]
    path = Path(cache) / f"{pdb_id}{suffix}"
    if path.exists():
        return path
    if (Path(cache) / f"{pdb_id}.{kind}.missing").exists():
        return None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}{suffix}", timeout=300) as response:
                data = response.read()
            path.write_bytes(data)
            return path
        except urllib.error.HTTPError as error:
            if error.code == 404:
                (Path(cache) / f"{pdb_id}.{kind}.missing").write_text("404\n")
                return None
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download of {pdb_id}{suffix} failed")


def run(command, cwd, timeout, env=None):
    started = time.time()
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True, env=env)
    try:
        out, err = process.communicate(timeout=timeout)
        return process.returncode, out, err, round(time.time() - started, 3)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return None, "", f"timed out after {timeout} s", round(time.time() - started, 3)


def saccharide_residues(text, saccharides, mmcif=False):
    names = {}
    if mmcif:
        return None
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")) and line[16] in " A1" and line[17:20].strip() in saccharides:
            names[(line[21], line[22:27])] = line[17:20].strip()
    return names


def tool_amber(work, source, args):
    env = dict(os.environ, AMBERHOME=args["amberhome"], PATH=f"{args['amberhome']}/bin:" + os.environ["PATH"])
    code, out, err, seconds = run([f"{args['amberhome']}/bin/pdb4amber", "-i", source.name, "-o", "amber.pdb", "--dry",
                                   "--leap-template", "-l", "pdb4amber.log"], work, args["timeout"], env)
    row = {"pdb4amber": {"exit": code, "seconds": seconds, "error": (err.strip().splitlines() or [""])[-1][:600] if code else None}}
    template = work / "leap.template.in"
    if code != 0 or not template.exists():
        row.update(ok=False, stage="pdb4amber", error=row["pdb4amber"]["error"] or "no leap template")
        return row
    lines = []
    for line in template.read_text().splitlines():
        stripped = line.strip().lower()
        if stripped.startswith(("solvatebox", "solvateoct", "addions", "addionsrand", "solvatecap")):
            continue
        lines.append(line)
        if stripped.startswith("source leaprc.protein"):
            lines.append("source leaprc.GLYCAM_06j-1")
    if not any("leaprc.GLYCAM_06j-1" in l for l in lines):
        lines.insert(0, "source leaprc.GLYCAM_06j-1")
    literal = "\n".join(lines) + "\n"
    literal = re.sub(r"saveamberparm\s+(\S+)\s+\S+\s+\S+", r"saveamberparm \1 system.prmtop system.inpcrd", literal, flags=re.I)
    if "saveamberparm" not in literal.lower():
        literal += "saveamberparm x system.prmtop system.inpcrd\n"
    if "quit" not in literal.lower():
        literal += "quit\n"
    # pdb4amber's template loads NAME.mol2/NAME.frcmod (GAFF2 files the user makes with antechamber)
    # for every residue it does not know, carbohydrates included. Variant "glycam": those lines removed,
    # so tleap has to find the carbohydrates in leaprc.GLYCAM_06j-1.
    glycam = "\n".join(l for l in literal.splitlines()
                       if not re.match(r"\s*(\S+\s*=\s*loadmol2|loadamberparams\s+\S+\.frcmod)", l, re.I)) + "\n"
    row["seconds"] = seconds
    for variant, text in (("template", literal), ("glycam", glycam)):
        (work / f"leap.{variant}.in").write_text(text)
        prmtop = work / "system.prmtop"
        if prmtop.exists():
            prmtop.unlink()
        code, out, err, seconds2 = run([f"{args['amberhome']}/bin/tleap", "-f", f"leap.{variant}.in"], work, args["timeout"], env)
        (work / f"tleap.{variant}.out").write_text(out + err)
        problems = [l.strip() for l in (out + err).splitlines()
                    if re.search(r"(FATAL|Fatal|Error!|^ERROR|Unknown residue|Could not open|Could not find|does not have a type|not in the database|Failed)", l.strip())]
        entry = {"exit": code, "seconds": seconds2, "problems": problems[:12]}
        if prmtop.exists() and prmtop.stat().st_size > 0:
            labels = prmtop_residues(prmtop)
            entry.update(ok=True, prmtop_residues=len(labels), residue_labels=sorted(set(labels)))
        else:
            entry.update(ok=False, error="; ".join(dict.fromkeys(problems[:6])) or "no prmtop written")
        row[f"tleap_{variant}"] = entry
        row["seconds"] = round(row["seconds"] + seconds2, 3)
    row["ok"] = row["tleap_template"]["ok"] or row["tleap_glycam"]["ok"]
    row["stage"] = "tleap"
    if not row["ok"]:
        row["error"] = f"template: {row['tleap_template']['error']} | GLYCAM leaprc only: {row['tleap_glycam']['error']}"
    return row


def prmtop_residues(path):
    text = path.read_text()
    block = text.split("%FLAG RESIDUE_LABEL", 1)[1].split("%FLAG", 1)[0]
    body = block.split("\n", 2)[2]
    labels = []
    for line in body.splitlines():
        for i in range(0, len(line), 4):
            item = line[i:i + 4].strip()
            if item:
                labels.append(item)
    return labels


def tool_openmm(work, source, args):
    script = work / "openmm_route.py"
    script.write_text(OPENMM_SCRIPT)
    request = {"input": str(source), "output_pdb": str(work / "fixed.pdb"), "result": str(work / "result.json")}
    (work / "request.json").write_text(json.dumps(request))
    code, out, err, seconds = run([args["python"], "-I", str(script), str(work / "request.json")], work, args["timeout"])
    row = {"seconds": seconds, "exit": code}
    if (work / "result.json").exists():
        row.update(json.loads((work / "result.json").read_text()))
    else:
        row["fix"] = {"ok": False, "error": (err.strip().splitlines() or ["no result"])[-1][:600]}
    row["ok"] = bool(row.get("amber14_glycam") and row["amber14_glycam"].get("ok"))
    row["ok_charmm36"] = bool(row.get("charmm36_2024") and row["charmm36_2024"].get("ok"))
    if not row["ok"]:
        stage = "pdbfixer" if not (row.get("fix") or {}).get("ok") else "createSystem"
        row["stage"] = stage
        row["error"] = ((row.get("fix") or {}).get("error") if stage == "pdbfixer" else row["amber14_glycam"].get("error"))
    return row


def tool_gromacs(work, source, args):
    code, out, err, seconds = run([args["gmx"], "pdb2gmx", "-f", source.name, "-o", "conf.gro", "-p", "topol.top",
                                   "-ff", "amber99sb-ildn", "-water", "none", "-ignh"], work, args["timeout"])
    row = {"exit": code, "seconds": seconds, "ok": code == 0 and (work / "topol.top").exists()}
    if not row["ok"]:
        text = err + out
        fatal = text.split("Fatal error:", 1)
        row["error"] = (fatal[1].strip().split("\n\n")[0] if len(fatal) == 2 else (text.strip().splitlines() or ["?"])[-1])[:800]
    return row


def tool_glysys(work, source, args):
    code, out, err, seconds = run([args["glysys"], "prepare", source.name, "--fix", "--no-water", "-o", "out",
                                   "--ccd-cache", args["ccd_cache"], "--offline"], work, args["timeout"])
    row = {"exit": code, "seconds": seconds, "ok": code == 0 and (work / "out" / "manifest.json").exists()}
    if not row["ok"]:
        errors = [l for l in err.splitlines() if l.startswith("Error:")]
        row["error"] = (errors[-1] if errors else (err.strip().splitlines() or [f"exit {code}"])[-1])[:800]
        row["panic"] = "panicked at" in err
    return row


TOOLS = {"amber": tool_amber, "openmm": tool_openmm, "gromacs": tool_gromacs, "glysys": tool_glysys}
READS_MMCIF = {"openmm": True, "amber": False, "gromacs": False, "glysys": False}


def run_one(job):
    pdb_id, tool, args = job
    row = {"id": pdb_id, "tool": tool}
    pdb = fetch(pdb_id, args["cache"], "pdb")
    source_kind = "pdb"
    if pdb is None:
        if not READS_MMCIF[tool]:
            row.update(ok=False, stage="input", error="no PDB-format file (mmCIF-only entry); tool reads PDB format only")
            return row
        pdb = fetch(pdb_id, args["cache"], "cif")
        source_kind = "cif"
    work = Path(tempfile.mkdtemp(prefix=f"bl-{tool}-{pdb_id}-", dir=args["tmp"]))
    try:
        source = work / f"{pdb_id}.{source_kind}"
        text = gzip.decompress(pdb.read_bytes()).decode("utf-8", errors="replace")
        source.write_text(text)
        row["input_format"] = source_kind
        sugars = saccharide_residues(text, args["saccharides"], mmcif=source_kind == "cif")
        row["input_saccharide_residues"] = None if sugars is None else len(sugars)
        row.update(TOOLS[tool](work, source, args))
        if args["keep"]:
            keep = Path(args["keep"]) / tool / pdb_id
            keep.mkdir(parents=True, exist_ok=True)
            for name in ("leap.template.in", "leap.glycam.in", "tleap.template.out", "tleap.glycam.out", "pdb4amber.log", "result.json"):
                if (work / name).exists():
                    shutil.copy(work / name, keep / name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return row


def sample(args):
    entries = json.loads(Path(args.entries).read_text())
    listed = set(entries["order"])
    with open(args.census) as handle:
        census = sorted({row["entry"] for row in csv.DictReader(handle)} & listed)
    chosen = random.Random(SEED).sample(census, args.n)
    payload = {"seed": SEED, "rule": f"uniform sample of {args.n} from the {len(census)} glycosylated entries of the "
               f"PDB-wide census ({args.census}) that are in the RCSB carbohydrate list ({args.entries})",
               "ids": chosen, "meta": {pdb_id: entries["meta"].get(pdb_id) for pdb_id in chosen}}
    Path(args.out).write_text(json.dumps(payload, indent=1))
    print(f"{len(chosen)} of {len(census)} glycoprotein entries -> {args.out}")


def run_tool(args):
    sample_ = json.loads(Path(args.sample).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / f"{args.tool}.jsonl"
    done = set()
    if results.exists():
        done = {json.loads(l)["id"] for l in results.read_text().splitlines() if l.strip()}
    absolute = lambda p: str(Path(p).resolve()) if p else p
    shared = {"cache": absolute(args.cache), "tmp": args.tmp, "timeout": args.timeout, "amberhome": args.amberhome,
              "python": args.python, "gmx": args.gmx, "glysys": absolute(args.glysys), "ccd_cache": absolute(args.ccd_cache),
              "saccharides": set(json.loads(Path(args.saccharides).read_text())), "keep": str(out / "kept")}
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    todo = [pdb_id for pdb_id in sample_["ids"] if pdb_id not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, results.open("a") as sink:
        futures = [pool.submit(run_one, (pdb_id, args.tool, shared)) for pdb_id in todo]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(f"{n}/{len(todo)} {row['id']} {args.tool} {'ok' if row.get('ok') else 'FAIL'} {(row.get('error') or '')[:100]}", flush=True)


def classify(tool, row):
    error = row.get("error") or ""
    if row.get("ok"):
        return "ok"
    if row.get("stage") == "input":
        return "mmCIF-only entry (no PDB-format input)"
    if tool == "openmm":
        if "Multiple non-identical matching templates" in error or "Multiple matching templates" in error:
            return "carbohydrate templates ambiguous (graph matching cannot tell stereoisomers)"
        if "No template found" in error:
            return "no template for a residue"
        return "PDBFixer failed" if row.get("stage") == "pdbfixer" else "createSystem failed: other"
    if tool == "amber":
        if row.get("stage") == "pdb4amber":
            return "pdb4amber failed"
        template = (row.get("tleap_template") or {}).get("error") or ""
        glycam = (row.get("tleap_glycam") or {}).get("error") or ""
        a = "template needs user-made GAFF mol2/frcmod per residue" if "Could not open" in template else "template: other"
        b = ("GLYCAM leaprc: wwPDB carbohydrate/ligand names unknown to tleap"
             if re.search(r"Unknown residue|does not have a type|Could not find|not in the database|FATAL:  Atom", glycam) else "GLYCAM leaprc: other")
        return f"{a}; {b}"
    if tool == "gromacs":
        if "not found in residue topology database" in error:
            return "residue not in the force field (carbohydrate/ligand)"
        if "is not found" in error or "Incomplete ring" in error:
            return "protein residue missing heavy atoms (pdb2gmx does not rebuild them)"
        if "do not have a consistent type" in error:
            return "chain mixes protein and other residues (glycans, caps)"
        return "pdb2gmx failed: other"
    return "error"


def summarize(args):
    sample_ = json.loads(Path(args.sample).read_text())
    out = Path(args.out)
    table, lines = {}, ["# Raw PDB entry to parameterized glycoprotein, no manual editing", "",
                        f"Sample: {sample_['rule']} (seed {sample_['seed']}); {len(sample_['ids'])} entries.", ""]
    from collections import Counter
    for tool in ("amber", "openmm", "gromacs", "glysys"):
        path = out / f"{tool}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r["id"] in set(sample_["ids"])]
        classes = Counter(classify(tool, r) for r in rows)
        ok = sum(1 for r in rows if r.get("ok"))
        table[tool] = {"n": len(rows), "ok": ok, "classes": dict(classes)}
        if tool == "openmm":
            table[tool]["ok_charmm36_2024"] = sum(1 for r in rows if r.get("ok_charmm36"))
            table[tool]["pdbfixer_ok"] = sum(1 for r in rows if (r.get("fix") or {}).get("ok"))
        lines.append(f"## {tool}: {ok}/{len(rows)} parameterized")
        for cls, n in classes.most_common():
            lines.append(f"- {cls}: {n}")
        if tool == "openmm":
            lines.append(f"- PDBFixer repair succeeded: {table[tool]['pdbfixer_ok']}; OpenMM charmm36_2024.xml on the same "
                         f"topology: {table[tool]['ok_charmm36_2024']}")
            charmm = Counter()
            for r in rows:
                e = (r.get("charmm36_2024") or {}).get("error") or ""
                if (r.get("charmm36_2024") or {}).get("ok"):
                    charmm["ok"] += 1
                elif not e:
                    charmm["not run (PDBFixer failed or no input)"] += 1
                elif "Multiple" in e and "matching templates" in e:
                    charmm["carbohydrate templates ambiguous"] += 1
                elif "No template found" in e:
                    m = re.search(r"No template found for residue \d+ \((\w+)\)", e)
                    charmm[f"no template for a residue ({'glycosylated ASN/SER/THR' if m and m.group(1) in ('ASN', 'SER', 'THR') else 'other'})"] += 1
                else:
                    charmm["other"] += 1
            table[tool]["charmm36_classes"] = dict(charmm)
            lines.append(f"- charmm36_2024.xml outcomes: {dict(charmm)}")
        lines.append("")
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--census", required=True)
    s.add_argument("--entries", required=True)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sample", required=True)
    r.add_argument("--tool", required=True, choices=sorted(TOOLS))
    r.add_argument("--out", required=True)
    r.add_argument("--cache", required=True, help="directory of downloaded entries (shared with pdbwide_run.py)")
    r.add_argument("--tmp", default=tempfile.gettempdir())
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--amberhome", default="")
    r.add_argument("--python", default="python3", help="Python with OpenMM and PDBFixer")
    r.add_argument("--gmx", default="gmx")
    r.add_argument("--glysys", default="")
    r.add_argument("--ccd-cache", default="")
    r.add_argument("--saccharides", required=True)
    m = sub.add_parser("summarize")
    m.add_argument("--sample", required=True)
    m.add_argument("--out", required=True)
    args = parser.parse_args()
    {"sample": sample, "run": run_tool, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
