#!/usr/bin/env python3
"""From a raw PDB entry to a running simulation: one entry per kind of system.

    entry_to_simulation.py select --entries entries.json --dry dry.jsonl --census entries.csv --ccd-cache CCD \
        --max-dry-atoms N --out selection.json
    entry_to_simulation.py prepare --selection selection.json --glysys BIN --ccd-cache CCD --pdb-dir PDB --cif-dir CIF --out DIR
    entry_to_simulation.py md --selection selection.json --glysys-md BIN --mdp MIN NVT NPT PROD --out DIR \
        [--backend cpu] [--threads 8] [--only ID ...] [--tag cpu]
    entry_to_simulation.py openmm --selection selection.json --out DIR [--ps 1] [--threads 8]      (Python with OpenMM)
    entry_to_simulation.py grompp --selection selection.json --gmx GMX --out DIR
    entry_to_simulation.py summarize --selection selection.json --out DIR

select: every kind is defined from the PDB-wide run (`pdbwide_run.py`, dry `prepare --fix`) and the RCSB metadata in
entries.json; the entry chosen for a kind is the FIRST entry of the seeded random order (prefix covered by the dry run)
that the dry run prepared, that meets the definition, whose dry system has at most --max-dry-atoms atoms (except the
large cryo-EM kind) and that no earlier kind took. The lectin kind takes the first such entry of the random order
that is a SugarGLIDER lectin reference entry. If the random order has none, the lectin reference list is searched
next (in its order); if no entry of the kind is under the cap, the smallest prepared entry of the kind is taken.
Definitions are in KINDS.

prepare: `glysysbuilder prepare ID.pdb|ID.cif --fix -o DIR/ID/prep --ccd-cache CCD --offline` (solvated, every
default: TIP3P, 12 A padding, 0.15 M NaCl, ff14SB + GLYCAM06j-1 + Sage), timed with /usr/bin/time.
md: `glysys-md run --input DIR/ID/prep --output DIR/ID/md-TAG --gromacs-mdp ... --backend B --threads T
--trajectory dcd --trajectory-atoms solute`, timed. openmm: the written system.prmtop/inpcrd in OpenMM (PME 9 A,
HBonds constraints, LangevinMiddle 300 K, 2 fs, CPU platform unless --platform): energy, 1,000-iteration minimization, then --ps of
dynamics; energies, temperature, finite coordinates. grompp: `gmx grompp` on system.gro/system.top with a 2 fs
PME/h-bonds md mdp, -maxwarn 0.
"""
import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

GAG_PAIRS = ("DGlcpAb1-3DGalpNAc", "DGlcpAb1-3DGlcpNAc", "DGalpNAcb1-4DGlcpA", "DGlcpNAcb1-4DGlcpA",
             "LIdopAa1-3DGalpNAc", "DGalpNAcb1-4LIdopA")


def heavy_atoms(ccd_cache, code, cache={}):
    if code not in cache:
        from sage_check import read_component
        path = Path(ccd_cache) / f"{code}.cif"
        try:
            cache[code] = sum(1 for a in read_component(path)["atoms"] if a["element"].upper() not in ("H", "D"))
        except Exception:
            cache[code] = 0
    return cache[code]


def glycam_text(row):
    return " ".join(g.get("glycam") or "" for g in row["result"]["glycans"])


def is_heparin(row):
    text = glycam_text(row)
    return "LIdopA" in text and "DGlcpNS" in text


def is_gag(row):
    text = glycam_text(row)
    return any(p in text for p in GAG_PAIRS) and not is_heparin(row)


def methods(row):
    return (row.get("meta") or {}).get("methods") or []


def composition(row):
    return (row.get("meta") or {}).get("composition") or ""


KINDS = [
    ("glycoprotein", "N/O-glycosylated protein (entry in the glycosylation census), X-ray, PDB-format file",
     lambda r, c: r["id"] in c["census"] and "X-RAY DIFFRACTION" in methods(r) and r.get("format", "pdb") == "pdb"),
    ("lectin complex", "SugarGLIDER lectin reference entry (protein-carbohydrate complex), X-ray",
     lambda r, c: r["id"] in c["lectins"] and "X-RAY DIFFRACTION" in methods(r)),
    ("free glycan", "RCSB composition 'oligosaccharide' (no polymer)", lambda r, c: composition(r) == "oligosaccharide"),
    ("GAG complex", "protein with a glycosaminoglycan chain other than heparin (a GlcA/IdoA-GalNAc or GlcA-GlcNAc "
     "linkage in GlySys's glycan sequence), no IdoA + GlcNS", lambda r, c: is_gag(r) and "protein" in composition(r)),
    ("nucleic acid complex", "RCSB composition with protein and nucleic acid",
     lambda r, c: "protein/NA" in composition(r)),
    ("protein-ligand (Sage ligand)", "protein entry with a non-carbohydrate ligand of >= 15 heavy atoms (CCD) "
     "parameterized with Sage + AM1-BCC", lambda r, c: "protein" in composition(r) and any(
         not s["saccharide"] and heavy_atoms(c["ccd"], s["name"]) >= 15 for s in r["result"]["sage_residues"])),
    ("cryo-EM glycoprotein > 100k atoms", "electron microscopy, glycosylation census, dry prepared system > 100,000 atoms "
     "(no size cap)", lambda r, c: "ELECTRON MICROSCOPY" in methods(r) and r["id"] in c["census"]
     and r["result"]["total_atoms"] > 100000),
    ("mmCIF-only entry", "no PDB-format file at the RCSB (prepared from its mmCIF file)",
     lambda r, c: r.get("format") == "mmcif"),
    ("heparin complex", "protein with heparin/heparan sulfate (IdoA and GlcNS in GlySys's glycan sequence)",
     lambda r, c: is_heparin(r) and "protein" in composition(r)),
    ("NMR entry", "solution NMR structure", lambda r, c: "SOLUTION NMR" in methods(r)),
]


def run(command, cwd=None, timeout=None, env=None):
    timing = (Path(cwd or ".") / ".time.txt").resolve()
    full = ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(timing)] + command
    started = time.time()
    process = subprocess.Popen(full, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True, env=env)
    try:
        out, err = process.communicate(timeout=timeout)
        code = process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        out, err = process.communicate()
        code = None
    row = {"exit": code, "wall_seconds": round(time.time() - started, 3)}
    if timing.exists():
        parts = timing.read_text().split()
        try:
            row["cpu_seconds"] = round(float(parts[-3]) + float(parts[-2]), 3)
            row["max_rss_mb"] = round(int(parts[-1]) / 1024, 1)
        except (ValueError, IndexError):
            pass
        timing.unlink()
    return row, out, err


def select(a):
    entries = json.loads(Path(a.entries).read_text())
    rows = {}
    for line in Path(a.dry).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    with open(a.census) as handle:
        census = {row["entry"] for row in csv.DictReader(handle)}
    context = {"census": census, "lectins": set(entries["lectin_reference_entries"]), "ccd": a.ccd_cache}
    order = []
    for pdb_id in entries["order"]:
        if pdb_id not in rows:
            break
        order.append(pdb_id)
    taken, chosen = set(), []
    for name, definition, rule in KINDS:
        pick = None
        for source, ids in (("random order", order), ("lectin reference list", entries["lectin_reference_entries"])):
            for pdb_id in ids:
                r = rows.get(pdb_id)
                if r is None or r["status"] != "ok" or pdb_id in taken:
                    continue
                if not name.startswith("cryo-EM") and r["result"]["total_atoms"] > a.max_dry_atoms:
                    continue
                if rule(r, context):
                    pick = (pdb_id, source, ids.index(pdb_id))
                    break
            if pick:
                break
        if pick is None:  # none under the cap: the smallest prepared entry of this kind
            candidates = [(rows[i]["result"]["total_atoms"], i, source, ids.index(i))
                          for source, ids in (("random order", order), ("lectin reference list", entries["lectin_reference_entries"]))
                          for i in ids if i in rows and rows[i]["status"] == "ok" and i not in taken and rule(rows[i], context)]
            if candidates:
                size, i, source, position = min(candidates)
                pick = (i, source + f" (smallest of the kind: none at or under {a.max_dry_atoms} atoms)", position)
        if pick is None:
            chosen.append({"kind": name, "definition": definition, "id": None})
            continue
        r = rows[pick[0]]
        taken.add(pick[0])
        chosen.append({"kind": name, "definition": definition, "id": pick[0], "source": pick[1], "position": pick[2],
                       "format": r.get("format", "pdb"), "methods": methods(r), "composition": composition(r),
                       "released": (r.get("meta") or {}).get("released"), "dry_atoms": r["result"]["total_atoms"],
                       "glycans": [g.get("glycam") for g in r["result"]["glycans"]][:6],
                       "sage_residues": sorted({s["name"] for s in r["result"]["sage_residues"]})})
    payload = {"rule": f"first entry of the seeded random order (prefix covered by {a.dry}) prepared by the dry run, "
                       f"meeting the kind's definition, dry system <= {a.max_dry_atoms} atoms (not for the >100k kind), not "
                       f"taken by an earlier kind; then the lectin reference list; if none is under the cap, the smallest "
                       f"prepared entry of the kind", "max_dry_atoms": a.max_dry_atoms,
               "entries": chosen}
    Path(a.out).write_text(json.dumps(payload, indent=1))
    for c in chosen:
        print(c["kind"], c.get("id"), c.get("dry_atoms"), c.get("source"), c.get("position"))


def entries_of(a):
    return [e for e in json.loads(Path(a.selection).read_text())["entries"] if e["id"] and (not a.only or e["id"] in a.only)]


def prepare(a):
    out = Path(a.out)
    for e in entries_of(a):
        d = out / e["id"]
        if (d / "prepare.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        if e["format"] == "pdb":
            source = Path(a.pdb_dir) / f"{e['id']}.pdb.gz"
            name = f"{e['id']}.pdb"
        else:
            source = Path(a.cif_dir) / f"{e['id']}.cif.gz"
            name = f"{e['id']}.cif"
        shutil.copy(source, d / (name + ".gz"))
        subprocess.run(["gunzip", "-f", name + ".gz"], cwd=d, check=True)
        command = [a.glysys, "prepare", name, "--fix", "-o", "prep", "--ccd-cache", a.ccd_cache, "--offline"]
        row, outt, err = run(command, cwd=d, timeout=7200)
        row["command"] = "glysysbuilder " + " ".join(command[1:])
        row["stdout_tail"] = outt.strip()[-800:]
        row["stderr_tail"] = err.strip()[-1500:]
        if row["exit"] == 0:
            m = json.loads((d / "prep" / "manifest.json").read_text())
            row["manifest"] = {k: m.get(k) for k in ("solute_atoms", "total_atoms", "residues", "waters", "sodium_ions",
                                                     "chloride_ions", "calcium_ions", "magnesium_ions", "solute_charge",
                                                     "total_charge", "box_angstrom", "density_g_ml", "closest_contact",
                                                     "closest_heavy_atom_contact")}
            row["manifest"]["warning_codes"] = sorted({w["code"] for w in m.get("warnings", [])})
            row["files"] = {p.name: p.stat().st_size for p in sorted((d / "prep").iterdir())}
        (d / "prepare.json").write_text(json.dumps(row, indent=1))
        print(e["kind"], e["id"], row["exit"], row["wall_seconds"], (row.get("manifest") or {}).get("total_atoms"), flush=True)


def md(a):
    out = Path(a.out)
    for e in entries_of(a):
        d = out / e["id"]
        result = d / f"md-{a.tag}.json"
        if result.exists() or not (d / "prepare.json").exists():
            continue
        if json.loads((d / "prepare.json").read_text())["exit"] != 0:
            continue
        target = d / f"md-{a.tag}"
        if target.exists():
            shutil.rmtree(target)
        command = [a.glysys_md, "run", "--input", "prep", "--output", f"md-{a.tag}"]
        for mdp in a.mdp:
            command += ["--gromacs-mdp", str(Path(mdp).resolve())]
        command += ["--backend", a.backend, "--trajectory", "dcd", "--trajectory-atoms", "solute"]
        if a.threads:
            command += ["--threads", str(a.threads)]
        if a.wrap:
            command = a.wrap.split() + command
        row, outt, err = run(command, cwd=d, timeout=a.timeout)
        row["command"] = " ".join(command).replace(a.glysys_md, "glysys-md")
        row["stdout_tail"] = outt.strip()[-1500:]
        row["stderr_tail"] = err.strip()[-1500:]
        runjson = target / "run.json"
        if runjson.exists():
            row["run_json"] = json.loads(runjson.read_text())
        frames = target / "frames.jsonl"
        if frames.exists():
            lines = [json.loads(l) for l in frames.read_text().splitlines() if l.strip()]
            row["frames"] = len(lines)
            row["last_frame"] = lines[-1] if lines else None
        result.write_text(json.dumps(row, indent=1))
        print(e["kind"], e["id"], a.tag, row["exit"], row["wall_seconds"], flush=True)


def openmm_run(a):
    import numpy as np
    import openmm
    from openmm import app, unit
    out = Path(a.out)
    for e in entries_of(a):
        d = out / e["id"]
        result = d / "openmm.json"
        if result.exists() or not (d / "prep" / "system.prmtop").exists():
            continue
        row = {"platform": a.platform, "threads": a.threads if a.platform == "CPU" else None}
        t0 = time.time()
        try:
            prmtop = app.AmberPrmtopFile(str(d / "prep" / "system.prmtop"))
            inpcrd = app.AmberInpcrdFile(str(d / "prep" / "system.inpcrd"))
            system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                                         constraints=app.HBonds, rigidWater=True)
            integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
            platform = openmm.Platform.getPlatformByName(a.platform)
            properties = {"Threads": str(a.threads)} if a.platform == "CPU" else {"Precision": "mixed"}
            sim = app.Simulation(prmtop.topology, system, integrator, platform, properties)
            sim.context.setPositions(inpcrd.positions)
            if inpcrd.boxVectors is not None:
                sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)
            energy = lambda: sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            row["atoms"] = system.getNumParticles()
            row["constraints"] = system.getNumConstraints()
            row["energy_initial_kcal"] = energy()
            sim.minimizeEnergy(maxIterations=1000)
            row["energy_minimized_kcal"] = energy()
            sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 1)
            steps = int(round(a.ps / 0.002))
            t1 = time.time()
            sim.step(steps)
            row["md_seconds"] = round(time.time() - t1, 2)
            state = sim.context.getState(getEnergy=True, getPositions=True)
            dof = 3 * system.getNumParticles() - system.getNumConstraints() - 3
            ke = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            row["steps"] = steps
            row["temperature_K_end"] = 2 * ke * 1000 / (dof * 8.314462618)
            row["energy_end_kcal"] = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
            row["finite"] = bool(np.isfinite(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)).all())
            row["ok"] = row["finite"] and math.isfinite(row["energy_end_kcal"])
        except Exception as error:
            row["ok"] = False
            row["error"] = f"{type(error).__name__}: {error}"[:1000]
        row["seconds"] = round(time.time() - t0, 2)
        row["openmm"] = openmm.__version__
        result.write_text(json.dumps(row, indent=1))
        print(e["kind"], e["id"], "openmm", row.get("ok"), row.get("error", "")[:200], flush=True)


GROMPP_MDP = """integrator = md
dt = 0.002
nsteps = 500
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 0.9
rvdw = 0.9
DispCorr = EnerPres
constraints = h-bonds
constraint_algorithm = LINCS
tcoupl = V-rescale
tc-grps = System
tau_t = 0.1
ref_t = 300
gen_vel = yes
gen_temp = 300
pbc = xyz
"""


def grompp(a):
    out = Path(a.out)
    for e in entries_of(a):
        d = out / e["id"]
        result = d / "grompp.json"
        if result.exists() or not (d / "prep" / "system.top").exists():
            continue
        g = d / "gromacs"
        g.mkdir(exist_ok=True)
        (g / "md.mdp").write_text(GROMPP_MDP)
        command = [a.gmx, "grompp", "-f", "md.mdp", "-c", "../prep/system.gro", "-p", "../prep/system.top", "-o", "md.tpr",
                   "-maxwarn", "0"]
        row, outt, err = run(command, cwd=g, timeout=3600)
        text = outt + err
        row["command"] = "gmx " + " ".join(command[1:])
        row["ok"] = row["exit"] == 0 and (g / "md.tpr").exists()
        row["notes"] = text.count("NOTE ")
        row["warnings"] = text.count("WARNING ")
        row["error"] = None if row["ok"] else (text.split("Fatal error:", 1)[-1].strip()[:800] if "Fatal error" in text else text.strip()[-800:])
        for line in text.splitlines():
            if "System has non-zero total charge" in line or "net charge" in line.lower():
                row.setdefault("charge_lines", []).append(line.strip())
        (g / "grompp.log").write_text(text)
        result.write_text(json.dumps(row, indent=1))
        if (g / "md.tpr").exists():
            (g / "md.tpr").unlink()  # large; the log keeps the outcome
        print(e["kind"], e["id"], "grompp", row["ok"], flush=True)


def summarize(a):
    out = Path(a.out)
    sel = json.loads(Path(a.selection).read_text())
    lines = ["# From a PDB entry to a running simulation", "", f"Selection rule: {sel['rule']}.", "",
             "| kind | entry | format | method | dry atoms (B1) | prepare --fix (solvated): atoms | wall s | CPU s | peak MB | "
             "glysys-md 100 ps | setup+min s | ns/day | T (K) / density at 100 ps | OpenMM 1 ps (prmtop) | gmx grompp |",
             "|" + "---|" * 15]
    table = []
    for e in sel["entries"]:
        row = {"kind": e["kind"], "definition": e["definition"], "id": e["id"]}
        if not e["id"]:
            lines.append(f"| {e['kind']} | none found |" + " |" * 13)
            table.append(row)
            continue
        d = out / e["id"]
        p = json.loads((d / "prepare.json").read_text()) if (d / "prepare.json").exists() else {}
        mds = {f.stem[3:]: json.loads(f.read_text()) for f in sorted(d.glob("md-*.json"))}
        om = json.loads((d / "openmm.json").read_text()) if (d / "openmm.json").exists() else None
        gp = json.loads((d / "grompp.json").read_text()) if (d / "grompp.json").exists() else None
        row.update(selection=e, prepare=p, md=mds, openmm=om, grompp=gp)
        table.append(row)
        man = p.get("manifest") or {}
        md_cells = ["not run", "", "", ""]
        for tag, m in mds.items():
            rj = m.get("run_json") or {}
            last = m.get("last_frame") or {}
            if m.get("exit") == 0:
                md_cells = [f"ok ({tag}, {rj.get('threads')} threads, {m.get('wall_seconds')} s)",
                            f"{rj.get('setupAndMinimizationSeconds', 0):.1f}", f"{rj.get('nsPerDay', 0):.3g}",
                            f"{last.get('temperatureK', float('nan')):.1f} / {last.get('densityGMl', float('nan')):.4f}"]
            else:
                tail = (m.get("stderr_tail") or "").strip().splitlines()
                md_cells = [f"FAILED ({tag}, exit {m.get('exit')}): {' '.join(tail[-2:])[:160]}", "", "", ""]
        om_cell = "not run" if om is None else (f"ok ({om.get('platform')}; E_min {om.get('energy_minimized_kcal'):.1f}, "
                                                f"T {om.get('temperature_K_end'):.1f} K)" if om.get("ok") else f"FAILED {om.get('error', '')[:120]}")
        gp_cell = "not run" if gp is None else ("ok" if gp.get("ok") else f"FAILED {(gp.get('error') or '')[:120]}")
        lines.append(" | ".join([f"| {e['kind']}", e["id"], e["format"], "/".join(e["methods"]), str(e["dry_atoms"]),
                                 f"{'ok' if p.get('exit') == 0 else 'FAILED'} {man.get('total_atoms', '')}",
                                 str(p.get("wall_seconds", "")), str(p.get("cpu_seconds", "")), str(p.get("max_rss_mb", ""))]
                                + md_cells + [om_cell, gp_cell]) + " |")
    (out / "table.json").write_text(json.dumps({"rule": sel["rule"], "rows": table}, indent=1))
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--entries", required=True)
    s.add_argument("--dry", required=True)
    s.add_argument("--census", required=True)
    s.add_argument("--ccd-cache", required=True)
    s.add_argument("--max-dry-atoms", type=int, required=True)
    s.add_argument("--out", required=True)
    for name in ("prepare", "md", "openmm", "grompp", "summarize"):
        q = sub.add_parser(name)
        q.add_argument("--selection", required=True)
        q.add_argument("--out", required=True)
        q.add_argument("--only", nargs="*")
        if name == "prepare":
            q.add_argument("--glysys", required=True)
            q.add_argument("--ccd-cache", required=True)
            q.add_argument("--pdb-dir", required=True)
            q.add_argument("--cif-dir", required=True)
        if name == "md":
            q.add_argument("--glysys-md", required=True)
            q.add_argument("--mdp", nargs="+", required=True)
            q.add_argument("--backend", default="cpu")
            q.add_argument("--threads", type=int, default=8)
            q.add_argument("--tag", default="cpu")
            q.add_argument("--wrap", help="command prefix, e.g. 'flock LOCKFILE'")
            q.add_argument("--timeout", type=float, default=None)
        if name == "openmm":
            q.add_argument("--ps", type=float, default=1.0)
            q.add_argument("--threads", type=int, default=8)
            q.add_argument("--platform", default="CPU", help="OpenMM platform (CPU, CUDA, OpenCL, Reference)")
        if name == "grompp":
            q.add_argument("--gmx", required=True)
    a = p.parse_args()
    {"select": select, "prepare": prepare, "md": md, "openmm": openmm_run, "grompp": grompp, "summarize": summarize}[a.command](a)


if __name__ == "__main__":
    main()
