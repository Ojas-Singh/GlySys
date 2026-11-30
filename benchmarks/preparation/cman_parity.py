#!/usr/bin/env python3
"""Parity of GlySys prmtops of C-mannosylated tryptophan with tleap.

    cman_parity.py build   --name NAME --input PDB --out DIR --glysys BIN --glysys-data DATA/amber --amberhome ENV
                           [--fix] [--ff ff14sb|ff19sb] [--frcmod new|full] [--ccd-cache DIR]
    cman_parity.py compare --name NAME --out DIR

build: `glysysbuilder prepare INPUT --no-water -o glysys` (`--fix` for a raw PDB entry), then tleap reads
GlySys's own `system.pdb` (TER after every non-polymer residue, a `bond` command for every contact between
residues that is not a polymer chain bond, found from the coordinates as in parity.py), with the leaprc files of
the force field in tleap's usual order, `loadoff` of the C-mannosyl library (TRC, ChA: data/amber/lib/cman_trp.lib)
and `loadamberparams` of its frcmod. The frcmod is either `new` (default: only the lines that hold the
Trp CD1 - sugar C1 bond (CW-Cg) as two bonded atoms, which is what GlySys loads) or `full` (the file as supplied,
which restates ff14SB and GLYCAM06j-1 terms taken from a prmtop; one of them differs, see the audit).

compare: parity.compare_system (ParmEd per-atom charge/type/LJ, every bond/angle/torsion/improper with its
parameters, OpenMM energies at the same coordinates) written to DIR/NAME/comparison.json.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity as P  # noqa: E402
import ffparity as F  # noqa: E402

P.AMINO.update({"TRC", "ACE", "NHE", "NME"})  # the C-mannosylated tryptophan and the caps are protein residues for the TER/bond logic

PAIR = ("CW", "Cg")


def adjacent(types):
    return any({types[i], types[i + 1]} == set(PAIR) for i in range(len(types) - 1))


def new_frcmod(source, target):
    """The lines of the C-mannosyl frcmod that hold the CW-Cg pair as bonded atoms (the new terms)."""
    out, section, keep_prev = [], None, False
    lines = Path(source).read_text().splitlines()
    out.append("C-mannosyl Trp: the CW-Cg lines of the C-mannosyl frcmod")
    emitted = set()
    for line in lines[1:]:
        t = line.strip()
        key = t[:4] if (len(t) >= 4 and t.isalpha()) else t
        if key in ("MASS", "BOND", "ANGL", "DIHE", "IMPR", "NONB"):
            section, keep_prev = key, False
            continue
        if not t:
            continue
        width = {"BOND": 5, "ANGL": 8, "DIHE": 11, "IMPR": 11}.get(section)
        if width is None:
            continue
        types = [x.strip() for x in line[:width].split("-")]
        valid = len(types) == {"BOND": 2, "ANGL": 3, "DIHE": 4, "IMPR": 4}[section] and all(types)
        if not valid:
            take = keep_prev and section == "DIHE"
        elif section == "IMPR":
            outer = [types[0], types[1], types[3]]
            take = (types[2] == PAIR[0] and PAIR[1] in outer) or (types[2] == PAIR[1] and PAIR[0] in outer)
        else:
            take = adjacent(types)
        keep_prev = take
        if take:
            if section not in emitted:
                if emitted:
                    out.append("")  # LEaP ends a section at a blank line
                out.append({"BOND": "BOND", "ANGL": "ANGLE", "DIHE": "DIHE", "IMPR": "IMPROPER"}[section])
                emitted.add(section)
            out.append(line)
    out.append("")
    Path(target).write_text("\n".join(out) + "\n")


def leaprc(ff, residues):
    protein = {"ff14sb": "leaprc.protein.ff14SB", "ff19sb": "leaprc.protein.ff19SB"}[ff]
    files = [protein]
    if ff == "ff14sb":
        files += ["leaprc.DNA.OL15", "leaprc.RNA.OL3"]
    files += ["leaprc.GLYCAM_06j-1", "leaprc.water.tip3p"]
    return files


def build(args):
    directory = Path(args.out) / args.name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    shutil.copy(args.input, directory / "input.pdb")
    record = {"name": args.name, "ff": args.ff, "frcmod": args.frcmod, "fix": args.fix}
    cmd = [args.glysys, "prepare", "input.pdb", "--no-water", "-o", "glysys"]
    if args.fix:
        cmd.insert(3, "--fix")
    if args.ccd_cache:
        cmd += ["--ccd-cache", args.ccd_cache, "--offline"]
    if args.ff == "ff19sb":
        cmd += ["--protein-ff", "ff19sb"]
    code, out, err, seconds = P.run(cmd, directory)
    record["glysys"] = {"command": " ".join(["glysysbuilder"] + cmd[1:]), "exit": code, "seconds": seconds,
                        "error": err.strip().splitlines()[-1] if code != 0 and err.strip() else None}
    if code != 0:
        (directory / "build.json").write_text(json.dumps(record, indent=1))
        print(f"{args.name}: GlySys failed: {record['glysys']['error']}")
        return 1
    data = Path(args.glysys_data)
    residues = P.read_pdb(directory / "glysys" / "system.pdb")
    libs = [("off", str(data / "lib" / "cman_trp.lib"))]
    commands, notes = P.write_tleap_input(residues, directory, libs)
    commands = [c for c in commands if not c.startswith("source ")]
    rc = [f"source {x}" for x in leaprc(args.ff, residues)]
    frcmod = directory / "frcmod.cman"
    if args.frcmod == "new":
        new_frcmod(data / "parm" / "frcmod.cman_trp", frcmod)
    else:
        shutil.copy(data / "parm" / "frcmod.cman_trp", frcmod)
    at = commands.index("m = loadpdb tleap.pdb")
    commands[at:at] = [f"loadamberparams {frcmod.name}"]
    commands = rc + commands
    commands = P.tleap_charges(args.amberhome, directory, commands, notes)
    (directory / "leap.in").write_text("\n".join(commands) + "\n")
    env = dict(os.environ, AMBERHOME=args.amberhome)
    code, out, err, seconds = P.run([f"{args.amberhome}/bin/tleap", "-f", "leap.in"], directory, env)
    (directory / "tleap.log").write_text(out + err)
    ok = code == 0 and (directory / "tleap.prmtop").exists() and (directory / "tleap.prmtop").stat().st_size > 0
    record["tleap"] = {"exit": code, "ok": ok, "seconds": seconds, "bond_commands": notes["bond_commands"],
                       "warnings": [l.strip() for l in out.splitlines() if l.strip().startswith(("WARNING", "Warning", "Error", "ERROR", "FATAL"))][:40]}
    (directory / "build.json").write_text(json.dumps(record, indent=1))
    print(f"{args.name}: GlySys ok, tleap {'ok' if ok else 'FAILED'}")
    return 0 if ok else 1


def compare(args):
    directory = Path(args.out) / args.name
    result = P.compare_system(directory)
    # CMAP terms (ff19SB): the residues in a CMAP list get a grid, TRC (in none) and the residues next to it keep theirs
    g = F.parmed_parameters(directory / "glysys" / "system.prmtop")
    t = F.parmed_parameters(directory / "tleap.prmtop")
    result["cmaps"] = F.cmap_differences(g["cmaps"], t["cmaps"])
    (directory / "comparison.json").write_text(json.dumps(result, indent=1, default=str))
    show(args.name, result)


def show(name, r):
    print(f"== {name}: comparable={r.get('comparable')} atoms={r['atoms']} residues_equal={r['residues_equal']}")
    if not r.get("comparable"):
        print("  only GlySys:", r["atoms_only_glysys"][:10], "only tleap:", r["atoms_only_tleap"][:10])
        return
    print(f"  charge max diff {r['charge_max_abs_diff']:.2e}, types differ {r['atom_types_differ']}, "
          f"LJ rmin {r['lj_rmin_max_abs_diff']:.1e} eps {r['lj_epsilon_max_abs_diff']:.1e}, total charge {r['total_charge']}")
    for k in ("bonds", "angles", "propers", "impropers"):
        t = r[k]
        print(f"  {k}: glysys {t['glysys']} tleap {t['tleap']} only_glysys {t['only_glysys']} only_tleap {t['only_tleap']} "
              f"differ {t['parameters_differ']} max_abs {t['max_abs_diff']}"
              + (f" order_differs {t['atom_order_differs']}" if k == "impropers" else ""))
    if "cmaps" in r:
        c = r["cmaps"]
        print(f"  cmaps: glysys {c['glysys']} tleap {c['tleap']} only_glysys {c['only_glysys']} only_tleap {c['only_tleap']} differ {c['parameters_differ']}")
    print("  duplicate terms", r["duplicate_terms"]["glysys"], r["duplicate_terms"]["tleap"])
    print("  energies |glysys - tleap| (kcal/mol):", {k: f"{v:.2e}" for k, v in r["energy_abs_diff"].items()})
    print("  counts", r["counts_glysys"], r["counts_tleap"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--input", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--glysys", required=True)
    b.add_argument("--glysys-data", required=True)
    b.add_argument("--amberhome", required=True)
    b.add_argument("--fix", action="store_true")
    b.add_argument("--ff", default="ff14sb", choices=["ff14sb", "ff19sb"])
    b.add_argument("--frcmod", default="new", choices=["new", "full"])
    b.add_argument("--ccd-cache")
    c = sub.add_parser("compare")
    c.add_argument("--name", required=True)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "build":
        sys.exit(build(args))
    compare(args)


if __name__ == "__main__":
    main()
