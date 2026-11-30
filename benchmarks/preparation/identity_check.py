#!/usr/bin/env python3
"""Byte identity of `glysysbuilder prepare` outputs between two builds on systems without C-mannose.

    identity_check.py --old BIN --new BIN --out DIR --ccd-cache DIR [--list SPEC.json]

SPEC.json: [{"name": ..., "input": path, "args": [...]}]. Every file the two runs write (Amber, GROMACS, snapshot,
PDB, manifest) is compared byte for byte; a run that fails must fail with the same message in both.
"""
import argparse, filecmp, json, subprocess, shutil
from pathlib import Path


def run(binary, spec, out, ccd):
    target = out / spec["name"]
    if target.exists():
        shutil.rmtree(target)
    cmd = [binary, "prepare", spec["input"], "-o", str(target), "--ccd-cache", ccd, "--offline"] + spec.get("args", [])
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    return target, done.returncode, done.stderr.strip().splitlines()[-1:] if done.returncode else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ccd-cache", required=True)
    ap.add_argument("--list", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rows = []
    for spec in json.loads(Path(a.list).read_text()):
        old, new = out / "old", out / "new"
        old.mkdir(parents=True, exist_ok=True)
        new.mkdir(parents=True, exist_ok=True)
        t_old, c_old, e_old = run(a.old, spec, old, a.ccd_cache)
        t_new, c_new, e_new = run(a.new, spec, new, a.ccd_cache)
        if c_old != 0 or c_new != 0:
            same = c_old == c_new and e_old == e_new
            rows.append((spec["name"], "both fail identically" if same else f"DIFFERENT FAILURE old {e_old} new {e_new}", 0, 0))
        else:
            files = sorted(p.name for p in t_old.iterdir())
            different = [f for f in files if not (t_new / f).exists() or not filecmp.cmp(t_old / f, t_new / f, shallow=False)]
            different += [p.name for p in t_new.iterdir() if p.name not in files]
            rows.append((spec["name"], "identical" if not different else f"DIFFERENT {different}", len(files), sum((t_old / f).stat().st_size for f in files)))
        print(rows[-1], flush=True)
    bad = [r for r in rows if r[1].startswith("DIFFERENT")]
    print(f"{len(rows)} systems, {len(bad)} differ")
    (out / "identity.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
