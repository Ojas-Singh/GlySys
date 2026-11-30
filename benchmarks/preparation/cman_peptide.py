#!/usr/bin/env python3
"""Build a small peptide with one C-mannosylated tryptophan from the C-mannosyl library, with tleap and OpenMM.

    cman_peptide.py --out DIR --amberhome ENV [--capped | --uncapped]

tleap builds the peptide (ACE-ALA-TRC-ALA-NHE, or NALA-ALA-TRC-ALA-CALA uncapped: TRC has no terminal form; the terminal residues are written as ALA);
the mannosyl residue ChA is placed on CD1 by the rigid-body fit of the library's own TRC ring onto the peptide's,
which keeps the pose the library's two units have (C1-CD1 1.57 A); tleap bonds CD1-C1 and OpenMM minimizes the
whole molecule in vacuum (ff14SB + GLYCAM06j-1 + the library's link terms). Writes DIR/NAME.pdb (all atoms, residue names TRC and
ChA as the library names them).
"""
import argparse, os, re, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cman_parity as C  # noqa: E402


def lib_positions(lib, unit):
    pos, names, section = [], [], None
    for line in Path(lib).read_text().splitlines():
        m = re.match(r"!entry\.(\S+)\.unit\.(\S+)", line)
        if m:
            section = (m.group(1), m.group(2).split()[0])
            continue
        if section == (unit, "positions") and not line.startswith("!"):
            pos.append([float(x) for x in line.split()])
        if section == (unit, "atoms") and not line.startswith("!"):
            names.append(line.split('"')[1])
    return dict(zip(names, pos))


def kabsch(p, q):
    """R, t with R p + t ~ q."""
    pc, qc = p.mean(0), q.mean(0)
    h = (p - pc).T @ (q - qc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return r, qc - r @ pc


def run(cmd, cwd, env):
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    return out.returncode, out.stdout + out.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--amberhome", required=True)
    ap.add_argument("--data", required=True, help="data/amber of the repository")
    ap.add_argument("--uncapped", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, AMBERHOME=a.amberhome)
    data = Path(a.data)
    lib = data / "lib" / "cman_trp.lib"
    C.new_frcmod(data / "parm" / "frcmod.cman_trp", out / "frcmod.cman")
    seq = "NALA ALA TRC ALA CALA" if a.uncapped else "ACE ALA TRC ALA NHE"
    trc_index = 3
    header = ["source leaprc.protein.ff14SB", "source leaprc.GLYCAM_06j-1", f"loadoff {lib}", f"loadamberparams {out / 'frcmod.cman'}"]
    (out / "pep.in").write_text("\n".join(header + [f"p = sequence {{ {seq} }}", "savepdb p pep.pdb", "quit"]) + "\n")
    code, log = run([f"{a.amberhome}/bin/tleap", "-f", "pep.in"], out, env)
    assert (out / "pep.pdb").exists(), log[-2000:]
    # parse the peptide, align ChA
    lines = [l for l in (out / "pep.pdb").read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
    ring = ["CB", "CG", "CD1", "NE1", "CE2", "CZ2", "CH2", "CZ3", "CE3", "CD2"]
    pos = {}
    for l in lines:
        if int(l[22:26]) == trc_index and l[17:20] == "TRC":
            pos[l[12:16].strip()] = [float(l[30:38]), float(l[38:46]), float(l[54 - 8:54])]
    ref = lib_positions(lib, "TRC")
    sugar = lib_positions(lib, "ChA")
    r, t = kabsch(np.array([ref[n] for n in ring]), np.array([pos[n] for n in ring]))
    sugar_names = list(sugar)
    placed = {n: r @ np.array(sugar[n]) + t for n in sugar_names}
    # the sugar atoms as PDB records after the peptide
    rec = []
    n = len(lines)
    for i, name in enumerate(sugar_names):
        x, y, z = placed[name]
        elem = re.sub(r"[0-9]", "", name)[0]
        rec.append(f"HETATM{n + i + 1:5d} {name:<4s} ChA A{trc_index + 100:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2}")
    combined = [l for l in (out / "pep.pdb").read_text().splitlines() if l.startswith(("ATOM", "HETATM"))] + ["TER"] + rec + ["TER", "END"]
    (out / "start.pdb").write_text("\n".join(combined) + "\n")
    count = len(seq.split())
    cmds = header + ["m = loadpdb start.pdb", f"bond m.{trc_index}.CD1 m.{count + 1}.C1", "check m", "charge m",
                     "saveamberparm m start.prmtop start.inpcrd", "quit"]
    (out / "start.in").write_text("\n".join(cmds) + "\n")
    code, log = run([f"{a.amberhome}/bin/tleap", "-f", "start.in"], out, env)
    assert (out / "start.prmtop").exists(), log[-3000:]
    print([l for l in log.splitlines() if "Total unperturbed charge" in l or "Warning" in l or "Error" in l])
    # minimize in vacuum
    py = f"""
import sys
from openmm import app, unit, openmm
prmtop = app.AmberPrmtopFile('start.prmtop'); inpcrd = app.AmberInpcrdFile('start.inpcrd')
system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, constraints=None)
integrator = openmm.VerletIntegrator(0.001)
sim = app.Simulation(prmtop.topology, system, integrator, openmm.Platform.getPlatformByName('CPU'))
sim.context.setPositions(inpcrd.positions)
print('E0', sim.context.getState(getEnergy=True).getPotentialEnergy())
sim.minimizeEnergy(maxIterations=20000, tolerance=0.1*unit.kilojoule_per_mole/unit.nanometer)
st = sim.context.getState(getEnergy=True, getPositions=True)
print('E1', st.getPotentialEnergy())
app.PDBFile.writeFile(prmtop.topology, st.getPositions(), open('relaxed.pdb', 'w'), keepIds=True)
"""
    (out / "min.py").write_text(py)
    code, log = run([f"{a.amberhome}/bin/python", "min.py"], out, env)
    print(log[-800:])
    # wwPDB names for the terminal alanines
    text = (out / "relaxed.pdb").read_text().replace("NALA", " ALA").replace("CALA", " ALA")
    (out / "relaxed.pdb").write_text(text)


if __name__ == "__main__":
    main()
