#!/usr/bin/env python3
"""Summary of a glysys-md run of a system with C-mannosyl residues: temperature, density, energy per stage, and the
Cremer-Pople puckering of every ChA ring along the solute trajectory.

    cman_md_summary.py RUN_DIR [--out summary.json]      # RUN_DIR has frames.jsonl, trajectory.dcd, trajectory.pdb

Run it with an interpreter that has mdtraj (the lab's `md-python`) and numpy.
"""
import argparse, collections, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ring_pucker as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    run = Path(a.run)
    frames = [json.loads(l) for l in (run / "frames.jsonl").read_text().splitlines()]
    stages = collections.OrderedDict()
    for f in frames:
        stages.setdefault(f["segment"], []).append(f)
    summary = {"stages": {}}
    for name, rows in stages.items():
        t = np.array([r["temperatureK"] for r in rows])
        d = np.array([r["densityGMl"] for r in rows])
        e = np.array([r["potentialEnergy"] for r in rows])
        half = len(rows) // 2
        summary["stages"][name] = {"frames": len(rows), "first_ps": rows[0]["timePs"], "last_ps": rows[-1]["timePs"],
                                   "T_mean": round(float(t[half:].mean()), 2), "T_sd": round(float(t[half:].std()), 2),
                                   "T_mean_all": round(float(t.mean()), 2), "density_mean": round(float(d[half:].mean()), 4),
                                   "potential_first": round(float(e[0]), 1), "potential_mean": round(float(e[half:].mean()), 1),
                                   "potential_sd": round(float(e[half:].std()), 1)}
    import mdtraj
    traj = mdtraj.load_dcd(str(run / "trajectory.dcd"), top=str(run / "trajectory.pdb"))
    rings = {}
    for residue in traj.topology.residues:
        if residue.name == "ChA":
            idx = {atom.name: atom.index for atom in residue.atoms}
            if all(n in idx for n in R.RING):
                rings[residue.resSeq] = [idx[n] for n in R.RING]
    xyz = traj.xyz * 10.0  # angstrom
    out = {}
    for resseq, atoms in rings.items():
        theta = []
        for frame in xyz:
            q, th, ph = R.pucker(frame[atoms])
            theta.append(th)
        theta = np.array(theta)
        counts = collections.Counter(R.conformer(x) for x in theta)
        out[str(resseq)] = {"frames": len(theta), "theta_first": round(float(theta[0]), 1), "theta_mean": round(float(theta.mean()), 1),
                            "theta_min": round(float(theta.min()), 1), "theta_max": round(float(theta.max()), 1),
                            "conformers": dict(counts)}
    summary["rings"] = out
    summary["trajectory_frames"] = int(traj.n_frames)
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
