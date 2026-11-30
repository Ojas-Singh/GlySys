#!/usr/bin/env python3
"""Occupancy of the minor psi state (-120..-30 deg) in glysys-md runs.

psi = C1(i+1)-O4(i)-C4(i)-C3(i) of the beta1-4 linkage that the GPU engine over-populates at 4 fs
(docs/gpu-4fs-and-performance.md). Needs numpy and mdtraj.

    psi_occupancy.py GS00930 RUN_DIR [RUN_DIR ...]

RUN_DIR holds trajectory.dcd and trajectory.pdb (--trajectory dcd --trajectory-atoms solute, one frame per
10 ps). Production frames only (frames.jsonl segment "production"); the first 1 ns of it is left out.
"""
import json
import sys
from pathlib import Path

import mdtraj as md
import numpy as np

# entry: (residue that carries C1, residue that carries O4, minor-state fraction of the GROMACS reference)
LINKAGE = {"GS00596": (3, 2, 0.053), "GS00930": (4, 3, 0.025)}


def main() -> int:
    upper, lower, reference = LINKAGE[sys.argv[1]]
    print(f"{sys.argv[1]}: reference {reference}")
    for run in map(Path, sys.argv[2:]):
        t = md.load(str(run / "trajectory.dcd"), top=str(run / "trajectory.pdb"))
        ids = {(a.residue.resSeq, a.name): a.index for a in t.topology.atoms}
        quad = [ids[upper, "C1"], ids[lower, "O4"], ids[lower, "C4"], ids[lower, "C3"]]
        psi = np.degrees(md.compute_dihedrals(t, [quad]))[:, 0]
        records = [json.loads(line) for line in open(run / "frames.jsonl")]
        if len(records) != len(psi):
            raise SystemExit(f"{run}: {len(psi)} DCD frames, {len(records)} frame records")
        last = {row["step"]: i for i, row in enumerate(records)}  # a resumed run repeats steps: the last one counts
        keep = [last[s] for s in sorted(last)]
        rows, psi = [records[i] for i in keep], psi[keep]
        time = np.array([r["timePs"] for r in rows])
        production = np.array([r["segment"] == "production" for r in rows])
        time, psi = time[production], psi[production]
        minor = (psi >= -120) & (psi < -30)
        kept = time > time[0] + 1000
        entries, i = [], 20
        while i < len(minor) - 100:
            if minor[i] and minor[i - 20 : i].mean() < 0.2 and minor[i : i + 100].mean() > 0.8:
                entries.append(round(float(time[i]) / 1000, 2))
                i += 100
            i += 1
        print(f"  {run}: {len(psi)} frames, minor state {minor[kept].mean():.3f}, sustained entries at (ns, of the whole run) {entries}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
