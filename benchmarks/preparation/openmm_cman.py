#!/usr/bin/env python3
"""A short OpenMM run from a GlySys prmtop with C-mannosyl residues (ChA): energy, temperature, ring pucker.

    openmm_cman.py PREPARED_DIR --ps 20 [--platform CPU|CUDA|Reference] [--out out.json]

Minimizes, then runs Langevin-middle dynamics (300 K, 1/ps, 2 fs, HBonds constraints, PME 0.9 nm) on
PREPARED_DIR/system.prmtop + system.inpcrd and records every 0.5 ps the temperature (from the kinetic energy and
3N - constraints - 3 degrees of freedom) and the Cremer-Pople puckering of every ChA ring (C1 C2 C3 C4 C5 O5), so
that a ring that leaves the starting chair shows. NVT with the box of the prepared system.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ring_pucker as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--ps", type=float, default=20.0)
    ap.add_argument("--platform", default="CPU")
    ap.add_argument("--out")
    a = ap.parse_args()
    from openmm import app, unit
    import openmm
    d = Path(a.directory)
    prmtop = app.AmberPrmtopFile(str(d / "system.prmtop"))
    inpcrd = app.AmberInpcrdFile(str(d / "system.inpcrd"))
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds,
                                 rigidWater=True, ewaldErrorTolerance=1e-4)
    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(7)
    platform = openmm.Platform.getPlatformByName(a.platform)
    sim = app.Simulation(prmtop.topology, system, integrator, platform)
    sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)
    sim.context.setPositions(inpcrd.positions)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    sim.minimizeEnergy(maxIterations=1000)
    e1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 7)
    cha = [r for r in prmtop.topology.residues() if r.name == "ChA"]
    index = {r.index: {at.name: at.index for at in r.atoms()} for r in cha}
    constraints = system.getNumConstraints()
    dof = 3 * system.getNumParticles() - constraints - 3
    rows, steps_per = [], 250
    for k in range(int(a.ps / 0.5)):
        sim.step(steps_per)
        st = sim.context.getState(getEnergy=True, getPositions=True)
        ke = st.getKineticEnergy().value_in_unit(unit.kilocalories_per_mole)
        t = 2 * ke / (dof * 0.0019872041)
        pos = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        rings = []
        for r in cha:
            q, theta, phi = R.pucker([pos[index[r.index][n]] for n in R.RING])
            rings.append({"residue": r.index + 1, "Q": round(q, 3), "theta": round(theta, 1), "conformer": R.conformer(theta)})
        rows.append({"ps": round((k + 1) * 0.5, 1), "T": round(t, 1), "potential": round(st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole), 1), "rings": rings})
    temps = [r["T"] for r in rows]
    summary = {"platform": a.platform, "atoms": system.getNumParticles(), "minimization": [round(e0, 1), round(e1, 1)],
               "mean_T_second_half": round(float(np.mean(temps[len(temps) // 2:])), 1), "dof": dof, "samples": len(rows),
               "ring_conformers": sorted({(i, x["rings"][i]["conformer"]) for x in rows for i in range(len(cha))})}
    print(json.dumps(summary, default=list))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, default=list, indent=1))


if __name__ == "__main__":
    main()
