#!/usr/bin/env python3
"""Cremer-Pople puckering of the C-mannosyl rings of a PDB file or a trajectory frame.

    ring_pucker.py FILE.pdb [--resname ChA MAN BMA]    # every residue with that name and ring atoms C1 C2 C3 C4 C5 O5

Prints, per residue, Q (A), theta (degrees) and the conformer name for theta within 30 degrees of the pole or
the equator: 4C1 (theta ~ 0), 1C4 (theta ~ 180), boat/skew in between. Cremer-Pople (J. Am. Chem. Soc. 1975, 97,
1354) with the ring atoms in the order O5, C1, C2, C3, C4, C5; theta = 0 is the 4C1 chair of a D-pyranose.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

# Cremer and Pople number a pyranose ring from its oxygen; starting at C1 exchanges the poles (theta -> 180 - theta).
RING = ["O5", "C1", "C2", "C3", "C4", "C5"]


def pucker(xyz):
    """xyz: (6, 3) ring atoms in ring order. Returns Q, theta (deg), phi (deg)."""
    xyz = np.asarray(xyz, float)
    center = xyz.mean(axis=0)
    r = xyz - center
    j = np.arange(6)
    r1 = (r * np.sin(2 * math.pi * j / 6)[:, None]).sum(axis=0)
    r2 = (r * np.cos(2 * math.pi * j / 6)[:, None]).sum(axis=0)
    n = np.cross(r1, r2)
    n /= np.linalg.norm(n)
    z = r @ n
    m = 6
    q2c = math.sqrt(2 / m) * sum(z[k] * math.cos(2 * math.pi * 2 * k / m) for k in range(m))
    q2s = -math.sqrt(2 / m) * sum(z[k] * math.sin(2 * math.pi * 2 * k / m) for k in range(m))
    q3 = math.sqrt(1 / m) * sum(z[k] * (-1) ** k for k in range(m))
    q2 = math.hypot(q2c, q2s)
    q = math.hypot(q2, q3)
    theta = math.degrees(math.acos(q3 / q)) if q > 0 else 0.0
    phi = math.degrees(math.atan2(q2s, q2c)) % 360
    return q, theta, phi


def conformer(theta):
    if theta < 30:
        return "4C1"
    if theta > 150:
        return "1C4"
    return "boat/skew" if 60 < theta < 120 else "half-chair/envelope"


def read(path, names):
    rings = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            if line[17:21].strip() in names:
                key = (line[21], line[22:27], line[17:21].strip())
                rings.setdefault(key, {})[line[12:16].strip()] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return rings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb", nargs="?")
    ap.add_argument("--self-test", action="store_true", help="an ideal 4C1 D-pyranose must have theta 0")
    ap.add_argument("--resname", nargs="+", default=["ChA", "MAN", "BMA", "0MA"])
    a = ap.parse_args()
    if a.self_test:
        # seen with the atoms O5, C1 ... C5 clockwise, C4 is above and C1 below the plane of O5, C2, C3, C5: that is 4C1
        height = {"O5": 1, "C1": -1, "C2": 1, "C3": -1, "C4": 1, "C5": -1}
        ring = [(1.4 * math.cos(-k * math.pi / 3), 1.4 * math.sin(-k * math.pi / 3), 0.25 * height[n])
                for k, n in enumerate(RING)]
        theta = pucker(ring)[1]
        assert theta < 1e-3 or sys.exit(f"theta {theta}")
        print("ok")
        return
    if a.pdb is None:
        ap.error("give a PDB file")
    for key, atoms in read(a.pdb, set(a.resname)).items():
        if not all(n in atoms for n in RING):
            continue
        xyz = [atoms[n] for n in RING]
        q, theta, phi = pucker(xyz)
        print(f"{key[2]} {key[0]}{key[1].strip()}: Q {q:.3f} A theta {theta:.1f} phi {phi:.0f} {conformer(theta)}")


if __name__ == "__main__":
    main()
