"""GlySys' TIP3P water in an OpenMM system built from a GlySys prmtop.

GlySys writes TIP3P water to `system.prmtop` as tleap does: two O-H bonds and
an H-H bond (parm10 HW-HW, 553 kcal/mol/A^2, 1.5136 A), no H-O-H angle, so
Amber and OpenMM keep the water rigid. GlySys' own engine evaluates the water
with the H-O-H angle term (HW-OW-HW, 100 kcal/mol/rad^2, 104.52 deg) and no
H-H spring, and constrains the H-H distance that angle gives (1.51390 A).
`glysys_water` turns an OpenMM system made from a prmtop of either kind
(older GlySys prmtops had the angle and no H-H bond) into GlySys' model, so
that a parity check compares the same Hamiltonian.
"""
import math

HOH_DEGREES = 104.52
HOH_KCAL_MOL_RAD2 = 100.0
OH_NM = 0.09572
HH_NM = 2.0 * OH_NM * math.sin(math.radians(HOH_DEGREES) / 2.0)


def water_atoms(topology):
    """(O, H, H) atom indices of every water residue."""
    waters = []
    for residue in topology.residues():
        if residue.name not in ("HOH", "WAT", "TIP3"):
            continue
        atoms = list(residue.atoms())
        oxygens = [a.index for a in atoms if a.element is not None and a.element.symbol == "O"]
        hydrogens = [a.index for a in atoms if a.element is not None and a.element.symbol == "H"]
        if len(oxygens) != 1 or len(hydrogens) != 2:
            raise ValueError(f"water residue {residue} does not have O + 2 H atoms")
        waters.append((oxygens[0], hydrogens[0], hydrogens[1]))
    return waters


def glysys_water(system, topology, rigid):
    """Give every water GlySys' terms: the H-O-H angle, no H-H spring, and for
    a rigid water the H-H constraint at GlySys' distance."""
    import openmm as mm

    waters = water_atoms(topology)
    hh_pairs = {frozenset((h1, h2)) for _, h1, h2 in waters}
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                a, b, length, _ = force.getBondParameters(index)
                if frozenset((a, b)) in hh_pairs:
                    force.setBondParameters(index, a, b, length, 0.0)
    angles = next(f for f in system.getForces() if isinstance(f, mm.HarmonicAngleForce))
    present = set()
    for index in range(angles.getNumAngles()):
        a, b, c, _, _ = angles.getAngleParameters(index)
        present.add((min(a, c), b, max(a, c)))
    for oxygen, h1, h2 in waters:
        if (min(h1, h2), oxygen, max(h1, h2)) not in present:
            # OpenMM's harmonic angle is k/2 (theta - theta0)^2, Amber's K (theta - theta0)^2
            angles.addAngle(h1, oxygen, h2, math.radians(HOH_DEGREES), 2.0 * HOH_KCAL_MOL_RAD2 * 4.184)
    if rigid:
        constrained = {}
        for index in range(system.getNumConstraints()):
            a, b, _ = system.getConstraintParameters(index)
            constrained[frozenset((a, b))] = index
        for _, h1, h2 in waters:
            index = constrained.get(frozenset((h1, h2)))
            if index is None:
                system.addConstraint(h1, h2, HH_NM)
            else:
                system.setConstraintParameters(index, h1, h2, HH_NM)
    return system
