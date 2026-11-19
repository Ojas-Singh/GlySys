"""Energies and gradients, and the same energies from OpenMM.

The OpenMM comparisons evaluate the written prmtop in OpenMM's Reference
platform (double precision) at the GlySys coordinates, with GlySys' own water
terms (``to_openmm(water="glysys")``: the prmtop holds TIP3P as tleap writes
it, with an H-H bond and no H-O-H angle). The tolerances are
those of `benchmarks/openmm_reference.py` (1e-3 kcal/mol and 1e-3
kcal/mol/Å, vacuum) and `benchmarks/openmm_pme.py` (1e-4 kcal/mol per atom,
force RMS ratio 1e-4, PME); reaction field uses the PME ones.
"""

from __future__ import annotations

import numpy as np
import pytest

import glysys

from conftest import openmm_or_skip

TERMS = {
    "bonds",
    "angles",
    "proper_torsions",
    "improper_torsions",
    "van_der_waals",
    "electrostatics",
    "generalized_born",
    "surface_area",
    "restraints",
    "dispersion_correction",
    "total",
}


def test_components_sum_to_total(solvated_glycan, dry_glycan):
    for system, model in [(dry_glycan, "vacuum"), (dry_glycan, "obc2"), (solvated_glycan, "rf")]:
        terms = system.energy(components=True, model=model)
        assert set(terms) == TERMS
        assert np.isclose(sum(v for k, v in terms.items() if k != "total"), terms["total"])
        assert np.isclose(system.energy(model=model), terms["total"])
    assert dry_glycan.energy(components=True, model="vacuum")["generalized_born"] == 0.0
    assert dry_glycan.energy(components=True, model="obc2")["generalized_born"] != 0.0
    # "auto" is the default dynamics model: rf for a box, OBC2 without one.
    assert solvated_glycan.energy() == solvated_glycan.energy(model="rf")
    assert dry_glycan.energy() == dry_glycan.energy(model="obc2")


def test_periodic_models_need_a_box(dry_glycan):
    with pytest.raises(glysys.InvalidOptionError):
        dry_glycan.energy(model="pme")
    with pytest.raises(glysys.InvalidOptionError):
        dry_glycan.energy(model="no-such-model")


def test_positions_argument_matches_with_positions(dry_glycan):
    moved = dry_glycan.positions + np.random.default_rng(1).normal(scale=0.01, size=(dry_glycan.n_atoms, 3))
    direct = dry_glycan.energy(model="vacuum", positions=moved)
    via_copy = dry_glycan.with_positions(moved).energy(model="vacuum")
    assert direct == via_copy
    assert direct != dry_glycan.energy(model="vacuum")


@pytest.mark.parametrize("model", ["vacuum", "obc2"])
def test_gradient_matches_finite_differences(dry_glycan, model):
    positions = dry_glycan.positions
    gradient = dry_glycan.gradient(model=model)
    assert gradient.shape == positions.shape
    assert np.allclose(dry_glycan.forces(model=model), -gradient)
    step = 1e-5
    for atom in (0, dry_glycan.n_atoms // 2, dry_glycan.n_atoms - 1):
        for axis in range(3):
            plus, minus = positions.copy(), positions.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numeric = (dry_glycan.energy(model=model, positions=plus)
                       - dry_glycan.energy(model=model, positions=minus)) / (2 * step)
            assert numeric == pytest.approx(gradient[atom, axis], rel=1e-4, abs=1e-4)


def test_periodic_gradient_shape(solvated_glycan):
    gradient = solvated_glycan.gradient(model="rf", threads=2)
    assert gradient.shape == (solvated_glycan.n_atoms, 3)
    assert np.all(np.isfinite(gradient))


def _openmm_energy_forces(handoff):
    import openmm
    from openmm import unit

    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(handoff.system, integrator, openmm.Platform.getPlatformByName("Reference"))
    context.setPositions(handoff.positions)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    forces = np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilocalories_per_mole / unit.angstrom))
    return energy, forces


@pytest.mark.openmm
def test_vacuum_energy_matches_openmm(dry_glycan):
    openmm_or_skip()
    handoff = dry_glycan.to_openmm(nonbonded_method="no-cutoff", constraints=None, rigid_water=False,
                                   removeCMMotion=False)
    energy, forces = _openmm_energy_forces(handoff)
    ours = dry_glycan.energy(model="vacuum")
    our_forces = dry_glycan.forces(model="vacuum")
    assert ours == pytest.approx(energy, abs=1e-3)
    assert np.abs(our_forces - forces).max() < 1e-3


@pytest.mark.openmm
def test_reaction_field_energy_matches_openmm(solvated_glycan):
    openmm_or_skip()
    handoff = solvated_glycan.to_openmm(nonbonded_method="rf", cutoff=9.0, constraints=None,
                                        rigid_water=False, water="glysys", removeCMMotion=False)
    energy, forces = _openmm_energy_forces(handoff)
    ours = solvated_glycan.energy(model="rf", cutoff=9.0, rf_dielectric=78.5)
    our_forces = solvated_glycan.forces(model="rf")
    n = solvated_glycan.n_atoms
    assert abs(ours - energy) / n < 1e-4
    rms = lambda a: float(np.sqrt(np.mean(a**2)))  # noqa: E731
    assert rms(our_forces - forces) / rms(forces) < 1e-4


@pytest.mark.openmm
def test_pme_energy_matches_openmm(solvated_glycan):
    openmm = openmm_or_skip()
    # OpenMM's B-splines are of order 5; GlySys follows GROMACS (4) by default.
    parameters = solvated_glycan.pme_parameters(cutoff=9.0, pme_order=5)
    handoff = solvated_glycan.to_openmm(nonbonded_method="pme", cutoff=9.0, constraints=None,
                                        rigid_water=False, water="glysys", removeCMMotion=False)
    for force in handoff.system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            force.setUseSwitchingFunction(False)
            force.setUseDispersionCorrection(False)
            force.setPMEParameters(parameters["alpha"] * 10.0, *parameters["grid"])
    energy, forces = _openmm_energy_forces(handoff)
    ours = solvated_glycan.energy(model="pme", cutoff=9.0, pme_order=5)
    our_forces = solvated_glycan.forces(model="pme", cutoff=9.0, pme_order=5)
    n = solvated_glycan.n_atoms
    assert abs(ours - energy) / n < 1e-4
    rms = lambda a: float(np.sqrt(np.mean(a**2)))  # noqa: E731
    assert rms(our_forces - forces) / rms(forces) < 1e-4


@pytest.mark.openmm
def test_to_openmm_defaults(solvated_glycan, dry_glycan):
    openmm_or_skip()
    from openmm import app

    handoff = solvated_glycan.to_openmm()
    assert handoff.system.getNumParticles() == solvated_glycan.n_atoms
    assert handoff.topology.getNumAtoms() == solvated_glycan.n_atoms
    assert len(handoff.positions) == solvated_glycan.n_atoms
    assert handoff.system.getNumConstraints() > 0  # h-bonds and rigid water
    box = handoff.topology.getPeriodicBoxVectors()
    assert box is not None
    nonbonded = [f for f in handoff.system.getForces() if f.__class__.__name__ == "NonbondedForce"][0]
    assert nonbonded.getNonbondedMethod() == nonbonded.PME
    dry = dry_glycan.to_openmm()
    assert dry.topology.getPeriodicBoxVectors() is None
    assert isinstance(dry.prmtop, app.AmberPrmtopFile)
