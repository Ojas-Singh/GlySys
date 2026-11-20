"""ff19SB and the water models other than TIP3P: options, energies against
OpenMM (CMAP and OPC's extra points included), and the engine's refusal."""

from __future__ import annotations

import numpy as np
import pytest

import glysys

from conftest import REPO, openmm_or_skip

CRAMBIN = REPO / "tests" / "fixtures" / "crambin.pdb"


@pytest.fixture(scope="module")
def ff19sb_opc() -> glysys.System:
    return glysys.prepare(CRAMBIN, protein_ff="ff19sb", water_model="opc", padding=8.0)


def test_options_are_recorded(ff19sb_opc):
    options = ff19sb_opc.report["options"]
    assert options["protein_force_field"] == "ff19sb"
    assert options["water_model"] == "opc"
    versions = ff19sb_opc.report["force_field_versions"]
    assert versions["protein"] == "Amber ff19SB" and versions["water"] == "Amber OPC"
    assert "cmap" in ff19sb_opc.energy(components=True)


def test_invalid_force_field_options():
    with pytest.raises(glysys.InvalidOptionError):
        glysys.prepare(CRAMBIN, protein_ff="ff99sb")
    with pytest.raises(glysys.InvalidOptionError):
        glysys.prepare(CRAMBIN, water_model="tip5p")


@pytest.mark.openmm
def test_pme_energy_with_cmap_and_extra_points_matches_openmm(ff19sb_opc):
    openmm = openmm_or_skip()
    from openmm import unit

    parameters = ff19sb_opc.pme_parameters(cutoff=9.0, pme_order=5)
    handoff = ff19sb_opc.to_openmm(nonbonded_method="pme", cutoff=9.0, constraints=None, rigid_water=False,
                                   removeCMMotion=False)
    groups = {}
    for index, force in enumerate(handoff.system.getForces()):
        force.setForceGroup(index)
        groups[force.__class__.__name__] = index
        if isinstance(force, openmm.NonbondedForce):
            force.setUseSwitchingFunction(False)
            force.setUseDispersionCorrection(False)
            force.setPMEParameters(parameters["alpha"] * 10.0, *parameters["grid"])
    context = openmm.Context(handoff.system, openmm.VerletIntegrator(0.001),
                             openmm.Platform.getPlatformByName("Reference"))
    context.setPositions(handoff.positions)
    context.computeVirtualSites()
    kcal = unit.kilocalories_per_mole
    cmap = context.getState(getEnergy=True, groups={groups["CMAPTorsionForce"]}).getPotentialEnergy()
    state = context.getState(getEnergy=True, getForces=True)
    terms = ff19sb_opc.energy(components=True, model="pme", cutoff=9.0, pme_order=5)
    assert terms["cmap"] == pytest.approx(cmap.value_in_unit(kcal), abs=1e-8)
    assert abs(terms["total"] - state.getPotentialEnergy().value_in_unit(kcal)) / ff19sb_opc.n_atoms < 1e-6
    # OpenMM keeps the force on an extra point after handing it to the water's atoms
    real = np.array([not handoff.system.isVirtualSite(i) for i in range(handoff.system.getNumParticles())])
    theirs = np.asarray(state.getForces(asNumpy=True).value_in_unit(kcal / unit.angstrom))[real]
    ours = ff19sb_opc.forces(model="pme", cutoff=9.0, pme_order=5)[real]
    rms = lambda a: float(np.sqrt(np.mean(a**2)))  # noqa: E731
    assert rms(ours - theirs) / rms(theirs) < 1e-6


def test_the_engine_refuses_a_system_prepared_for_export(ff19sb_opc):
    with pytest.raises(glysys.GlySysError, match="prepared for export"):
        glysys.Simulation(ff19sb_opc, backend="cpu", threads=2).run(ps=0.002)
