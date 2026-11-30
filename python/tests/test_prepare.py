"""prepare(), System arrays and files."""

from __future__ import annotations

import hashlib
import json
import pickle

import numpy as np
import pytest

import glysys

from conftest import GLYCAN_PDB

BUNDLE = {
    "system.pdb",
    "system.prmtop",
    "system.inpcrd",
    "system.top",
    "system.gro",
    "system.snapshot.json",
    "manifest.json",
}


def test_solvated_glycan(solvated_glycan):
    system = solvated_glycan
    report = system.report
    assert system.is_periodic
    assert system.box.shape == (3,) and np.all(system.box > 0)
    assert system.n_atoms == report["total_atoms"] > system.n_solute_atoms == report["solute_atoms"]
    assert report["waters"] > 0
    assert report["sodium_ions"] + report["chloride_ions"] > 0
    # Neutral overall at 0.15 M NaCl.
    assert abs(system.charge) < 1e-4
    assert abs(system.charge - report["total_charge"]) < 1e-9
    assert len(system.glycans) == 1
    assert report["options"]["seed"] == 7
    assert "glysys.System" in repr(system)


def test_arrays_are_consistent(solvated_glycan):
    system = solvated_glycan
    n = system.n_atoms
    assert system.positions.shape == (n, 3) and system.positions.dtype == np.float64
    assert system.charges.shape == (n,)
    assert np.isclose(system.charges.sum(), system.charge)
    assert np.all(system.masses > 0)
    assert system.elements.shape == (n,) and set(np.unique(system.elements)) >= {1, 6, 8}
    assert system.atom_names.shape == (n,) and system.atom_types.shape == (n,)
    assert system.residue_index.shape == (n,)
    assert system.residue_index.max() == system.n_residues - 1
    assert system.residue_names.shape == (system.n_residues,)
    assert system.chain_ids.shape == (system.n_residues,)
    assert system.residue_numbers.shape == (system.n_residues,)
    bonds = system.bonds
    assert bonds.ndim == 2 and bonds.shape[1] == 2 and bonds.max() < n
    assert system.term_counts["bonds"] == len(bonds)
    radii, epsilons = system.lennard_jones
    assert radii.shape == epsilons.shape == (n,)
    assert system.solute_mask.sum() == system.n_solute_atoms
    waters = system.select(residue_names="WAT")
    assert len(waters) == 3 * system.report["waters"]
    anomeric = system.select(residue_names=["0VB"], atom_names="C1")
    assert len(anomeric) >= 1


def test_same_seed_same_system():
    first = glysys.prepare(GLYCAN_PDB, seed=11)
    second = glysys.prepare(GLYCAN_PDB, seed=11)
    assert np.array_equal(first.positions, second.positions)
    assert first.to_prmtop() == second.to_prmtop()


def test_dry_system(dry_glycan):
    assert not dry_glycan.is_periodic
    assert dry_glycan.box is None
    assert dry_glycan.n_atoms == dry_glycan.n_solute_atoms
    assert dry_glycan.report["waters"] == 0


def test_solute_matches_dry_preparation(solvated_glycan, dry_glycan):
    solute = solvated_glycan.solute()
    assert solute.n_atoms == dry_glycan.n_atoms
    assert solute.box is None
    assert list(solute.atom_names) == list(dry_glycan.atom_names)


def test_glycoprotein(dry_glycoprotein):
    glycans = dry_glycoprotein.glycans
    assert glycans and all(glycan["attachment_site"] for glycan in glycans)
    metadata = dry_glycoprotein.metadata
    assert metadata["glycosylation_sites"]
    atoms = dry_glycoprotein.glycan_atoms()
    assert len(atoms) > 0
    names = set(dry_glycoprotein.residue_names[dry_glycoprotein.residue_index[atoms]])
    assert not names & {"ASN", "NLN", "SER", "THR", "ALA", "GLY"}
    first = dry_glycoprotein.glycan_atoms(0)
    assert set(first) <= set(atoms)


def test_write_bundle_and_load(solvated_glycan, tmp_path):
    out = solvated_glycan.write(tmp_path / "prepared")
    assert {path.name for path in out.iterdir()} == BUNDLE
    manifest = json.loads((out / "manifest.json").read_text())
    for name, digest in manifest["output_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert manifest == solvated_glycan.manifest
    with pytest.raises(glysys.OutputExistsError):
        solvated_glycan.write(out)
    solvated_glycan.write(out, overwrite=True)

    loaded = glysys.load(out)
    assert loaded.n_atoms == solvated_glycan.n_atoms
    assert np.array_equal(loaded.positions, solvated_glycan.positions)
    assert loaded.to_prmtop() == solvated_glycan.to_prmtop()
    assert glysys.load(out / "system.snapshot.json").n_atoms == loaded.n_atoms


def test_text_and_file_outputs(solvated_glycan, tmp_path):
    prmtop = solvated_glycan.to_prmtop()
    assert prmtop.startswith("%VERSION")
    path = solvated_glycan.to_prmtop(tmp_path / "x.prmtop")
    assert path.read_text() == prmtop
    assert solvated_glycan.to_inpcrd().splitlines()[1].split()[0] == str(solvated_glycan.n_atoms)
    top, gro = solvated_glycan.to_gromacs(tmp_path / "x.top", tmp_path / "x.gro")
    assert "[ moleculetype ]" in top
    assert (tmp_path / "x.gro").read_text() == gro
    assert set(solvated_glycan.files()) == BUNDLE
    assert solvated_glycan.to_pdb().count("ATOM") + solvated_glycan.to_pdb().count("HETATM") >= solvated_glycan.n_atoms


def test_positions_update_and_pickle(dry_glycan):
    moved = dry_glycan.with_positions(dry_glycan.positions + 1.0)
    assert np.allclose(moved.positions - dry_glycan.positions, 1.0)
    copy = dry_glycan.copy()
    copy.positions = dry_glycan.positions.ravel() + 2.0  # flat arrays are reshaped
    assert np.allclose(copy.positions - dry_glycan.positions, 2.0)
    with pytest.raises(glysys.InvalidOptionError):
        dry_glycan.with_positions(np.zeros((3, 3)))
    clone = pickle.loads(pickle.dumps(copy))
    assert np.array_equal(clone.positions, copy.positions)
    assert clone.to_prmtop() == copy.to_prmtop()


def test_invalid_preparation_options():
    with pytest.raises(glysys.InvalidOptionError):
        glysys.prepare(GLYCAN_PDB, padding=-1.0)
    with pytest.raises(glysys.InvalidOptionError):
        glysys.prepare(GLYCAN_PDB, counterion="k")
    with pytest.raises(glysys.InvalidStructureError):
        glysys.prepare(GLYCAN_PDB, model=7)


def test_divalent_salt_and_ecc():
    system = glysys.prepare(GLYCAN_PDB, cacl2=0.1, ecc=True, padding=14.0)
    report = system.report
    assert report["options"]["cacl2_molar"] == 0.1
    assert report["options"]["ecc"] is True
    assert report["calcium_ions"] >= 0
    assert any(w["code"] == "charge_scaling" for w in system.warnings)


def test_hydrogen_mass_repartitioning(solvated_glycan):
    """``hmr`` as ``prepare --hmr``: 3.024 Da hydrogens outside water, the
    heavy atoms lighter by the difference, the total mass unchanged."""
    system = glysys.prepare(GLYCAN_PDB, seed=7, hmr=True)
    water = np.isin(system.residue_names[system.residue_index], ["WAT", "HOH"])
    hydrogen = system.elements == 1
    assert np.allclose(system.masses[hydrogen & ~water], 3.024)
    assert np.allclose(system.masses[hydrogen & water], 1.008)
    assert np.isclose(system.masses.sum(), solvated_glycan.masses.sum())
    assert system.report["options"]["mass_repartition_factor"] == 3.0
    with_water = glysys.prepare(GLYCAN_PDB, seed=7, hmr=3.0, hmr_water=True)
    assert np.allclose(with_water.masses[hydrogen], 3.024)
    with pytest.raises(glysys.InvalidOptionError):
        glysys.prepare(GLYCAN_PDB, hmr_water=True)
