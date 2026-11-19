"""Shared fixtures: the repository's example structures, prepared once."""

from __future__ import annotations

from pathlib import Path

import pytest

import glysys

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "example"
GLYCAN_PDB = EXAMPLE / "gotw-a9e1ab91.pdb"
GLYCOPROTEIN_PDB = EXAMPLE / "glycoprotein.pdb"

# Short tests share the machine: keep CPU work bounded.
THREADS = 4


@pytest.fixture(scope="session")
def glycan_pdb() -> Path:
    return GLYCAN_PDB


@pytest.fixture(scope="session")
def glycoprotein_pdb() -> Path:
    return GLYCOPROTEIN_PDB


@pytest.fixture(scope="session")
def solvated_glycan() -> glysys.System:
    """The GOTW example glycan in TIP3P with 0.15 M NaCl."""
    return glysys.prepare(GLYCAN_PDB, seed=7)


@pytest.fixture(scope="session")
def dry_glycan() -> glysys.System:
    return glysys.prepare(GLYCAN_PDB, water=False)


@pytest.fixture(scope="session")
def dry_glycoprotein() -> glysys.System:
    return glysys.prepare(GLYCOPROTEIN_PDB, water=False)


def openmm_or_skip():
    return pytest.importorskip("openmm")
