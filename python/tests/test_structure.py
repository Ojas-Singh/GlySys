"""fix() and inspect()."""

from __future__ import annotations

import json
import warnings

import pytest

import glysys

from conftest import GLYCAN_PDB, GLYCOPROTEIN_PDB


def test_version_matches_the_rust_workspace():
    assert glysys.__version__ == "0.1.2"


def test_fix_glycoprotein_returns_pdb_and_report(tmp_path):
    fixed = glysys.fix(GLYCOPROTEIN_PDB, ph=7.0, offline=True)
    assert isinstance(fixed, glysys.FixResult)
    assert "ATOM" in fixed.pdb
    report = fixed.report
    assert report["glysys_version"] == glysys.__version__
    assert report["options"]["ph"] == 7.0
    assert report["atoms_out"] > 0
    assert report["residue_counts"]["glycan"] > 0
    assert fixed.summary.startswith("Fixed ")
    out = fixed.write(tmp_path / "fixed.pdb", report=tmp_path / "fix.json")
    assert out.read_text() == fixed.pdb
    assert json.loads((tmp_path / "fix.json").read_text()) == report


def test_fix_accepts_text_and_file_objects():
    text = GLYCAN_PDB.read_text()
    from_text = glysys.fix(text, offline=True)
    with open(GLYCAN_PDB) as handle:
        from_handle = glysys.fix(handle, offline=True)
    from_path = glysys.fix(str(GLYCAN_PDB), offline=True)
    assert from_text.pdb == from_handle.pdb == from_path.pdb


def test_fix_options_are_passed_through():
    fixed = glysys.fix(GLYCOPROTEIN_PDB, offline=True, naming="amber", add_hydrogens=False,
                       missing_residues="none", ph=5.5)
    assert fixed.report["options"]["naming"] == "amber"
    assert fixed.report["options"]["add_hydrogens"] is False
    assert fixed.report["options"]["missing_residues"] == "none"
    assert fixed.report["options"]["ph"] == 5.5
    assert fixed.report["hydrogens_added"] == 0


def test_fix_rejects_bad_options():
    with pytest.raises(glysys.InvalidOptionError):
        glysys.fix(GLYCAN_PDB, ph=20.0, offline=True)
    with pytest.raises(ValueError):  # InvalidOptionError is a ValueError
        glysys.fix(GLYCAN_PDB, missing_residues="some", offline=True)


def test_unreadable_source_is_an_io_error():
    with pytest.raises(glysys.GlySysIOError) as caught:
        glysys.fix("no/such/file.pdb", offline=True)
    assert isinstance(caught.value, OSError)


def test_inspect_glycan():
    report = glysys.inspect(GLYCAN_PDB, offline=True)
    assert report.ok, report
    assert report.error is None
    assert len(report.glycans) == 1
    glycan = report.glycans[0]
    assert glycan["wurcs"].startswith("WURCS=")
    assert glycan["residue_count"] > 1
    assert report.solute_atoms > 0
    assert abs(report.solute_charge - round(report.solute_charge)) < 1e-6
    assert len(report.residues) == sum(1 for _ in report.residues)
    assert {residue["name"] for residue in report.residues} >= {"0VB", "2MA"}
    assert report.force_fields["carbohydrate"].startswith("GLYCAM06j-1")


def test_inspect_glycoprotein_lists_attachment_sites():
    report = glysys.inspect(GLYCOPROTEIN_PDB, offline=True)
    assert report.ok, report
    assert report.glycans
    assert all(glycan["attachment_site"] for glycan in report.glycans)
    assert report.glycosylation_sites
    assert "A" in report.chains


def _with_unknown_ligand(text: str) -> str:
    lines = [line for line in text.splitlines() if not line.startswith(("END", "CONECT", "MASTER"))]
    lines.append("HETATM 9001  C1  ZZQ X 901      40.000  40.000  40.000  1.00  0.00           C")
    lines.append("HETATM 9002  O1  ZZQ X 901      41.200  40.000  40.000  1.00  0.00           O")
    lines.append("END")
    return "\n".join(lines) + "\n"


def test_inspect_records_problems_instead_of_raising():
    text = _with_unknown_ligand(GLYCAN_PDB.read_text())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = glysys.inspect(text, offline=True)
    assert not report.ok
    assert any(issubclass(w.category, glysys.GlySysWarning) and "ZZQ" in str(w.message) for w in caught)
    problems = json.dumps([report.error, report.unsupported_residues, report.warnings])
    assert "ZZQ" in problems


def test_prepare_error_names_the_residue():
    text = _with_unknown_ligand(GLYCAN_PDB.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", glysys.GlySysWarning)
        with pytest.raises(glysys.PreparationError) as caught:
            glysys.prepare(text, water=False, offline=True)
    error = caught.value
    assert error.kind in {"unsupported_residue", "missing_heavy_atoms"}
    assert "ZZQ" in (error.residue or "")
    assert error.residue_ref["name"] == "ZZQ"
    assert error.residue_ref["chain"] == "X"
    assert error.residue_ref["number"] == 901
    assert any("ZZQ" in line for line in error.diagnostics)


def test_missing_backbone_atom_is_a_missing_atoms_error():
    lines = GLYCOPROTEIN_PDB.read_text().splitlines()
    # Drop the carbonyl O of the second protein residue: the backbone is never
    # rebuilt by preparation itself (only by fix).
    residues = []
    for line in lines:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            residues.append((line[21], line[22:27]))
    chain, number = residues[1]
    kept = [
        line for line in lines
        if not (line.startswith("ATOM") and line[21] == chain and line[22:27] == number
                and line[12:16].strip() == "O")
    ]
    text = "\n".join(kept) + "\n"
    with pytest.raises(glysys.MissingAtomsError) as caught:
        glysys.prepare(text, water=False, offline=True)
    assert "O" in caught.value.atoms
    assert caught.value.residue_ref["number"] == int(number)
    # ... and fix=True repairs it.
    system = glysys.prepare(text, water=False, offline=True, fix=True)
    assert any(w["code"] == "structure_repaired" for w in system.warnings)


@pytest.mark.network
def test_fetch_uses_the_cache(tmp_path):
    try:
        text = glysys.fetch("1CRN", cache_dir=tmp_path)
    except glysys.GlySysIOError as error:  # pragma: no cover - no network
        pytest.skip(f"RCSB not reachable: {error}")
    assert "CRAMBIN" in text.upper()
    assert (tmp_path / "1CRN.pdb").exists()
    assert glysys.fetch("1crn", cache_dir=tmp_path, offline=True) == text
