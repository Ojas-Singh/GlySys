"""Structure repair (``fix``) and inspection (``inspect``)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, TYPE_CHECKING

from . import _native
from ._inputs import PathLike, cache_path, ccd_entries, read_source, report_components
from .errors import InvalidOptionError

if TYPE_CHECKING:  # pragma: no cover
    from ._system import System

_MISSING_RESIDUES = ("all", "internal", "none")
_NAMING = ("pdb", "amber")


def _protonation(protonation: Optional[Mapping[str, str]]) -> Dict[str, Dict[str, str]]:
    residues = {str(key).strip(): str(value).strip().upper() for key, value in (protonation or {}).items()}
    for key, value in residues.items():
        if not key or not value:
            raise InvalidOptionError(
                "protonation keys are CHAIN:RESID (e.g. 'A:42') and values states (e.g. 'HID')",
                kind="invalid_option",
            )
    return {"residues": residues}


def _altloc(altloc: Optional[str]) -> Optional[str]:
    if altloc is not None and len(altloc) != 1:
        raise InvalidOptionError("altloc is a single character", kind="invalid_option")
    return altloc


@dataclass(frozen=True)
class FixResult:
    """A repaired structure: PDB text and the report of every change.

    Pass it straight to :func:`glysys.prepare` (or call :meth:`prepare`).
    """

    pdb: str
    """The repaired structure as PDB text."""
    report: Dict[str, Any] = field(repr=False)
    """Every change made, as ``glysysbuilder fix --report`` writes it."""

    @property
    def warnings(self) -> List[str]:
        return list(self.report.get("warnings", []))

    @property
    def summary(self) -> str:
        """One line, as the command line prints it."""
        r = self.report
        return (
            f"Fixed {r['atoms_in']} -> {r['atoms_out']} atoms ({r['heavy_atoms_added']} heavy atoms "
            f"rebuilt, {r['residues_added']} residues modelled, {r['hydrogens_added']} hydrogens added)"
        )

    def write(self, path: PathLike, *, report: Optional[PathLike] = None) -> Path:
        """Write the PDB (and optionally the JSON report); returns the PDB path."""
        path = Path(path)
        path.write_text(self.pdb)
        if report is not None:
            Path(report).write_text(json.dumps(self.report, indent=2) + "\n")
        return path

    def prepare(self, **options: Any) -> "System":
        """Prepare this structure: ``glysys.prepare(self, **options)``."""
        from ._system import prepare

        return prepare(self, **options)

    def __repr__(self) -> str:
        count = len(self.warnings)
        return f"<FixResult: {self.summary}; {count} warning{'' if count == 1 else 's'}>"


def fix(
    source: Any,
    *,
    ph: float = 7.0,
    missing_residues: str = "internal",
    replace_nonstandard: bool = True,
    add_missing_atoms: bool = True,
    add_hydrogens: bool = True,
    keep_water: bool = True,
    keep_heterogens: bool = True,
    keep_glycans: bool = True,
    relax: bool = True,
    naming: str = "pdb",
    model: int = 1,
    altloc: Optional[str] = None,
    protonation: Optional[Mapping[str, str]] = None,
    ccd: Any = None,
    offline: bool = False,
    ccd_cache: Optional[PathLike] = None,
) -> FixResult:
    """Repair a PDB model without parameterizing it (``glysysbuilder fix``).

    Selects one model and alternate location, replaces modified residues by
    their parents, models missing residues, rebuilds missing heavy atoms,
    relieves the clashes this creates, assigns protonation states for ``ph``
    and adds hydrogens. Ligands and unusual chemistry are kept.

    Args:
        source: a path, PDB text, a file object or a PDB ID (downloaded from
            the RCSB and cached).
        ph: pH for side-chain protonation states (0-14).
        missing_residues: model SEQRES residues absent from the coordinates:
            ``"internal"`` gaps only (the default, as ``prepare(fix=True)``),
            ``"all"`` (terminal tails too, built as extended strands, PDBFixer
            behaviour; tails longer than 20 residues are reported in the
            warnings) or ``"none"``.
        replace_nonstandard: replace MSE, SEP, ... by their standard parent.
        add_missing_atoms: rebuild missing heavy atoms.
        add_hydrogens: add hydrogens.
        keep_water: keep crystallographic waters.
        keep_heterogens: keep ligands, ions and other heterogens.
        keep_glycans: keep carbohydrate residues.
        relax: relieve clashes of rebuilt and modelled atoms.
        naming: ``"pdb"`` (wwPDB names) or ``"amber"`` (HID, CYX, GLYCAM codes).
        model: PDB MODEL number.
        altloc: preferred alternate-location identifier.
        protonation: explicit states, e.g. ``{"A:42": "HID"}``.
        ccd: Chemical Component Dictionary mmCIF files, directories or text
            for ligands and modified residues.
        offline: never download component definitions (or the PDB entry).
        ccd_cache: cache directory for downloaded definitions
            (default ``~/.cache/glysys/ccd``, shared with the command line).

    Returns:
        A :class:`FixResult` with the PDB text and the report.
    """
    if missing_residues not in _MISSING_RESIDUES:
        raise InvalidOptionError(f"missing_residues must be one of {_MISSING_RESIDUES}", kind="invalid_option")
    if naming not in _NAMING:
        raise InvalidOptionError(f"naming must be one of {_NAMING}", kind="invalid_option")
    options = {
        "model": int(model),
        "altloc": _altloc(altloc),
        "ph": float(ph),
        "missing_residues": missing_residues,
        "replace_nonstandard": bool(replace_nonstandard),
        "add_missing_atoms": bool(add_missing_atoms),
        "add_hydrogens": bool(add_hydrogens),
        "keep_water": bool(keep_water),
        "keep_heterogens": bool(keep_heterogens),
        "keep_glycans": bool(keep_glycans),
        "relax": bool(relax),
        "naming": naming,
        "protonation": _protonation(protonation),
    }
    text = read_source(source, offline=offline)
    pdb, report, notes = _native.fix(text, json.dumps(options), ccd_entries(ccd), offline, cache_path(ccd_cache))
    report_components(notes)
    return FixResult(pdb=pdb, report=json.loads(report))


@dataclass(frozen=True)
class InspectReport:
    """What :func:`glysys.prepare` would do with a structure, without doing it.

    Chemistry problems are recorded (:attr:`error`, :attr:`unsupported_residues`,
    :attr:`missing_heavy_atoms`), not raised.
    """

    report: Optional[Dict[str, Any]] = field(repr=False)
    """The build report (``glysysbuilder inspect``), or ``None`` after an error."""
    error: Optional[Dict[str, Any]] = None
    """The preparation error, as ``{"kind", "message", "residue", ...}``."""
    structure: Optional[Dict[str, Any]] = field(default=None, repr=False)
    """Residues as read, glycan trees and glycosylation sites."""

    @property
    def ok(self) -> bool:
        """True when the structure can be prepared as it is."""
        r = self.report or {}
        return (
            self.error is None
            and self.report is not None
            and not r.get("unsupported_residues")
            and not r.get("missing_heavy_atoms")
        )

    def _get(self, key: str, default: Any) -> Any:
        return (self.report or {}).get(key, default)

    @property
    def chains(self) -> List[str]:
        return list(self._get("chains", []))

    @property
    def glycans(self) -> List[Dict[str, Any]]:
        """Detected glycans: attachment site, WURCS, GLYCAM name, residue count."""
        return list(self._get("glycans", []))

    @property
    def residues(self) -> List[Dict[str, Any]]:
        """Every residue as read: chain, number, insertion code, name, atom count."""
        return list((self.structure or {}).get("residues", []))

    @property
    def glycan_trees(self) -> List[Dict[str, Any]]:
        return list((self.structure or {}).get("metadata", {}).get("glycan_trees", []))

    @property
    def glycosylation_sites(self) -> List[Dict[str, Any]]:
        return list((self.structure or {}).get("metadata", {}).get("glycosylation_sites", []))

    @property
    def unsupported_residues(self) -> List[Dict[str, Any]]:
        return list(self._get("unsupported_residues", []))

    @property
    def missing_heavy_atoms(self) -> List[str]:
        return list(self._get("missing_heavy_atoms", []))

    @property
    def protonation_decisions(self) -> List[str]:
        return list(self._get("protonation_decisions", []))

    @property
    def warnings(self) -> List[Dict[str, str]]:
        """Decisions and problems, as ``{"code", "message"}``."""
        return list(self._get("warnings", []))

    @property
    def small_molecules(self) -> List[str]:
        """Residues that would get OpenFF Sage 2.2.1 with AM1-BCC charges."""
        return [w["message"] for w in self.warnings if w.get("code") == "small_molecule_parameterized"]

    @property
    def solute_atoms(self) -> int:
        """Atoms of the parameterized solute (with hydrogens)."""
        return int(self._get("solute_atoms", 0))

    @property
    def solute_charge(self) -> float:
        return float(self._get("solute_charge", 0.0))

    @property
    def force_fields(self) -> Dict[str, str]:
        return dict(self._get("force_field_versions", {}))

    def to_dict(self) -> Dict[str, Any]:
        return {"report": self.report, "error": self.error, "structure": self.structure}

    def __repr__(self) -> str:
        if self.error is not None:
            return f"<InspectReport: cannot prepare: {self.error.get('message')}>"
        chains = f" in chains {','.join(self.chains)}" if self.chains else ""
        return (
            f"<InspectReport: {len(self.residues)} residues{chains}, "
            f"{len(self.glycans)} glycans, {self.solute_atoms} solute atoms, charge "
            f"{self.solute_charge:+.3f}, {'ok' if self.ok else 'not preparable as is'}>"
        )


def inspect(
    source: Any,
    *,
    model: int = 1,
    altloc: Optional[str] = None,
    protonation: Optional[Mapping[str, str]] = None,
    ccd: Any = None,
    offline: bool = False,
    ccd_cache: Optional[PathLike] = None,
) -> InspectReport:
    """Analyse a structure without preparing it (``glysysbuilder inspect``).

    Reports chains, residues, detected glycans and their attachment sites,
    protonation decisions, what would be parameterized with the generic
    small-molecule force field, residues no force field covers, missing
    heavy atoms and the solute charge. Ligand definitions are loaded as
    :func:`glysys.prepare` loads them, so the report matches what
    ``prepare`` would do.

    Args are those of :func:`glysys.prepare` that apply before solvation.
    """
    options = {
        "model": int(model),
        "altloc": _altloc(altloc),
        "protonation": _protonation(protonation),
    }
    text = read_source(source, offline=offline)
    report, error, structure, notes = _native.inspect(
        text, json.dumps(options), ccd_entries(ccd), offline, cache_path(ccd_cache)
    )
    report_components(notes)
    return InspectReport(
        report=None if report is None else json.loads(report),
        error=None if error is None else json.loads(error),
        structure=None if structure is None else json.loads(structure),
    )

