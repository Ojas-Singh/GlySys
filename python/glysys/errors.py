"""Exceptions raised by GlySys.

Every exception derives from :class:`GlySysError` and carries the structured
fields of the underlying Rust error as attributes, so a pipeline can react to
the residue that failed instead of parsing the message::

    try:
        system = glysys.prepare("raw.pdb")
    except glysys.MissingAtomsError as error:
        print(error.residue, error.atoms)        # 'A/LYS/42 ', ['CE', 'NZ']
        system = glysys.prepare("raw.pdb", fix=True)
    except glysys.PreparationError as error:
        for line in error.diagnostics:            # every residue at fault
            print(line)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

__all__ = [
    "GlySysError",
    "GlySysIOError",
    "OutputExistsError",
    "InvalidOptionError",
    "InvalidStructureError",
    "PreparationError",
    "UnsupportedResidueError",
    "MissingAtomsError",
    "EnergyError",
    "SimulationError",
    "DeviceUnavailableError",
    "GlySysWarning",
    "parse_residue",
]

_RESIDUE = re.compile(r"^(?P<chain>[^/]*)/(?P<name>[^/]+)/(?P<number>-?\d+)(?P<icode>.?)\s*$")


def parse_residue(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Split a GlySys residue label (``"A/ASN/42 "``) into its parts.

    Returns ``{"chain", "name", "number", "insertion_code"}`` or ``None`` when
    the text is not a residue label.
    """
    if not text:
        return None
    match = _RESIDUE.match(text)
    if match is None:
        return None
    icode = match.group("icode").strip() or None
    return {
        "chain": match.group("chain"),
        "name": match.group("name"),
        "number": int(match.group("number")),
        "insertion_code": icode,
    }


class GlySysError(Exception):
    """Base class of every GlySys error.

    Attributes:
        message: the message of the Rust error.
        kind: a machine-readable kind, e.g. ``"unsupported_residue"``,
            ``"missing_heavy_atoms"``, ``"invalid_option"``,
            ``"unavailable-device"``.
        details: every other structured field, also set as attributes.
    """

    def __init__(self, message: str, *, kind: Optional[str] = None, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind
        self.details = details
        for key, value in details.items():
            setattr(self, key, value)

    def __reduce__(self):  # keep attributes across pickling (multiprocessing)
        return (_rebuild, (type(self), self.message, self.kind, self.details))


def _rebuild(cls, message, kind, details):
    return cls(message, kind=kind, **details)


class GlySysIOError(GlySysError, OSError):
    """A file could not be read or written, or a download failed (``path``)."""


class OutputExistsError(GlySysError, FileExistsError):
    """The output directory already holds a bundle; pass ``overwrite=True``."""


class InvalidOptionError(GlySysError, ValueError):
    """An option, protocol field or array shape is not valid."""


class InvalidStructureError(GlySysError, ValueError):
    """The input is not a readable PDB model (or the model does not exist)."""


class PreparationError(GlySysError):
    """The structure cannot be parameterized as it is.

    Attributes:
        residue: the residue label of the first residue at fault, when the
            error names one (``"A/NAG/401 "``); see :attr:`residue_ref`.
        report: for errors in an unrepaired input, the ``inspect`` report of
            the same input, which lists every residue at fault.
    """

    residue: Optional[str] = None
    report: Optional[Dict[str, Any]] = None

    @property
    def residue_ref(self) -> Optional[Dict[str, Any]]:
        """The failing residue as ``{"chain", "name", "number", "insertion_code"}``."""
        return parse_residue(self.residue)

    @property
    def diagnostics(self) -> List[str]:
        """One line per residue at fault (from :attr:`report` when present)."""
        lines: List[str] = []
        report = self.report or {}
        for warning in report.get("warnings", []):
            if isinstance(warning, dict) and warning.get("code") == "unsupported_residue":
                lines.append(str(warning.get("message")))
        for entry in report.get("missing_heavy_atoms", []):
            lines.append(f"missing heavy atoms: {entry}")
        if not lines:
            lines.append(self.message)
        return lines


class UnsupportedResidueError(PreparationError):
    """No template, CCD definition or carbohydrate reading covers a residue.

    Attributes: ``residue``, ``reason``.
    """

    reason: Optional[str] = None


class MissingAtomsError(PreparationError):
    """A residue lacks heavy atoms; ``prepare(..., fix=True)`` rebuilds them.

    Attributes: ``residue``, ``atoms`` (atom names).
    """

    atoms: List[str] = []


class EnergyError(GlySysError):
    """An energy could not be evaluated (bad coordinates or settings)."""


class SimulationError(GlySysError):
    """A simulation could not start or advance.

    Attributes:
        kind: ``invalid-input``, ``unsupported-model``, ``unavailable-device``,
            ``capacity``, ``device-loss``, ``nonfinite``, ``invalid-state``, ...
        cpu_fallback_valid: whether the CPU could take over (``backend="auto"``
            does so by itself).
    """

    cpu_fallback_valid: bool = False


class DeviceUnavailableError(SimulationError):
    """``backend="gpu"`` was requested and no usable GPU adapter exists."""


class GlySysWarning(UserWarning):
    """Something was skipped or chosen for you (e.g. a component not found)."""
