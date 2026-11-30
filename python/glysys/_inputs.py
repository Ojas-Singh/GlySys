"""Turning user inputs (paths, text, PDB IDs, results) into PDB text."""

from __future__ import annotations

import json
import logging
import os
import re
import warnings
from pathlib import Path
from typing import Any, Iterable, List, Optional, Union

from . import _native
from .errors import GlySysIOError, GlySysWarning

logger = logging.getLogger("glysys")

PathLike = Union[str, "os.PathLike[str]"]

_PDB_ID = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


def fetch(pdb_id: str, *, cache_dir: Optional[PathLike] = None, offline: bool = False) -> str:
    """Download a PDB entry from the RCSB and return its PDB text.

    Entries are cached in ``~/.cache/glysys/pdb`` (``$XDG_CACHE_HOME`` is
    honoured), so a second call does not touch the network. Only the ID is
    sent.

    Args:
        pdb_id: a four-character PDB ID such as ``"1GYA"``.
        cache_dir: another cache directory.
        offline: use the cache only.

    Raises:
        GlySysIOError: the entry is not cached (offline) or the download failed.
    """
    text, cached = _native.fetch_pdb(pdb_id, None if cache_dir is None else os.fspath(cache_dir), offline)
    logger.info("%s %s", pdb_id.upper(), "read from the PDB cache" if cached else "downloaded from the RCSB")
    return text


def is_pdb_id(text: str) -> bool:
    return bool(_PDB_ID.match(text.strip()))


def read_source(source: Any, *, offline: bool = False) -> str:
    """PDB text from a path, PDB text, a file object, a ``FixResult`` or a PDB ID.

    A string is taken as PDB text when it has several lines, as a path when
    such a file exists, and otherwise as a PDB ID to :func:`fetch`.
    """
    pdb = getattr(source, "pdb", None)
    if isinstance(pdb, str):  # FixResult
        return pdb
    if isinstance(source, bytes):
        return source.decode()
    if hasattr(source, "read"):
        text = source.read()
        return text.decode() if isinstance(text, bytes) else text
    if isinstance(source, os.PathLike):
        return _read_file(Path(source))
    if isinstance(source, str):
        if "\n" in source:
            return source
        path = Path(source).expanduser()
        if path.is_file():
            return _read_file(path)
        if is_pdb_id(source):
            return fetch(source, offline=offline)
        raise GlySysIOError(
            f"{source!r} is neither a file, PDB text nor a PDB ID", kind="read", path=source
        )
    raise TypeError(f"cannot read a structure from {type(source).__name__}")


def _read_file(path: Path) -> str:
    try:
        return path.read_text()
    except OSError as error:
        raise GlySysIOError(f"cannot read {path}: {error}", kind="read", path=str(path)) from error


def ccd_entries(ccd: Any) -> List[str]:
    """Normalize ``ccd=`` (a path, mmCIF text, or an iterable of either)."""
    if ccd is None:
        return []
    if isinstance(ccd, (str, os.PathLike)):
        ccd = [ccd]
    entries: List[str] = []
    for entry in ccd if isinstance(ccd, Iterable) else [ccd]:
        entries.append(os.fspath(entry) if isinstance(entry, os.PathLike) else str(entry))
    return entries


def cache_path(path: Optional[PathLike]) -> Optional[str]:
    return None if path is None else os.fspath(Path(path).expanduser())


def report_components(notes_json: str) -> None:
    """Log downloads and warn about chemical components that were not found."""
    notes = json.loads(notes_json)
    if notes.get("downloaded"):
        logger.info(
            "downloaded %d chemical component definitions from the RCSB: %s",
            len(notes["downloaded"]),
            ", ".join(notes["downloaded"]),
        )
    if notes.get("failed"):
        warnings.warn(
            "chemical component definitions not found (residues that need them "
            "are reported by preparation): " + "; ".join(notes["failed"]),
            GlySysWarning,
            stacklevel=3,
        )
