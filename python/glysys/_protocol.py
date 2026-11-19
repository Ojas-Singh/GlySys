"""Simulation protocols as Python dictionaries.

GlySys stores a protocol as JSON with camelCase keys and kebab-case values
(``{"timestepFs": 2.0, "thermostat": "v-rescale"}``). Python callers may use
snake_case keys and underscores in values (``{"timestep_fs": 2.0,
"thermostat": "v_rescale"}``); both are accepted, and protocols are returned
with snake_case keys.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union, TYPE_CHECKING

from . import _native
from .errors import InvalidOptionError

if TYPE_CHECKING:  # pragma: no cover
    from ._system import System

_ENUM_KEYS = {
    "solvent",
    "equilibrationEnsemble",
    "productionEnsemble",
    "ensemble",
    "constraints",
    "thermostat",
    "electrostatics",
    "pressureCoupling",
    "langevinDiscretization",
}
_ALIASES = {
    "hbonds": "h-bonds",
    "vrescale": "v-rescale",
    "rf": "reaction-field",
    "nosehoover": "nose-hoover",
    "montecarlo": "monte-carlo",
    "lfmiddle": "lf-middle",
}


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def _snake(key: str) -> str:
    return re.sub(r"(?<!^)([A-Z])", r"_\1", key).lower()


def to_native(value: Any, key: Optional[str] = None) -> Any:
    """snake_case keys and values to the JSON form GlySys reads."""
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            camel = _camel(str(k))
            out[camel] = to_native(v, camel)
        return out
    if isinstance(value, (list, tuple)):
        return [to_native(v, key) for v in value]
    if key in _ENUM_KEYS and isinstance(value, str):
        text = value.strip().lower().replace("_", "-")
        return _ALIASES.get(text.replace("-", ""), text)
    if key == "seed" and isinstance(value, int):
        return str(value)
    return value


def from_native(value: Any, key: Optional[str] = None) -> Any:
    """GlySys protocol JSON to a Python dictionary with snake_case keys."""
    if isinstance(value, Mapping):
        return {_snake(k): from_native(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [from_native(v, key) for v in value]
    if key == "seed" and isinstance(value, str):
        return int(value)
    return value


ProtocolInput = Union[None, Mapping[str, Any], str, "os.PathLike[str]"]


def _overrides(protocol: ProtocolInput) -> Dict[str, Any]:
    if protocol is None:
        return {}
    if isinstance(protocol, (str, os.PathLike)):
        path = Path(protocol)
        try:
            protocol = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise InvalidOptionError(f"cannot read protocol {path}: {error}", kind="invalid_option") from error
    if not isinstance(protocol, Mapping):
        raise InvalidOptionError("a protocol is a mapping or a JSON file", kind="invalid_option")
    return to_native(protocol)


def _hmr_factor(hmr: Union[None, bool, float]) -> Optional[float]:
    """``hmr=True`` is factor 3 (3.024 Da hydrogens), as a bare ``--hmr``."""
    if hmr is None or hmr is False:
        return None
    if hmr is True:
        return 3.0
    return float(hmr)


def resolve(
    system: "System",
    protocol: ProtocolInput = None,
    mdp: Optional[Sequence[Union[str, "os.PathLike[str]"]]] = None,
    hmr: Union[None, bool, float] = None,
    hmr_water: Optional[bool] = None,
    **overrides: Any,
) -> str:
    """The validated protocol JSON for a run (native form)."""
    fields = _overrides(protocol)
    fields.update(to_native({k: v for k, v in overrides.items() if v is not None}))
    files = [os.fspath(path) for path in (mdp or [])]
    return _native.resolve_protocol(
        system._native, json.dumps(fields) if fields else None, files, _hmr_factor(hmr),
        None if hmr_water is None else bool(hmr_water),
    )


def default_protocol(
    system: "System",
    *,
    mdp: Optional[Iterable[Union[str, "os.PathLike[str]"]]] = None,
) -> Dict[str, Any]:
    """The protocol a :class:`~glysys.Simulation` of ``system`` uses by default.

    For a solvated box: explicit TIP3P with reaction field (9 Å cutoff,
    dielectric 78.5), SETTLE waters and 2 fs Langevin dynamics at 300 K in
    NVT; for a dry system: implicit OBC2 solvent at 1 fs. This is exactly what
    ``glysys-md run`` infers without ``--protocol``.
    With ``mdp=`` the protocol of GROMACS parameter files of the GOTW recipe
    (``glysys-md run --gromacs-mdp``).

    Edit the returned dictionary and pass it as ``Simulation(...,
    protocol=...)``.
    """
    return from_native(json.loads(resolve(system, None, list(mdp or []))))
