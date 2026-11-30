"""GlySys: Amber/GLYCAM preparation and native molecular dynamics of glycans,
glycoproteins and their complexes.

The pipeline in four calls::

    import glysys

    fixed = glysys.fix("1GYA")                 # a PDB ID, path or PDB text
    system = glysys.prepare(fixed, salt=0.15)  # ff14SB + GLYCAM06j-1 + TIP3P
    sim = glysys.Simulation(system, backend="auto", threads=8)
    trajectory = sim.run(ps=10)                # numpy arrays

Units throughout: lengths in Å, time in ps (time steps in fs), energies in
kcal/mol, temperature in K, pressure in bar, density in g/mL, charge in e.

No AmberTools, OpenMM or GROMACS is needed: preparation, energies and
dynamics run in the Rust library this package wraps. ``System.to_openmm()``
hands a system to OpenMM when it is installed.
"""

from __future__ import annotations

from ._native import __version__
from ._inputs import fetch
from ._protocol import default_protocol
from ._simulation import Frame, ReplicaSimulation, Simulation, Trajectory, devices
from ._structure import FixResult, InspectReport, fix, inspect
from ._system import OpenMMSystem, System, load, prepare
from .errors import (
    DeviceUnavailableError,
    EnergyError,
    GlySysError,
    GlySysIOError,
    GlySysWarning,
    InvalidOptionError,
    InvalidStructureError,
    MissingAtomsError,
    OutputExistsError,
    PreparationError,
    SimulationError,
    UnsupportedResidueError,
)

__all__ = [
    "__version__",
    "fetch",
    "fix",
    "inspect",
    "prepare",
    "load",
    "default_protocol",
    "devices",
    "FixResult",
    "InspectReport",
    "System",
    "OpenMMSystem",
    "Simulation",
    "ReplicaSimulation",
    "Trajectory",
    "Frame",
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
]
