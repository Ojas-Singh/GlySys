"""Native molecular dynamics (the engine of ``glysys-md``) from Python."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from . import _native
from ._inputs import PathLike
from ._protocol import ProtocolInput, from_native, resolve
from ._system import System, load
from .errors import GlySysIOError, InvalidOptionError

_FRAME_FIELDS = ("step", "time_ps", "potential_energy", "kinetic_energy", "temperature",
                 "pressure", "density", "box", "coordinates")


def devices() -> List[Dict[str, Any]]:
    """GPU adapters visible to wgpu (``glysys-md devices``): name, backend,
    device type and limits. An empty list means ``backend="auto"`` runs on
    the CPU."""
    return json.loads(_native.devices())


@dataclass(frozen=True)
class Frame:
    """One recorded frame. Coordinates in Å, energies in kcal/mol."""

    step: int
    time: float
    """Simulated time (ps)."""
    coordinates: np.ndarray
    potential_energy: float
    kinetic_energy: float
    temperature: float
    """Instantaneous kinetic temperature (K)."""
    pressure: float
    """Instantaneous pressure (bar); zero outside constant-pressure stages."""
    density: float
    """Density (g/mL); zero for implicit solvent."""
    box: np.ndarray
    """Box edges (Å); zeros for implicit solvent."""
    segment: str
    """The protocol stage the frame belongs to."""


class Trajectory:
    """Recorded frames as numpy arrays.

    Coordinates are float32 Å of shape ``(n_frames, n_atoms, 3)`` (the
    selected atoms, see ``Simulation(frame_atoms=...)``). In a periodic box
    every molecule is whole and has its first atom inside the box, as
    ``glysys-md`` writes frames. Every other array has one entry per frame.
    """

    def __init__(self, data: Dict[str, Any], atom_indices: Optional[np.ndarray] = None) -> None:
        self._data = data
        self.atom_indices = atom_indices
        """Atom indices of the coordinates, or ``None`` for every atom."""

    @classmethod
    def _empty(cls, atoms: int, atom_indices: Optional[np.ndarray]) -> "Trajectory":
        data = {key: np.zeros(0) for key in _FRAME_FIELDS}
        data["step"] = np.zeros(0, dtype=np.int64)
        data["box"] = np.zeros((0, 3))
        data["coordinates"] = np.zeros((0, atoms, 3), dtype=np.float32)
        data["segment"] = []
        return cls(data, atom_indices)

    def __len__(self) -> int:
        return len(self._data["step"])

    def __repr__(self) -> str:
        if not len(self):
            return "<glysys.Trajectory: no frames>"
        return (
            f"<glysys.Trajectory: {len(self)} frames of {self.coordinates.shape[1]} atoms, "
            f"{self.time[0]:g}-{self.time[-1]:g} ps>"
        )

    def __getitem__(self, index: Union[int, slice]) -> Union[Frame, "Trajectory"]:
        if isinstance(index, slice):
            data = {key: value[index] for key, value in self._data.items()}
            return Trajectory(data, self.atom_indices)
        d = self._data
        return Frame(
            step=int(d["step"][index]),
            time=float(d["time_ps"][index]),
            coordinates=d["coordinates"][index],
            potential_energy=float(d["potential_energy"][index]),
            kinetic_energy=float(d["kinetic_energy"][index]),
            temperature=float(d["temperature"][index]),
            pressure=float(d["pressure"][index]),
            density=float(d["density"][index]),
            box=d["box"][index],
            segment=str(d["segment"][index]),
        )

    def __iter__(self) -> Iterator[Frame]:
        for index in range(len(self)):
            yield self[index]  # type: ignore[misc]

    @property
    def coordinates(self) -> np.ndarray:
        return self._data["coordinates"]

    @property
    def step(self) -> np.ndarray:
        return self._data["step"]

    @property
    def time(self) -> np.ndarray:
        """Simulated time of every frame (ps)."""
        return self._data["time_ps"]

    @property
    def potential_energy(self) -> np.ndarray:
        return self._data["potential_energy"]

    @property
    def kinetic_energy(self) -> np.ndarray:
        return self._data["kinetic_energy"]

    @property
    def temperature(self) -> np.ndarray:
        return self._data["temperature"]

    @property
    def pressure(self) -> np.ndarray:
        return self._data["pressure"]

    @property
    def density(self) -> np.ndarray:
        return self._data["density"]

    @property
    def box(self) -> np.ndarray:
        return self._data["box"]

    @property
    def segment(self) -> List[str]:
        return list(self._data["segment"])

    def to_dict(self) -> Dict[str, Any]:
        """Every array, keyed as the properties are named."""
        out = {key: self._data[key] for key in _FRAME_FIELDS}
        out["time"] = out.pop("time_ps")
        out["segment"] = np.asarray(self._data["segment"])
        if self.atom_indices is not None:
            out["atom_indices"] = self.atom_indices
        return out

    def save_npz(self, path: PathLike) -> Path:
        """Save every array to a compressed ``.npz`` file."""
        np.savez_compressed(path, **self.to_dict())
        return Path(path)


def _system(source: Union[System, PathLike]) -> System:
    if isinstance(source, System):
        return source
    if isinstance(source, (str, os.PathLike)):
        return load(source)
    raise TypeError("Simulation needs a glysys.System or a prepared bundle directory")


class Simulation:
    """A native GlySys simulation (the engine behind ``glysys-md run``).

    Args:
        system: a :class:`System` or a prepared bundle directory.
        backend: ``"auto"`` (the GPU when it is usable and runs the
            protocol, else the CPU; :attr:`backend` and
            :attr:`fallback_reason` say which and why once the run has
            started), ``"cpu"`` or ``"gpu"`` (a :class:`SimulationError`
            naming the reason, raised here, when the GPU engine has no path
            for the protocol, or :class:`DeviceUnavailableError` without a
            usable GPU, instead of a fallback).
        threads: CPU threads of this simulation (default: all cores). On a
            shared node give each replica its own share.
        protocol: protocol fields replacing those of
            :func:`default_protocol` (a mapping with snake_case or camelCase
            keys, or a JSON file).
        mdp: GROMACS ``.mdp`` files of the GOTW recipe, in the order they run
            (a minimisation first, then one stage per dynamics file), read as
            ``glysys-md run --gromacs-mdp`` reads them.
        temperature: temperature (K).
        timestep, timestep_fs: time step (fs); above 2 fs the hydrogens need
            repartitioned masses (``hmr``, or a system prepared with it).
        hmr: hydrogen mass repartitioning for this run, as ``glysys-md run
            --hmr``: every hydrogen carries ``hmr`` x 1.008 Da (``True``: 3,
            3.024 Da), taken from the heavy atom it is bonded to.
        hmr_water: repartition the water hydrogens too (``True``) or not
            (``False``). ``None`` follows the integrator: water too for the
            leap-frog Nose-Hoover recipe above 2 fs (GROMACS' rule, which keeps
            its water at the right temperature and density), water left alone
            otherwise (ParmEd's rule, as :func:`prepare` with ``hmr``).
        seed: random seed (velocities and thermostat noise).
        frame_interval: steps between recorded frames.
        frame_atoms: atoms whose coordinates frames keep: ``"all"``,
            ``"solute"`` or an index array.
        checkpoint: continue from a checkpoint (a path or JSON text) written by
            :meth:`save_checkpoint` or by ``glysys-md``; the run keeps the
            checkpoint's protocol, so the protocol arguments do not apply.
        gpu_memory: ``"adaptive"`` or ``"low-memory"`` (the 256 MiB cap).
        gpu_memory_mib: an explicit GPU memory budget.

    Units: Å, ps, kcal/mol, K, bar, g/mL.

    Example::

        sim = glysys.Simulation(system, backend="cpu", threads=8)
        sim.minimize()
        trajectory = sim.run(ps=10)
        trajectory.coordinates.shape   # (n_frames, n_atoms, 3)
    """

    def __init__(
        self,
        system: Union[System, PathLike],
        *,
        backend: str = "auto",
        threads: Optional[int] = None,
        protocol: ProtocolInput = None,
        mdp: Optional[Sequence[PathLike]] = None,
        temperature: Optional[float] = None,
        timestep: Optional[float] = None,
        timestep_fs: Optional[float] = None,
        hmr: Union[None, bool, float] = None,
        hmr_water: Optional[bool] = None,
        seed: Optional[int] = None,
        frame_interval: Optional[int] = None,
        frame_atoms: Union[str, Sequence[int], np.ndarray] = "all",
        checkpoint: Optional[Union[PathLike, str]] = None,
        gpu_memory: str = "adaptive",
        gpu_memory_mib: Optional[int] = None,
    ) -> None:
        self.system = _system(system)
        """The prepared system the simulation started from."""
        if frame_interval is not None and int(frame_interval) <= 0:
            raise InvalidOptionError("frame_interval must be positive", kind="invalid_option")
        if timestep is not None and timestep_fs is not None and float(timestep) != float(timestep_fs):
            raise InvalidOptionError("timestep and timestep_fs disagree; give one", kind="invalid_option")
        protocol_json = resolve(
            self.system,
            protocol,
            mdp,
            hmr=hmr,
            hmr_water=hmr_water,
            temperature_k=temperature,
            timestep_fs=timestep if timestep_fs is None else timestep_fs,
            seed=seed,
            save_every=None if frame_interval is None else int(frame_interval),
        )
        selection: Optional[List[int]]
        if isinstance(frame_atoms, str):
            if frame_atoms == "all":
                selection = None
            elif frame_atoms == "solute":
                selection = list(range(self.system.n_solute_atoms))
            else:
                raise InvalidOptionError("frame_atoms is 'all', 'solute' or an index array", kind="invalid_option")
        else:
            selection = [int(i) for i in np.asarray(frame_atoms, dtype=np.int64).ravel()]
        checkpoint_json = None if checkpoint is None else _checkpoint_text(checkpoint)
        self._native = _native.NativeSimulation(
            self.system._native, protocol_json, backend, threads, gpu_memory, gpu_memory_mib,
            selection, checkpoint_json,
        )

    def __repr__(self) -> str:
        backend = self.backend or "not started"
        return (
            f"<glysys.Simulation: {self.system.n_atoms} atoms, step {self.step} ({self.time:g} ps), "
            f"backend {backend}, {len(self.trajectory)} frames>"
        )

    # -- running -------------------------------------------------------------

    def minimize(self, max_iterations: int = 500) -> float:
        """Minimize before the first :meth:`run` and return the potential energy
        (kcal/mol). Without this call, :meth:`run` minimizes as the protocol
        says (``minimization_iterations``, 500 by default); ``minimize(0)``
        skips it."""
        return self._native.minimize(int(max_iterations))

    def _steps(self, steps: Optional[int], ps: Optional[float], ns: Optional[float]) -> Optional[int]:
        given = [value is not None for value in (steps, ps, ns)]
        if sum(given) > 1:
            raise InvalidOptionError("give one of steps, ps or ns", kind="invalid_option")
        if steps is not None:
            if int(steps) < 0:
                raise InvalidOptionError("steps must not be negative", kind="invalid_option")
            return int(steps)
        duration = ps if ps is not None else (None if ns is None else ns * 1000.0)
        if duration is None:
            return None
        if duration < 0:
            raise InvalidOptionError("the duration must not be negative", kind="invalid_option")
        return int(round(duration * 1000.0 / self.timestep))

    def run(
        self,
        steps: Optional[int] = None,
        *,
        ps: Optional[float] = None,
        ns: Optional[float] = None,
        callback: Optional[Callable[[Frame], Any]] = None,
    ) -> Trajectory:
        """Integrate and return the frames recorded by this call.

        Give the length as ``steps``, ``ps`` or ``ns``; with none, the rest of
        the protocol's schedule runs. The run may go past the schedule: the
        last stage simply continues. ``callback(frame)`` is called for every
        frame as it is recorded. The GIL is released while integrating, and
        Ctrl-C stops the run after the current advance with every completed
        step and frame kept.
        """
        count = self._steps(steps, ps, ns)
        if count is None:
            count = self._native.remaining_steps()
        first = self._native.n_frames
        if count == 0:
            return self._frames(first, first)
        if callback is None:
            self._native.advance(count)
        else:
            interval = int(self.protocol["save_every"])
            done = 0
            while done < count:
                chunk = min(interval - self.step % interval, count - done)
                before = self._native.n_frames
                self._native.advance(chunk)
                done += chunk
                for frame in self._frames(before, self._native.n_frames):
                    callback(frame)
        return self._frames(first, self._native.n_frames)

    def _frames(self, start: int, stop: int) -> Trajectory:
        indices = self._native.frame_atoms()
        if stop <= start:
            return Trajectory._empty(self._native.frame_atom_count, indices)
        return Trajectory(self._native.frames(start, stop), indices)

    @property
    def trajectory(self) -> Trajectory:
        """Every frame recorded so far."""
        return self._frames(0, self._native.n_frames)

    def clear_trajectory(self) -> None:
        """Forget the recorded frames (to bound memory in long runs)."""
        self._native.clear_frames()

    # -- state ---------------------------------------------------------------

    @property
    def step(self) -> int:
        return self._native.step

    @property
    def time(self) -> float:
        """Simulated time (ps)."""
        return self.step * self.timestep / 1000.0

    @property
    def timestep(self) -> float:
        """Time step (fs)."""
        return self._native.timestep_fs

    @property
    def remaining_steps(self) -> int:
        """Steps left in the protocol's schedule."""
        return self._native.remaining_steps()

    @property
    def protocol(self) -> Dict[str, Any]:
        """The protocol (snake_case keys) with its planned schedule."""
        return from_native(json.loads(self._native.protocol_json()))

    @property
    def backend(self) -> Optional[str]:
        """``"CPU"`` or ``"GPU"`` once started, else ``None``."""
        return self._native.backend

    @property
    def fallback_reason(self) -> Optional[str]:
        """Why an ``auto`` run is on the CPU (no GPU path for the protocol, no
        usable GPU, or a GPU failure it recovered from), if it is; ``None``
        before the run has started."""
        return self._native.fallback_reason

    @property
    def threads(self) -> int:
        return self._native.threads

    @property
    def diagnostics(self) -> Optional[Dict[str, Any]]:
        """Backend, adapter, kernels, timings and counters (``run.json``)."""
        text = self._native.diagnostics_json()
        return None if text is None else json.loads(text)

    @property
    def positions(self) -> np.ndarray:
        """Current coordinates, ``(n_atoms, 3)``, Å (float64), as the integrator
        holds them (not wrapped into the box, unlike trajectory frames)."""
        return self._native.positions()

    @property
    def velocities(self) -> Optional[np.ndarray]:
        """Current velocities (Å/ps), in the integrator's convention
        (half-step for leap-frog and LF-middle)."""
        return self._native.velocities()

    @property
    def box(self) -> Optional[np.ndarray]:
        edges = np.array(self._native.box_angstrom())
        return edges if np.all(edges > 0) else None

    @property
    def potential_energy(self) -> Optional[float]:
        return self._native.potential_energy()

    @property
    def kinetic_energy(self) -> Optional[float]:
        return self._native.kinetic_energy()

    @property
    def temperature(self) -> Optional[float]:
        """Kinetic temperature (K) from the current velocities."""
        return self._native.temperature()

    @property
    def pressure(self) -> Optional[float]:
        return self._native.pressure()

    def current_system(self) -> System:
        """The system with the current coordinates and box (e.g. to write the
        minimized or equilibrated structure)."""
        return System(self._native.current_system())

    # -- checkpoints ---------------------------------------------------------

    def checkpoint(self) -> str:
        """A v3 runtime checkpoint as JSON text."""
        return self._native.checkpoint_json()

    def save_checkpoint(self, path: PathLike) -> Path:
        """Write a checkpoint atomically.

        ``Simulation(system, checkpoint=path)`` (or ``glysys-md resume`` with
        the file as ``checkpoint.json``) continues the run from the same
        step, coordinates, velocities, random streams and schedule. The
        restored session rebuilds its pair lists, so it follows the
        uninterrupted run to round-off, not bit for bit."""
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        try:
            temporary.write_text(self.checkpoint())
            temporary.replace(path)
        except OSError as error:
            raise GlySysIOError(f"cannot write {path}: {error}", kind="write", path=str(path)) from error
        return path


class ReplicaSimulation:
    """Replicas of one system integrated together on the GPU, one seed each
    (``glysys-md run --replicas N`` with batched execution): every explicit
    GPU kernel runs all replicas in one dispatch. Each replica follows the
    run a :class:`Simulation` with its seed would give (to the last bit, while
    the driver uses the same machine code), and its checkpoints are those of
    a single run.

    Args:
        system: a :class:`System` or a prepared bundle directory.
        replicas: how many (as many as one evaluator holds on the device:
            240 of the 7,714-atom glycan box of the benchmarks on a GB10).
        seeds: one seed per replica; default ``seed``, ``seed + 1``, ...
        protocol, mdp, temperature, timestep, timestep_fs, hmr, hmr_water,
            seed, frame_interval, frame_atoms, threads, gpu_memory,
            gpu_memory_mib: as for :class:`Simulation`. The protocol must have
            a GPU path in explicit solvent (leap-frog Nose-Hoover with
            Parrinello-Rahman for NPT, or Langevin BAOAB / LF-middle NVT with
            reaction field); anything else raises :class:`SimulationError`.

    A replica that fails (e.g. a constraint failure) stops alone and says why
    in :attr:`stopped`; the others go on.

    Example::

        replicas = glysys.ReplicaSimulation(system, replicas=8, seed=100)
        trajectories = replicas.run(ps=100)     # one Trajectory per replica
        replicas.save_checkpoint(3, "r3.json")  # continue with Simulation
    """

    def __init__(
        self,
        system: Union[System, PathLike],
        *,
        replicas: int,
        seeds: Optional[Sequence[int]] = None,
        threads: Optional[int] = None,
        protocol: ProtocolInput = None,
        mdp: Optional[Sequence[PathLike]] = None,
        temperature: Optional[float] = None,
        timestep: Optional[float] = None,
        timestep_fs: Optional[float] = None,
        hmr: Union[None, bool, float] = None,
        hmr_water: Optional[bool] = None,
        seed: Optional[int] = None,
        frame_interval: Optional[int] = None,
        frame_atoms: Union[str, Sequence[int], np.ndarray] = "all",
        gpu_memory: str = "adaptive",
        gpu_memory_mib: Optional[int] = None,
    ) -> None:
        self.system = _system(system)
        """The prepared system the replicas started from."""
        if int(replicas) <= 0:
            raise InvalidOptionError("replicas must be positive", kind="invalid_option")
        if frame_interval is not None and int(frame_interval) <= 0:
            raise InvalidOptionError("frame_interval must be positive", kind="invalid_option")
        if timestep is not None and timestep_fs is not None and float(timestep) != float(timestep_fs):
            raise InvalidOptionError("timestep and timestep_fs disagree; give one", kind="invalid_option")
        protocol_json = resolve(
            self.system,
            protocol,
            mdp,
            hmr=hmr,
            hmr_water=hmr_water,
            temperature_k=temperature,
            timestep_fs=timestep if timestep_fs is None else timestep_fs,
            seed=seed,
            save_every=None if frame_interval is None else int(frame_interval),
        )
        if seeds is None:
            first = int(json.loads(protocol_json).get("seed", 0))
            seeds = [first + replica for replica in range(int(replicas))]
        seeds = [int(value) for value in seeds]
        if len(seeds) != int(replicas):
            raise InvalidOptionError("give one seed per replica", kind="invalid_option")
        selection = _frame_selection(self.system, frame_atoms)
        self._native = _native.NativeReplicaSimulation(
            self.system._native, protocol_json, seeds, threads, gpu_memory, gpu_memory_mib, selection,
        )

    def __repr__(self) -> str:
        return (
            f"<glysys.ReplicaSimulation: {self.n_replicas} replicas of {self.system.n_atoms} atoms, "
            f"step {self.step}>"
        )

    def __len__(self) -> int:
        return self.n_replicas

    def minimize(self, max_iterations: int = 500) -> None:
        """Minimize once for every replica before the first :meth:`run`."""
        self._native.minimize(int(max_iterations))

    def run(
        self,
        steps: Optional[int] = None,
        *,
        ps: Optional[float] = None,
        ns: Optional[float] = None,
    ) -> List[Trajectory]:
        """Integrate every running replica and return the frames this call
        recorded, one :class:`Trajectory` per replica. Length as for
        :meth:`Simulation.run`; with none, the rest of the schedule."""
        count = _step_count(steps, ps, ns, self.timestep)
        if count is None:
            count = self._native.remaining_steps()
        first = [self._native.n_frames(r) for r in range(self.n_replicas)]
        if count > 0:
            self._native.advance(count)
        return [self._frames(r, first[r], self._native.n_frames(r)) for r in range(self.n_replicas)]

    def _frames(self, replica: int, start: int, stop: int) -> Trajectory:
        indices = self._native.frame_atoms()
        if stop <= start:
            return Trajectory._empty(self._native.frame_atom_count, indices)
        return Trajectory(self._native.frames(replica, start, stop), indices)

    @property
    def trajectories(self) -> List[Trajectory]:
        """Every frame recorded so far, per replica."""
        return [self._frames(r, 0, self._native.n_frames(r)) for r in range(self.n_replicas)]

    def clear_trajectories(self) -> None:
        self._native.clear_frames()

    @property
    def n_replicas(self) -> int:
        return self._native.n_replicas

    @property
    def seeds(self) -> List[int]:
        return list(self._native.seeds)

    @property
    def step(self) -> int:
        """The step the running replicas have reached."""
        return self._native.step

    @property
    def time(self) -> float:
        return self.step * self.timestep / 1000.0

    @property
    def timestep(self) -> float:
        return self._native.timestep_fs

    @property
    def remaining_steps(self) -> int:
        return self._native.remaining_steps()

    @property
    def stopped(self) -> List[Optional[str]]:
        """Why each replica stopped, or ``None`` while it runs."""
        return [self._native.stopped(r) for r in range(self.n_replicas)]

    def protocol(self, replica: int = 0) -> Dict[str, Any]:
        return from_native(json.loads(self._native.protocol_json(int(replica))))

    def diagnostics(self, replica: int = 0) -> Optional[Dict[str, Any]]:
        text = self._native.diagnostics_json(int(replica))
        return None if text is None else json.loads(text)

    def positions(self, replica: int) -> np.ndarray:
        """A replica's current coordinates, ``(n_atoms, 3)``, Å."""
        return self._native.positions(int(replica))

    def box(self, replica: int) -> Optional[np.ndarray]:
        edges = np.array(self._native.box_angstrom(int(replica)))
        return edges if np.all(edges > 0) else None

    def checkpoint(self, replica: int) -> str:
        """A replica's v3 runtime checkpoint (JSON), the format of a single
        run: ``Simulation(system, checkpoint=...)`` continues it."""
        return self._native.checkpoint_json(int(replica))

    def save_checkpoint(self, replica: int, path: PathLike) -> Path:
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        try:
            temporary.write_text(self.checkpoint(replica))
            temporary.replace(path)
        except OSError as error:
            raise GlySysIOError(f"cannot write {path}: {error}", kind="write", path=str(path)) from error
        return path


def _frame_selection(system: System, frame_atoms: Union[str, Sequence[int], np.ndarray]) -> Optional[List[int]]:
    if isinstance(frame_atoms, str):
        if frame_atoms == "all":
            return None
        if frame_atoms == "solute":
            return list(range(system.n_solute_atoms))
        raise InvalidOptionError("frame_atoms is 'all', 'solute' or an index array", kind="invalid_option")
    return [int(i) for i in np.asarray(frame_atoms, dtype=np.int64).ravel()]


def _step_count(steps: Optional[int], ps: Optional[float], ns: Optional[float], timestep_fs: float) -> Optional[int]:
    given = [value is not None for value in (steps, ps, ns)]
    if sum(given) > 1:
        raise InvalidOptionError("give one of steps, ps or ns", kind="invalid_option")
    if steps is not None:
        if int(steps) < 0:
            raise InvalidOptionError("steps must not be negative", kind="invalid_option")
        return int(steps)
    duration = ps if ps is not None else (None if ns is None else ns * 1000.0)
    if duration is None:
        return None
    if duration < 0:
        raise InvalidOptionError("the duration must not be negative", kind="invalid_option")
    return int(round(duration * 1000.0 / timestep_fs))


def _checkpoint_text(checkpoint: Union[PathLike, str]) -> str:
    if isinstance(checkpoint, str) and checkpoint.lstrip().startswith("{"):
        return checkpoint
    path = Path(checkpoint)
    try:
        return path.read_text()
    except OSError as error:
        raise GlySysIOError(f"cannot read {path}: {error}", kind="read", path=str(path)) from error
