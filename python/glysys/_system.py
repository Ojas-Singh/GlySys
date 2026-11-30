"""Prepared systems: preparation, files, arrays, energies and OpenMM handoff."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

import numpy as np

from . import _native
from ._inputs import PathLike, cache_path, ccd_entries, read_source, report_components
from ._structure import _altloc, _protonation
from .errors import GlySysIOError, InvalidOptionError

_COUNTERIONS = {"na": "sodium", "sodium": "sodium", "ca": "calcium", "calcium": "calcium",
                "mg": "magnesium", "magnesium": "magnesium"}
_ENERGY_MODELS = ("auto", "vacuum", "obc2", "rf", "pme")


_PROTEIN_FORCE_FIELDS = ("ff14sb", "ff19sb")
_WATER_MODELS = ("tip3p", "opc", "opc3", "spce", "tip4pew")


def prepare(
    source: Any,
    *,
    fix: bool = False,
    padding: float = 12.0,
    salt: float = 0.15,
    seed: int = 0,
    water: bool = True,
    ions: bool = True,
    protonation: Optional[Mapping[str, str]] = None,
    cacl2: float = 0.0,
    mgcl2: float = 0.0,
    counterion: str = "na",
    ecc: bool = False,
    hmr: Union[None, bool, float] = None,
    hmr_water: bool = False,
    protein_ff: str = "ff14sb",
    water_model: str = "tip3p",
    model: int = 1,
    altloc: Optional[str] = None,
    ccd: Any = None,
    offline: bool = False,
    ccd_cache: Optional[PathLike] = None,
) -> "System":
    """Parameterize, solvate and ionize a structure (``glysysbuilder prepare``).

    Proteins get Amber ff14SB (or ff19SB), carbohydrates GLYCAM06j-1, DNA/RNA
    OL15/OL3, structural metal ions Li/Merz 12-6 and other small molecules
    OpenFF Sage 2.2.1 with AM1-BCC charges; the solute is put in a TIP3P box
    (or another water model's) with ions.

    Args:
        source: a path, PDB text, a file object, a :class:`FixResult` or a PDB
            ID (downloaded from the RCSB).
        fix: repair the structure first (missing atoms, internal gaps, modified
            residues, hydrogens; crystal water removed), as ``prepare --fix``.
        padding: minimum solute-to-box-face distance (Å).
        salt: NaCl concentration (mol/L) of the bath; ion counts follow SLTCAP.
        seed: seed of the ion placement (the same seed gives the same system).
        water: add a periodic TIP3P box; ``False`` gives a dry, non-periodic
            system (and no ions).
        ions: add neutralizing ions and salt.
        protonation: explicit states, e.g. ``{"A:42": "HID"}``.
        cacl2, mgcl2: CaCl2 / MgCl2 concentrations (mol/L) on top of the NaCl.
        counterion: cation neutralizing a negative solute: ``"na"``, ``"ca"``
            or ``"mg"``.
        ecc: electronic continuum correction (prosECCo75 conventions).
        hmr: hydrogen mass repartitioning, as ``prepare --hmr``: every
            hydrogen carries ``hmr`` x 1.008 Da (``True``: 3, 3.024 Da, which
            allows a 4 fs step), taken from the heavy atom it is bonded to.
        hmr_water: repartition the water too (GROMACS' rule); by default water
            is left alone (ParmEd's rule). A :class:`Simulation` can instead
            repartition at run time (``Simulation(..., hmr=...)``).
        protein_ff: ``"ff14sb"`` or ``"ff19sb"`` (residue-specific CMAP terms;
            its authors recommend OPC water), as ``prepare --protein-ff``.
        water_model: ``"tip3p"``, ``"opc"``, ``"opc3"``, ``"spce"`` or
            ``"tip4pew"``, with the ion parameters AmberTools loads for it, as
            ``prepare --water``. A system with ff19SB or another water than
            TIP3P is written for OpenMM, Amber and GROMACS (:meth:`System.write`,
            :meth:`System.to_openmm`) and its energies are evaluated, but
            :class:`Simulation` refuses it.
        model: PDB MODEL number.
        altloc: preferred alternate-location identifier.
        ccd: Chemical Component Dictionary mmCIF files, directories or text.
        offline: never download component definitions (or the PDB entry).
        ccd_cache: cache for downloaded definitions (``~/.cache/glysys/ccd``).

    Returns:
        The prepared :class:`System`.

    Raises:
        UnsupportedResidueError, MissingAtomsError, PreparationError: with the
            residue at fault (and, for an unrepaired input, the inspect report
            in ``error.report`` listing every residue at fault).
    """
    if counterion.lower() not in _COUNTERIONS:
        raise InvalidOptionError("counterion must be 'na', 'ca' or 'mg'", kind="invalid_option")
    if protein_ff.lower() not in _PROTEIN_FORCE_FIELDS:
        raise InvalidOptionError("protein_ff must be 'ff14sb' or 'ff19sb'", kind="invalid_option")
    if water_model.lower() not in _WATER_MODELS:
        raise InvalidOptionError(
            "water_model must be one of " + ", ".join(repr(m) for m in _WATER_MODELS), kind="invalid_option"
        )
    options: Dict[str, Any] = {
        "padding_angstrom": float(padding),
        "salt_molar": float(salt),
        "cacl2_molar": float(cacl2),
        "mgcl2_molar": float(mgcl2),
        "counterion": _COUNTERIONS[counterion.lower()],
        "ecc": bool(ecc),
        "add_water": bool(water),
        "add_ions": bool(ions) and bool(water),
        "seed": int(seed),
        "model": int(model),
        "altloc": _altloc(altloc),
        "repair": bool(fix),
        "protonation": _protonation(protonation),
        "protein_force_field": protein_ff.lower(),
        "water_model": water_model.lower(),
    }
    if hmr is not None and hmr is not False:
        options["mass_repartition_factor"] = 3.0 if hmr is True else float(hmr)
        options["mass_repartition_water"] = bool(hmr_water)
    elif hmr_water:
        raise InvalidOptionError("hmr_water needs hmr", kind="invalid_option")
    text = read_source(source, offline=offline)
    native, notes = _native.prepare(text, json.dumps(options), ccd_entries(ccd), offline, cache_path(ccd_cache))
    report_components(notes)
    return System(native)


def load(path: PathLike) -> "System":
    """Load a prepared system from a bundle directory or ``system.snapshot.json``."""
    path = Path(path)
    snapshot = path / "system.snapshot.json" if path.is_dir() else path
    try:
        text = snapshot.read_text()
    except OSError as error:
        raise GlySysIOError(f"cannot read {snapshot}: {error}", kind="read", path=str(snapshot)) from error
    return System(_native.NativeSystem.from_snapshot(text))


_HOH_DEGREES = 104.52
_HOH_KCAL_MOL_RAD2 = 100.0
_OH_NM = 0.09572


def _glysys_water(system: Any, topology: Any, rigid: bool) -> None:
    """Give every TIP3P water of an OpenMM system made from a GlySys prmtop
    GlySys' own terms: the H-O-H angle, no H-H spring, and for a rigid water
    the H-H constraint at the distance that angle gives (as
    ``benchmarks/glysys_water.py``)."""
    import math

    import openmm

    waters = []
    for residue in topology.residues():
        if residue.name not in ("HOH", "WAT", "TIP3"):
            continue
        atoms = list(residue.atoms())
        oxygens = [a.index for a in atoms if a.element is not None and a.element.symbol == "O"]
        hydrogens = [a.index for a in atoms if a.element is not None and a.element.symbol == "H"]
        # TIP3P only: other models carry no angle in GlySys either
        if len(oxygens) == 1 and len(hydrogens) == 2 and len(atoms) == 3:
            waters.append((oxygens[0], hydrogens[0], hydrogens[1]))
    if waters and _has_hh_angle_free_model(system, waters):
        return
    hh_pairs = {frozenset((h1, h2)) for _, h1, h2 in waters}
    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                a, b, length, _ = force.getBondParameters(index)
                if frozenset((a, b)) in hh_pairs:
                    force.setBondParameters(index, a, b, length, 0.0)
    angles = next(f for f in system.getForces() if isinstance(f, openmm.HarmonicAngleForce))
    present = set()
    for index in range(angles.getNumAngles()):
        a, b, c, _, _ = angles.getAngleParameters(index)
        present.add((min(a, c), b, max(a, c)))
    for oxygen, h1, h2 in waters:
        if (min(h1, h2), oxygen, max(h1, h2)) not in present:
            # OpenMM's harmonic angle is k/2 (theta - theta0)^2, Amber's K (theta - theta0)^2
            angles.addAngle(h1, oxygen, h2, math.radians(_HOH_DEGREES), 2.0 * _HOH_KCAL_MOL_RAD2 * 4.184)
    if rigid:
        hh_nm = 2.0 * _OH_NM * math.sin(math.radians(_HOH_DEGREES) / 2.0)
        constrained = {}
        for index in range(system.getNumConstraints()):
            a, b, _ = system.getConstraintParameters(index)
            constrained[frozenset((a, b))] = index
        for _, h1, h2 in waters:
            index = constrained.get(frozenset((h1, h2)))
            if index is None:
                system.addConstraint(h1, h2, hh_nm)
            else:
                system.setConstraintParameters(index, h1, h2, hh_nm)


def _has_hh_angle_free_model(system: Any, waters: List[Any]) -> bool:
    """Whether the waters are of a model other than TIP3P (OPC3, SPC/E): their
    O-H bond is not TIP3P's 0.9572 Å, and GlySys evaluates them as the prmtop has
    them."""
    import openmm

    oxygen, h1, _ = waters[0]
    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                a, b, length, _ = force.getBondParameters(index)
                if {a, b} == {oxygen, h1}:
                    return abs(length.value_in_unit(openmm.unit.nanometer) - _OH_NM) > 1e-6
    return False


class OpenMMSystem(NamedTuple):
    """An OpenMM handoff: what ``app.Simulation(topology, system, ...)`` needs."""

    system: Any
    """``openmm.System``"""
    topology: Any
    """``openmm.app.Topology`` (with the periodic box of a solvated system)."""
    positions: Any
    """Positions as an OpenMM ``Quantity`` in nm."""
    prmtop: Any
    """The ``openmm.app.AmberPrmtopFile``, to call ``createSystem`` yourself."""


def _write_text(path: PathLike, text: str) -> Path:
    path = Path(path)
    try:
        path.write_text(text)
    except OSError as error:
        raise GlySysIOError(f"cannot write {path}: {error}", kind="write", path=str(path)) from error
    return path


class System:
    """A prepared, parameterized system.

    Units: positions in Å, charges in e, masses in Da, energies in kcal/mol,
    gradients in kcal/mol/Å. Atoms of the solute come first, then water and
    ions. A ``System`` is immutable except for :attr:`positions`.

    Create one with :func:`glysys.prepare` or :func:`glysys.load`.
    """

    __slots__ = ("_native",)

    def __init__(self, native: "_native.NativeSystem") -> None:
        self._native = native

    # Pickling goes through the lossless snapshot.
    def __getstate__(self) -> str:
        return self._native.snapshot_json()

    def __setstate__(self, state: str) -> None:
        self._native = _native.NativeSystem.from_snapshot(state)

    def __repr__(self) -> str:
        r = self.report
        if self.is_periodic:
            solvent = (
                f"{r['waters']} waters, {r['sodium_ions']} Na+, {r['chloride_ions']} Cl-"
                + (f", {r.get('calcium_ions', 0)} Ca2+" if r.get("calcium_ions") else "")
                + (f", {r.get('magnesium_ions', 0)} Mg2+" if r.get("magnesium_ions") else "")
                + ", box " + " x ".join(f"{edge:.1f}" for edge in self.box) + " Å"
            )
        else:
            solvent = "no solvent"
        return (
            f"<glysys.System: {self.n_atoms} atoms ({self.n_solute_atoms} solute, {len(self.glycans)} glycans), "
            f"{solvent}, charge {self.charge:+.3f}>"
        )

    # -- description ---------------------------------------------------------

    @property
    def report(self) -> Dict[str, Any]:
        """The build report: options, provenance, glycans, counts, charge, box,
        warnings (``manifest.json`` without the output hashes)."""
        return json.loads(self._native.report_json())

    @property
    def manifest(self) -> Dict[str, Any]:
        """``manifest.json`` exactly as :meth:`write` writes it, with the SHA-256
        of every output file (this serializes every file)."""
        return json.loads(self._native.bundle()["manifest.json"])

    @property
    def metadata(self) -> Dict[str, Any]:
        """Protein chains, glycan trees, glycosylation sites, annotations."""
        return json.loads(self._native.metadata_json())

    @property
    def glycans(self) -> List[Dict[str, Any]]:
        """Glycans: attachment site, WURCS, GLYCAM sequence, residue count."""
        return self.report.get("glycans", [])

    @property
    def warnings(self) -> List[Dict[str, str]]:
        """Decisions recorded during preparation, as ``{"code", "message"}``."""
        return self.report.get("warnings", [])

    @property
    def n_atoms(self) -> int:
        return self._native.n_atoms

    @property
    def n_residues(self) -> int:
        return self._native.n_residues

    @property
    def n_solute_atoms(self) -> int:
        """Atoms of the solute (the first atoms, before added water and ions)."""
        return self._native.n_solute_atoms

    @property
    def charge(self) -> float:
        """Total charge (e)."""
        return self._native.charge

    @property
    def is_periodic(self) -> bool:
        return all(edge > 0 for edge in self._native.box_angstrom)

    @property
    def box(self) -> Optional[np.ndarray]:
        """Rectangular box edges (Å), or ``None`` for a dry, non-periodic system."""
        return np.array(self._native.box_angstrom) if self.is_periodic else None

    # -- arrays --------------------------------------------------------------

    @property
    def positions(self) -> np.ndarray:
        """Coordinates, shape ``(n_atoms, 3)``, Å (a copy)."""
        return self._native.positions()

    @positions.setter
    def positions(self, value: Any) -> None:
        self._native = self._native.with_positions(self._as_positions(value))

    def _as_positions(self, value: Any) -> np.ndarray:
        array = np.ascontiguousarray(value, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(-1, 3)
        return array

    @property
    def charges(self) -> np.ndarray:
        """Partial charges (e)."""
        return self._native.charges()

    @property
    def masses(self) -> np.ndarray:
        """Masses (Da)."""
        return self._native.masses()

    @property
    def elements(self) -> np.ndarray:
        """Atomic numbers."""
        return self._native.elements()

    @property
    def lennard_jones(self) -> Tuple[np.ndarray, np.ndarray]:
        """Amber Lennard-Jones parameters ``(Rmin/2 in Å, epsilon in kcal/mol)``."""
        return self._native.lj_radii(), self._native.lj_epsilons()

    @property
    def atom_names(self) -> np.ndarray:
        return np.asarray(self._native.atom_names())

    @property
    def atom_types(self) -> np.ndarray:
        """Force-field atom types (Amber, GLYCAM, OpenFF)."""
        return np.asarray(self._native.atom_types())

    @property
    def residue_index(self) -> np.ndarray:
        """Residue of every atom (index into the per-residue arrays)."""
        return self._native.residue_index()

    @property
    def residue_names(self) -> np.ndarray:
        """Per-residue names (Amber/GLYCAM, e.g. ``NLN``, ``4YB``, ``WAT``)."""
        return np.asarray(self._native.residue_names())

    @property
    def residue_numbers(self) -> np.ndarray:
        return self._native.residue_numbers()

    @property
    def chain_ids(self) -> np.ndarray:
        """Per-residue chain identifiers."""
        return np.asarray(self._native.chain_ids())

    @property
    def insertion_codes(self) -> np.ndarray:
        return np.asarray(self._native.insertion_codes())

    @property
    def bonds(self) -> np.ndarray:
        """Bonded atom pairs, shape ``(n_bonds, 2)``."""
        return self._native.bonds()

    @property
    def term_counts(self) -> Dict[str, int]:
        """Numbers of bonds, angles, proper and improper torsions."""
        return dict(self._native.term_counts())

    @property
    def solute_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_atoms, dtype=bool)
        mask[: self.n_solute_atoms] = True
        return mask

    def select(self, *, residue_names: Any = None, chains: Any = None, atom_names: Any = None,
               solute: Optional[bool] = None) -> np.ndarray:
        """Indices of the atoms matching every given criterion.

        Example: ``system.select(residue_names=["0YB", "4YB"], atom_names="C1")``.
        """
        mask = np.ones(self.n_atoms, dtype=bool)
        residue = self.residue_index
        if residue_names is not None:
            names = [residue_names] if isinstance(residue_names, str) else list(residue_names)
            mask &= np.isin(self.residue_names, names)[residue]
        if chains is not None:
            wanted = [chains] if isinstance(chains, str) else list(chains)
            mask &= np.isin(self.chain_ids, wanted)[residue]
        if atom_names is not None:
            wanted = [atom_names] if isinstance(atom_names, str) else list(atom_names)
            mask &= np.isin(self.atom_names, wanted)
        if solute is not None:
            mask &= self.solute_mask if solute else ~self.solute_mask
        return np.flatnonzero(mask)

    def glycan_atoms(self, tree: Optional[int] = None) -> np.ndarray:
        """Indices of the atoms of every glycan (or of glycan ``tree``, in the
        order of :attr:`glycans`)."""
        trees = self.metadata.get("glycan_trees", [])
        if tree is not None:
            trees = [trees[tree]]
        wanted = {
            (residue["chain"], int(residue["number"]), residue.get("insertion_code") or "")
            for entry in trees
            for residue in entry["residue_ids"]
        }
        keys = zip(self.chain_ids.tolist(), self.residue_numbers.tolist(), self.insertion_codes.tolist())
        is_glycan = np.array([key in wanted for key in keys], dtype=bool)
        return np.flatnonzero(is_glycan[self.residue_index])

    # -- derived systems -----------------------------------------------------

    def with_positions(self, positions: Any) -> "System":
        """A copy with other coordinates (shape ``(n_atoms, 3)``, Å)."""
        return System(self._native.with_positions(self._as_positions(positions)))

    def solute(self) -> "System":
        """The solute alone: no water, ions or periodic box."""
        return System(self._native.solute())

    def copy(self) -> "System":
        return System(self._native)

    # -- files ---------------------------------------------------------------

    def write(self, directory: PathLike, *, overwrite: bool = False) -> Path:
        """Write the bundle ``glysysbuilder prepare`` writes: ``system.prmtop``,
        ``system.inpcrd``, ``system.top``, ``system.gro``, ``system.pdb``,
        ``system.snapshot.json`` and ``manifest.json``.

        Raises:
            OutputExistsError: the directory holds a bundle and ``overwrite``
                is false.
        """
        self._native.write_bundle(os.fspath(directory), overwrite)
        return Path(directory)

    def to_prmtop(self, path: Optional[PathLike] = None) -> Union[str, Path]:
        """Amber topology text, or write it to ``path`` and return the path."""
        text = self._native.prmtop()
        return text if path is None else _write_text(path, text)

    def to_inpcrd(self, path: Optional[PathLike] = None) -> Union[str, Path]:
        """Amber coordinates (with the box) as text, or written to ``path``."""
        text = self._native.inpcrd()
        return text if path is None else _write_text(path, text)

    def to_gromacs(self, top: Optional[PathLike] = None, gro: Optional[PathLike] = None) -> Tuple[str, str]:
        """GROMACS ``(topology, coordinates)`` text; written where paths are given."""
        top_text, gro_text = self._native.gromacs_top(), self._native.gro()
        if top is not None:
            _write_text(top, top_text)
        if gro is not None:
            _write_text(gro, gro_text)
        return top_text, gro_text

    def to_pdb(self, path: Optional[PathLike] = None) -> Union[str, Path]:
        """PDB text (Amber/GLYCAM names), or written to ``path``."""
        text = self._native.pdb()
        return text if path is None else _write_text(path, text)

    def to_snapshot(self, path: Optional[PathLike] = None) -> Union[str, Path]:
        """The lossless ``system.snapshot.json`` that native runs read."""
        text = self._native.snapshot_json()
        return text if path is None else _write_text(path, text)

    def files(self) -> Dict[str, str]:
        """Every bundle file as text, keyed by file name."""
        return dict(self._native.bundle())

    # -- energies ------------------------------------------------------------

    def _energy(self, model: str, positions: Any, gradient: bool, cutoff: float, rf_dielectric: float,
                dispersion_correction: bool, ewald_tolerance: float, fourier_spacing: float,
                pme_order: int, threads: Optional[int]):
        if model not in _ENERGY_MODELS:
            raise InvalidOptionError(f"model must be one of {_ENERGY_MODELS}", kind="invalid_option")
        if model == "auto":
            model = "rf" if self.is_periodic else "obc2"
        array = None if positions is None else self._as_positions(positions)
        return self._native.energy(
            model, float(cutoff), float(rf_dielectric), bool(dispersion_correction), array, gradient,
            float(ewald_tolerance), float(fourier_spacing), int(pme_order), threads,
        )

    def energy(
        self,
        components: bool = False,
        *,
        model: str = "auto",
        positions: Any = None,
        cutoff: float = 9.0,
        rf_dielectric: float = 78.5,
        dispersion_correction: bool = False,
        ewald_tolerance: float = 1e-5,
        fourier_spacing: float = 1.2,
        pme_order: int = 4,
        threads: Optional[int] = None,
    ) -> Union[float, Dict[str, float]]:
        """Potential energy (kcal/mol) through ``glysys-energy``.

        Args:
            components: return a dictionary of terms (``bonds``, ``angles``,
                ``proper_torsions``, ``improper_torsions``, ``van_der_waals``,
                ``electrostatics``, ``generalized_born``, ``surface_area``,
                ``restraints``, ``dispersion_correction``; ``cmap`` for an
                ff19SB system) plus ``total``.
            model: ``"rf"`` periodic reaction field (the default dynamics model
                of a solvated box), ``"pme"`` smooth particle-mesh Ewald,
                ``"obc2"`` OBC2 implicit solvent (the default of a dry system),
                ``"vacuum"`` no cutoff and dielectric 1; ``"auto"`` picks
                ``rf`` for a periodic system and ``obc2`` otherwise.
            positions: evaluate at these coordinates instead (``(n_atoms, 3)``, Å).
            cutoff: nonbonded cutoff of ``rf`` and ``pme`` (Å).
            rf_dielectric: reaction-field solvent dielectric.
            dispersion_correction: add the homogeneous long-range
                Lennard-Jones correction (periodic models).
            ewald_tolerance, fourier_spacing, pme_order: PME settings with the
                GROMACS meaning (``ewald-rtol``, ``fourierspacing`` in Å,
                ``pme-order``).
            threads: CPU threads for this call (default: all).
        """
        terms, _ = self._energy(model, positions, False, cutoff, rf_dielectric, dispersion_correction,
                                ewald_tolerance, fourier_spacing, pme_order, threads)
        return dict(terms) if components else float(terms["total"])

    def gradient(self, *, model: str = "auto", positions: Any = None, cutoff: float = 9.0,
                 rf_dielectric: float = 78.5, dispersion_correction: bool = False,
                 ewald_tolerance: float = 1e-5, fourier_spacing: float = 1.2, pme_order: int = 4,
                 threads: Optional[int] = None) -> np.ndarray:
        """Energy gradient, shape ``(n_atoms, 3)``, kcal/mol/Å (see :meth:`energy`)."""
        _, gradient = self._energy(model, positions, True, cutoff, rf_dielectric, dispersion_correction,
                                   ewald_tolerance, fourier_spacing, pme_order, threads)
        return gradient

    def forces(self, **kwargs: Any) -> np.ndarray:
        """Forces (minus the gradient), kcal/mol/Å; arguments of :meth:`gradient`."""
        return -self.gradient(**kwargs)

    def pme_parameters(self, *, cutoff: float = 9.0, ewald_tolerance: float = 1e-5,
                       fourier_spacing: float = 1.2, pme_order: int = 4) -> Dict[str, Any]:
        """The PME settings ``energy(model="pme")`` uses for this box:
        ``alpha`` (1/Å), ``grid`` (points per axis) and ``order``."""
        alpha, grid, order = self._native.pme_parameters(cutoff, ewald_tolerance, fourier_spacing, pme_order)
        return {"alpha": alpha, "grid": tuple(grid), "order": order}

    # -- OpenMM --------------------------------------------------------------

    def to_openmm(
        self,
        *,
        nonbonded_method: Any = None,
        cutoff: float = 9.0,
        constraints: Any = "h-bonds",
        rigid_water: bool = True,
        water: str = "amber",
        **create_system: Any,
    ) -> OpenMMSystem:
        """Build an OpenMM ``System`` from the Amber files of this system.

        OpenMM is imported here, so GlySys does not depend on it. The prmtop is
        written to a temporary file (OpenMM's reader wants a path) and removed.

        Args:
            nonbonded_method: ``"pme"`` (default for a periodic system),
                ``"rf"`` (OpenMM ``CutoffPeriodic`` set up as GlySys's own
                reaction field: dielectric 78.5, no switching and no
                dispersion correction), ``"no-cutoff"`` (default for a dry
                system), or an ``openmm.app`` method object.
            cutoff: nonbonded cutoff (Å) for the periodic methods.
            constraints: ``"h-bonds"``, ``"all-bonds"``, ``"h-angles"``,
                ``None``, or an ``openmm.app`` constraint object.
            rigid_water: keep TIP3P waters rigid.
            water: ``"amber"`` (default) keeps TIP3P as the prmtop has it, as
                tleap writes it: O-H and H-H bonds, no H-O-H angle, so a
                rigid water's H-H distance is tleap's 1.5136 Å and a flexible
                one has an H-H spring. ``"glysys"`` gives it GlySys' own
                terms instead: the H-O-H angle (100 kcal/mol/rad², 104.52°),
                no H-H spring, and for a rigid water the H-H distance of
                GlySys' SETTLE (1.51390 Å); use it to compare energies or
                dynamics with GlySys.
            **create_system: passed on to ``AmberPrmtopFile.createSystem``
                (e.g. ``hydrogenMass=``, ``implicitSolvent=``).

        Returns:
            :class:`OpenMMSystem` ``(system, topology, positions, prmtop)``.
        """
        try:
            import openmm
            from openmm import app, unit
        except ImportError as error:  # pragma: no cover
            raise ImportError("System.to_openmm() needs OpenMM: pip install openmm") from error

        methods = {"pme": app.PME, "rf": app.CutoffPeriodic, "cutoff-periodic": app.CutoffPeriodic,
                   "no-cutoff": app.NoCutoff, "cutoff-non-periodic": app.CutoffNonPeriodic,
                   "ewald": app.Ewald}
        if nonbonded_method is None:
            nonbonded_method = "pme" if self.is_periodic else "no-cutoff"
        reaction_field = isinstance(nonbonded_method, str) and nonbonded_method.lower() == "rf"
        if isinstance(nonbonded_method, str):
            key = nonbonded_method.lower().replace("_", "-")
            if key not in methods:
                raise InvalidOptionError(f"unknown nonbonded_method {nonbonded_method!r}", kind="invalid_option")
            nonbonded_method = methods[key]
        constraint_names = {"h-bonds": app.HBonds, "hbonds": app.HBonds, "all-bonds": app.AllBonds,
                            "h-angles": app.HAngles, "none": None}
        if isinstance(constraints, str):
            key = constraints.lower().replace("_", "-")
            if key not in constraint_names:
                raise InvalidOptionError(f"unknown constraints {constraints!r}", kind="invalid_option")
            constraints = constraint_names[key]
        kwargs = {"nonbondedMethod": nonbonded_method, "constraints": constraints, "rigidWater": rigid_water}
        if nonbonded_method not in (app.NoCutoff,):
            kwargs["nonbondedCutoff"] = cutoff * 0.1 * unit.nanometer
        kwargs.update(create_system)
        with tempfile.TemporaryDirectory(prefix="glysys-") as folder:
            path = Path(folder, "system.prmtop")
            path.write_text(self._native.prmtop())
            prmtop = app.AmberPrmtopFile(str(path))
        system = prmtop.createSystem(**kwargs)
        if water == "glysys":
            _glysys_water(system, prmtop.topology, rigid_water)
        elif water != "amber":
            raise InvalidOptionError("water is 'amber' or 'glysys'", kind="invalid_option")
        if reaction_field:
            for force in system.getForces():
                if isinstance(force, openmm.NonbondedForce):
                    force.setReactionFieldDielectric(78.5)
                    force.setUseSwitchingFunction(False)
                    force.setUseDispersionCorrection(False)
        topology = prmtop.topology
        if self.is_periodic:
            a, b, c = (edge * 0.1 for edge in self._native.box_angstrom)
            vectors = (openmm.Vec3(a, 0, 0), openmm.Vec3(0, b, 0), openmm.Vec3(0, 0, c)) * unit.nanometer
            topology.setPeriodicBoxVectors(vectors)
            system.setDefaultPeriodicBoxVectors(*vectors)
        positions = unit.Quantity([openmm.Vec3(*row) for row in (self.positions * 0.1).tolist()], unit.nanometer)
        return OpenMMSystem(system=system, topology=topology, positions=positions, prmtop=prmtop)
