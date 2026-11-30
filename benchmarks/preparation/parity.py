#!/usr/bin/env python3
"""Parameter parity of GlySys prmtops with tleap prmtops of the same structure.

    parity.py build   --spec systems.json --out DIR --glysys BIN --amberhome ENV --ccd-cache CCD [--only NAME ...]
    parity.py compare --spec systems.json --out DIR [--report parity]

`build` prepares every system twice:

* GlySys: `glysysbuilder prepare INPUT --no-water` (`--fix` for raw PDB
  entries) gives `glysys/system.prmtop` and `system.inpcrd`;
* tleap (AmberTools): GlySys's own `system.pdb` (Amber/GLYCAM residue and
  atom names, every hydrogen; for the GlycoShape glycans the same names as
  the input except where GlySys's reading of the coordinates renamed a
  residue, which is recorded) is loaded
  with `leaprc.protein.ff14SB`, `leaprc.DNA.OL15`, `leaprc.RNA.OL3`,
  `leaprc.GLYCAM_06j-1` and `leaprc.water.tip3p` (+ `frcmod.ions234lm_126_tip3p`).
  As the GLYCAM documentation prescribes for PDB input, every non-polymer
  residue ends with TER and each inter-residue covalent bond that tleap does not
  make by itself (glycosidic, glycan-protein, disulfide) is given as a `bond`
  command, found from the coordinates alone (heavy atoms within 1.25 x the sum
  of covalent radii, S-S within 2.5 A). Residues GLYCAM06j-1 lacks are taken
  from the same GLYCAM-Web library GlySys embeds (loaded with `loadoff`), and
  GLYCAM's charge correction of the oxygen an O-substituent replaces (+0.031
  SO3, -0.039 MEX, +0.008 ACX), which the GLYCAM documentation tells tleap
  users to apply by hand, is applied with `set ... charge`.

`compare` evaluates both prmtops in OpenMM (NoCutoff, no constraints) at the
same coordinates (GlySys's inpcrd mapped onto tleap's atoms by residue index
and atom name) and compares, term by term: bond, angle, torsion (proper and
improper), 1-4 electrostatics and Lennard-Jones, non-bonded electrostatics and
Lennard-Jones; and per atom: charge, Amber atom type, LJ radius and depth; and
the counts and parameters of every bonded term.
"""
import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

AMINO = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
            "HID HIE HIP CYX CYM ASH GLH LYN NLN OLS OLT OLP HYP".split())
NUCLEIC = set("DA DC DG DT A C G U DA5 DC5 DG5 DT5 DA3 DC3 DG3 DT3 DAN DCN DGN DTN "
              "A5 C5 G5 U5 A3 C3 G3 U3 AN CN GN UN RA RC RG RU".split())
RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07, "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39}
SUBSTITUENT_CORRECTION = {"SO3": 0.031, "MEX": -0.039, "ACX": 0.008}
LEAPRC = ["leaprc.protein.ff14SB", "leaprc.DNA.OL15", "leaprc.RNA.OL3", "leaprc.GLYCAM_06j-1", "leaprc.water.tip3p"]


def read_pdb(path):
    """Residues in file order: dict(chain, number, icode, name, atoms=[(name, element, xyz, record)])."""
    residues, current, key = [], None, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            name = line[12:16].strip()
            resname = line[17:21].strip()
            this = (line[21], line[22:26].strip(), line[26].strip(), resname)
            if this != key:
                current = {"chain": line[21], "number": line[22:26].strip(), "icode": line[26].strip(),
                           "name": resname, "atoms": [], "ter_after": False}
                residues.append(current)
                key = this
            element = (line[76:78].strip() if len(line) >= 78 else "") or name.lstrip("0123456789")[:1]
            current["atoms"].append((name, element.upper(), (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                                     line[:6]))
        elif line.startswith("TER") and residues:
            residues[-1]["ter_after"] = True
            key = None
        elif line.startswith("ENDMDL"):
            break
    return residues


def polymer_kind(name):
    if name in AMINO or (len(name) == 4 and name[0] in "NC" and name[1:] in AMINO):
        return "protein"
    if name in NUCLEIC:
        return "nucleic"
    return None


def atom_index(residues):
    flat = []
    for r, residue in enumerate(residues):
        for name, element, xyz, _ in residue["atoms"]:
            flat.append((r, name, element, xyz))
    return flat


def sequential_bond(a, b):
    """The backbone bond tleap makes between consecutive polymer residues."""
    ka, kb = polymer_kind(a["name"]), polymer_kind(b["name"])
    if ka is None or ka != kb or a["chain"] != b["chain"]:
        return None
    pair = ("C", "N") if ka == "protein" else ("O3'", "P")
    pa = next((xyz for n, _, xyz, _ in a["atoms"] if n == pair[0]), None)
    pb = next((xyz for n, _, xyz, _ in b["atoms"] if n == pair[1]), None)
    if pa is None or pb is None:
        return None
    return math.dist(pa, pb)


def inter_residue_bonds(residues):
    """Covalent bonds between residues, from the coordinates (heavy atoms only)."""
    # Metal coordination is not a covalent bond (GlySys and Amber model metal ions as non-bonded).
    heavy = [(r, n, e, xyz) for r, n, e, xyz in atom_index(residues) if e not in ("H", "D") and e in RADII]
    grid = defaultdict(list)
    for i, (_, _, _, xyz) in enumerate(heavy):
        grid[tuple(int(math.floor(c / 2.6)) for c in xyz)].append(i)
    bonds = []
    for i, (ri, ni, ei, xi) in enumerate(heavy):
        cell = tuple(int(math.floor(c / 2.6)) for c in xi)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()):
                        rj, nj, ej, xj = heavy[j]
                        if j <= i or rj == ri:
                            continue
                        d = math.dist(xi, xj)
                        limit = 2.5 if (ei == "S" and ej == "S") else 1.25 * (RADII.get(ei, 0.8) + RADII.get(ej, 0.8))
                        if ({ni, nj} & {"C1", "C2"}) and {ei, ej} in ({"C", "O"}, {"C", "N"}) and \
                                (polymer_kind(residues[ri]["name"]) is None or polymer_kind(residues[rj]["name"]) is None):
                            limit = max(limit, 2.2)  # deposited glycosidic / N-glycosidic bonds can be stretched
                        if d < limit:
                            bonds.append((ri, ni, rj, nj, round(d, 3)))
    return bonds


def write_tleap_input(residues, directory, extra_libs):
    """tleap.pdb (TER-separated) and leap.in; returns notes."""
    notes = {"ter_breaks": 0, "bond_commands": 0, "charge_corrections": []}
    n = len(residues)
    # Decide TER: chain change, non-polymer residue, or a polymer break.
    for i, residue in enumerate(residues):
        if i == n - 1:
            residue["ter_after"] = True
            continue
        nxt = residues[i + 1]
        if polymer_kind(residue["name"]) is None or polymer_kind(nxt["name"]) is None or residue["chain"] != nxt["chain"]:
            residue["ter_after"] = True
        else:
            d = sequential_bond(residue, nxt)
            if d is None or d > 2.0:
                residue["ter_after"] = True
                notes["ter_breaks"] += 1
            else:
                residue["ter_after"] = False
    lines, serial = [], 1
    for r, residue in enumerate(residues):
        for name, element, xyz, record in residue["atoms"]:
            padded = name if len(name) == 4 else f" {name:<3}"
            lines.append(f"{'ATOM  '}{serial % 100000:5d} {padded:4} {residue['name']:>3}{residue['name'][3:]:1}"
                         f"{residue['chain']:1}{(r + 1) % 10000:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00"
                         f"          {element:>2}")
            serial += 1
        if residue["ter_after"]:
            lines.append("TER")
    lines.append("END")
    (directory / "tleap.pdb").write_text("\n".join(lines) + "\n")
    commands = [f"source {rc}" for rc in LEAPRC]
    commands.append("loadamberparams frcmod.ions234lm_126_tip3p")
    for kind, lib in extra_libs:
        commands.append(f"loadamberprep {lib}" if kind == "prep" else f"loadoff {lib}")
    commands.append("m = loadpdb tleap.pdb")
    for ri, ni, rj, nj, d in inter_residue_bonds(residues):
        a, b = residues[ri], residues[rj]
        if abs(ri - rj) == 1 and not residues[min(ri, rj)]["ter_after"]:
            continue  # tleap joins consecutive polymer residues itself
        if polymer_kind(a["name"]) and polymer_kind(b["name"]) and not (ni == "SG" and nj == "SG"):
            notes.setdefault("polymer_contacts_not_bonded", []).append(f"{ri + 1}.{ni}-{rj + 1}.{nj} {d}")
            continue  # only glycosidic, glycan-protein and disulfide bonds are given; a close polymer contact is a clash
        commands.append(f"bond m.{ri + 1}.{ni} m.{rj + 1}.{nj}")
        notes["bond_commands"] += 1
    # GLYCAM's charge correction on the oxygen an O-substituent replaces the hydrogen of.
    for ri, ni, rj, nj, d in inter_residue_bonds(residues):
        for (sub_r, sub_atom), (host_r, host_atom) in (((ri, ni), (rj, nj)), ((rj, nj), (ri, ni))):
            sub = residues[sub_r]["name"]
            if sub in SUBSTITUENT_CORRECTION and host_atom.startswith("O"):
                notes["charge_corrections"].append((host_r + 1, host_atom, sub, SUBSTITUENT_CORRECTION[sub]))
    for host_r, host_atom, sub, delta in notes["charge_corrections"]:
        commands.append(f"set m.{host_r}.{host_atom} charge (CHARGE_{host_r}_{host_atom} + {delta})")
    commands.append("check m")
    commands.append("charge m")
    commands.append("saveamberparm m tleap.prmtop tleap.inpcrd")
    commands.append("quit")
    return commands, notes


def run(command, cwd, env=None, timeout=3600):
    started = time.time()
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
        return done.returncode, done.stdout, done.stderr, round(time.time() - started, 3)
    except subprocess.TimeoutExpired:
        return None, "", "timeout", round(time.time() - started, 3)


def tleap_charges(amberhome, directory, commands, notes):
    """`set ... charge` takes an absolute value: read the template charge with `desc` first."""
    if not notes["charge_corrections"]:
        return commands
    probe = [c for c in commands if not c.startswith(("set ", "check", "charge", "saveamberparm", "quit"))]
    for host_r, host_atom, _, _ in notes["charge_corrections"]:
        probe.append(f"desc m.{host_r}.{host_atom}")
    probe.append("quit")
    (directory / "probe.in").write_text("\n".join(probe) + "\n")
    _, out, _, _ = run([f"{amberhome}/bin/tleap", "-f", "probe.in"], directory, dict(os.environ, AMBERHOME=amberhome))
    values = [float(line.split("Charge:")[1].split()[0]) for line in out.splitlines() if "Charge:" in line]
    if len(values) != len(notes["charge_corrections"]):
        raise RuntimeError(f"could not read {len(notes['charge_corrections'])} template charges from tleap")
    kept = [c for c in commands if not (c.startswith("set m.") and "CHARGE_" in c)]
    at = kept.index("check m")
    for (host_r, host_atom, _, delta), base in zip(notes["charge_corrections"], values):
        kept.insert(at, f"set m.{host_r}.{host_atom} charge {base + delta:.6f}")
        at += 1
    return kept


def build(args):
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    for system in spec["systems"]:
        if args.only and system["name"] not in args.only:
            continue
        directory = out / system["name"]
        if (directory / "build.json").exists() and not args.force:
            continue
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        record = {"name": system["name"], "kind": system["kind"], "source": system["source"]}
        source = Path(system["source"])
        if not source.exists() and system.get("pdb_id"):
            source.parent.mkdir(parents=True, exist_ok=True)
            import urllib.request
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{system['pdb_id']}.pdb.gz", timeout=300) as response:
                source.write_bytes(response.read())
        if source.suffix == ".gz":
            import gzip
            (directory / "input.pdb").write_bytes(gzip.decompress(source.read_bytes()))
        else:
            shutil.copy(source, directory / "input.pdb")
        glysys = [args.glysys, "prepare", "input.pdb", "--no-water", "-o", "glysys",
                  "--ccd-cache", args.ccd_cache, "--offline"] + (["--fix"] if system.get("fix") else [])
        code, out_text, err, seconds = run(glysys, directory)
        record["glysys"] = {"command": " ".join(["glysysbuilder"] + glysys[1:]), "exit": code, "seconds": seconds,
                            "error": err.strip().splitlines()[-1] if code != 0 and err.strip() else None}
        if code != 0:
            (directory / "build.json").write_text(json.dumps(record, indent=1))
            print(f"{system['name']}: GlySys failed: {record['glysys']['error']}")
            continue
        # tleap reads GlySys's output naming for every system, so both programs describe the same chemistry;
        # where GlySys renamed a GLYCAM-named input residue (its coordinates say otherwise) it is recorded.
        leap_source = directory / "glysys/system.pdb"
        residues = read_pdb(leap_source)
        if system["kind"] == "glycan":
            manifest = json.loads((directory / "glysys" / "manifest.json").read_text())
            renamed = []
            for warning in manifest.get("warnings", []):
                m = re.match(r"^(\S*)/(\S+)/(-?\d+)\S*\s*: read from its atoms as GLYCAM (\S+)", warning.get("message") or "")
                if warning.get("code") == "glycan_name_normalized" and m and m.group(2) != m.group(4):
                    renamed.append(f"{m.group(2)}{m.group(3)}->{m.group(4)}")
            record["glysys_renamed_input_residues"] = renamed
        names = {r["name"] for r in residues}
        libs = []
        unknown = names - gmml_residues(args.amberhome)
        data = Path(args.glysys_data)
        # Residues GLYCAM06j-1 lacks: GLYCAM-Web's library (GLYCAM_06k_gmml2) and GAG residues
        # (GLYCAM_06j-1_GAGS.prep, GLYCAM_06k_GAGS.lib), loaded from the copies GlySys embeds.
        # Same precedence as GlySys (src/forcefield/templates.rs): GLYCAM06j-1, then GAG residues 06j-1 lacks
        # (GAGS OFF library; 06j-1 is reloaded so it keeps its own names), then GLYCAM-Web's library on top.
        gags, web = data / "lib" / "GLYCAM_06k_GAGS.lib", data / "lib" / "GLYCAM_06k_gmml2_additions.lib"
        if unknown and gags.exists() and unknown & library_names(gags, "off"):
            libs += [("off", str(gags)), ("prep", str(Path(args.amberhome) / "dat/leap/prep/GLYCAM_06j-1.prep"))]
        if unknown and web.exists() and unknown & library_names(web, "off"):
            libs.append(("off", str(web)))
        commands, notes = write_tleap_input(residues, directory, libs)
        commands = tleap_charges(args.amberhome, directory, commands, notes)
        (directory / "leap.in").write_text("\n".join(commands) + "\n")
        env = dict(os.environ, AMBERHOME=args.amberhome)
        code, out_text, err, seconds = run([f"{args.amberhome}/bin/tleap", "-f", "leap.in"], directory, env)
        (directory / "tleap.log").write_text(out_text + err)
        ok = code == 0 and (directory / "tleap.prmtop").exists() and (directory / "tleap.prmtop").stat().st_size > 0
        record["tleap"] = {"command": "tleap -f leap.in", "exit": code, "seconds": seconds, "ok": ok,
                           "extra_libraries": libs, **{k: v for k, v in notes.items()},
                           "warnings": [l.strip() for l in out_text.splitlines() if l.strip().startswith(("WARNING", "Warning", "Error", "ERROR", "FATAL"))][:40]}
        (directory / "build.json").write_text(json.dumps(record, indent=1))
        print(f"{system['name']}: GlySys ok, tleap {'ok' if ok else 'FAILED'}")


def library_names(path, kind):
    names = set()
    for line in Path(path).read_text().splitlines():
        if kind == "off" and line.startswith("!entry.") and ".unit.atoms " in line:
            names.add(line.split(".")[1])
        parts = line.split()
        if kind == "prep" and len(parts) == 3 and parts[1] == "INT" and parts[2] in ("0", "1"):
            names.add(parts[0])
    return names


def gmml_residues(amberhome):
    """Residue names the leaprc files used define (OFF library entries and GLYCAM06j-1 PREP residues)."""
    names = set()
    leap = Path(amberhome) / "dat" / "leap"
    for lib in ["amino12.lib", "aminoct12.lib", "aminont12.lib", "DNA.OL15.lib", "RNA.lib", "atomic_ions.lib",
                "GLYCAM_amino_06j_12SB.lib", "GLYCAM_aminoct_06j_12SB.lib", "GLYCAM_aminont_06j_12SB.lib"]:
        path = leap / "lib" / lib
        if path.exists():
            for line in path.read_text().splitlines():
                if line.startswith("!entry.") and ".unit.atoms " in line:
                    names.add(line.split(".")[1])
    for line in (leap / "prep" / "GLYCAM_06j-1.prep").read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "INT" and parts[2] in ("0", "1"):
            names.add(parts[0])
    return names


# ---------------------------------------------------------------- compare

def openmm_terms(prmtop_path, positions):
    import openmm
    from openmm import app, unit
    prmtop = app.AmberPrmtopFile(str(prmtop_path))
    system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False,
                                 removeCMMotion=False)
    for index, force in enumerate(system.getForces()):
        force.setForceGroup(index)

    def energy(sys_, groups=None):
        integrator = openmm.VerletIntegrator(1.0)
        platform = openmm.Platform.getPlatformByName("Reference")
        context = openmm.Context(sys_, integrator, platform)
        context.setPositions(positions)
        out = {}
        for index, force in enumerate(sys_.getForces()):
            state = context.getState(getEnergy=True, groups={index})
            out[type(force).__name__] = out.get(type(force).__name__, 0.0) + state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        return out

    import copy
    base = energy(system)
    terms = {"bond": base.get("HarmonicBondForce", 0.0), "angle": base.get("HarmonicAngleForce", 0.0),
             "torsion": base.get("PeriodicTorsionForce", 0.0), "nonbonded_total": base.get("NonbondedForce", 0.0)}
    nb_index = next(i for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce))

    def variant(charge_on, lj_on, pairs_on, exceptions_on):
        s = copy.deepcopy(system)
        f = s.getForce(nb_index)
        for i in range(f.getNumParticles()):
            q, sig, eps = f.getParticleParameters(i)
            f.setParticleParameters(i, q if (charge_on and pairs_on) else 0.0, sig, eps if (lj_on and pairs_on) else 0.0)
        for i in range(f.getNumExceptions()):
            a, b, qq, sig, eps = f.getExceptionParameters(i)
            f.setExceptionParameters(i, a, b, qq if (charge_on and exceptions_on) else 0.0, sig,
                                     eps if (lj_on and exceptions_on) else 0.0)
        return energy(s)["NonbondedForce"]

    terms["elec_14"] = variant(True, False, False, True)
    terms["lj_14"] = variant(False, True, False, True)
    terms["elec_nonbonded"] = variant(True, False, True, False)
    terms["lj_nonbonded"] = variant(False, True, True, False)
    nb = system.getForce(nb_index)
    exceptions = [nb.getExceptionParameters(i) for i in range(nb.getNumExceptions())]
    counts = {
        "atoms": system.getNumParticles(),
        "bonds": sum(f.getNumBonds() for f in system.getForces() if isinstance(f, openmm.HarmonicBondForce)),
        "angles": sum(f.getNumAngles() for f in system.getForces() if isinstance(f, openmm.HarmonicAngleForce)),
        "torsion_terms": sum(f.getNumTorsions() for f in system.getForces() if isinstance(f, openmm.PeriodicTorsionForce)),
        "exceptions": len(exceptions),
        "pairs_14": sum(1 for e in exceptions if e[2].value_in_unit(unit.elementary_charge ** 2) != 0 or e[4].value_in_unit(unit.kilojoule_per_mole) != 0),
    }
    terms["total"] = sum(terms[k] for k in ("bond", "angle", "torsion", "nonbonded_total"))
    return terms, counts


def parmed_parameters(path):
    """Per-atom and bonded parameters keyed by (residue index, atom name), full precision."""
    import parmed
    structure = parmed.load_file(str(path))
    atoms = [(a.residue.idx, a.name) for a in structure.atoms]
    per_atom = [{"charge": a.charge, "type": a.type, "rmin": a.rmin, "epsilon": a.epsilon} for a in structure.atoms]
    residues = [r.name for r in structure.residues]

    def ref(atom):
        return (atom.residue.idx, atom.name)

    bonds = {tuple(sorted((ref(b.atom1), ref(b.atom2)))): (b.type.k, b.type.req) for b in structure.bonds}
    angles = {}
    for x in structure.angles:
        names = (ref(x.atom1), ref(x.atom2), ref(x.atom3))
        angles[names if names[0] <= names[2] else names[::-1]] = (x.type.k, x.type.theteq)
    propers, impropers = defaultdict(list), {}
    duplicates = Counter()
    seen_bonds, seen_angles, seen_impropers = Counter(), Counter(), Counter()
    for b in structure.bonds:
        seen_bonds[tuple(sorted((ref(b.atom1), ref(b.atom2))))] += 1
    for x in structure.angles:
        names = (ref(x.atom1), ref(x.atom2), ref(x.atom3))
        seen_angles[names if names[0] <= names[2] else names[::-1]] += 1
    for d in structure.dihedrals:
        if d.improper:
            names = (ref(d.atom1), ref(d.atom2), ref(d.atom3), ref(d.atom4))
            seen_impropers[(names[2], tuple(sorted((names[0], names[1], names[3]))))] += 1
    duplicates["bonds"] = sum(n - 1 for n in seen_bonds.values())
    duplicates["angles"] = sum(n - 1 for n in seen_angles.values())
    duplicates["impropers"] = sum(n - 1 for n in seen_impropers.values())
    duplicate_examples = [f"{residues[k[0][0]]}:{k[0][1]} x{n}" for k, n in seen_impropers.items() if n > 1][:5]
    for d in structure.dihedrals:
        names = (ref(d.atom1), ref(d.atom2), ref(d.atom3), ref(d.atom4))
        term = (d.type.phi_k, d.type.per, d.type.phase)
        if d.improper:
            # Amber impropers: the third atom is the centre; the order of the
            # outer atoms changes the angle measured, so it is kept.
            impropers[(names[2], tuple(sorted((names[0], names[1], names[3]))))] = (names, term)
        else:
            if names[0] > names[3]:
                names = names[::-1]
            if d.type.phi_k != 0.0:
                propers[names].append(term + (d.type.scee, d.type.scnb))
    propers = {k: sorted(v) for k, v in propers.items()}
    dihedral_list = [((d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx), d.type.phi_k, d.type.per, d.type.phase, d.improper)
                     for d in structure.dihedrals]
    return {"atoms": atoms, "per_atom": per_atom, "residues": residues, "bonds": bonds, "angles": angles,
            "propers": propers, "impropers": impropers, "dihedral_list": dihedral_list,
            "duplicates": dict(duplicates), "duplicate_examples": duplicate_examples}


def torsion_energies(dihedral_list, xyz):
    """Proper and improper torsion energy (kcal/mol), Amber form k(1 + cos(n phi - phase))."""
    import numpy as np
    out = {"proper": 0.0, "improper": 0.0}
    for (a, b, c, d), k, n, phase, improper in dihedral_list:
        b0, b1, b2 = xyz[a] - xyz[b], xyz[c] - xyz[b], xyz[d] - xyz[c]
        b1n = b1 / np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1n) * b1n
        w = b2 - np.dot(b2, b1n) * b1n
        x = np.dot(v, w)
        y = np.dot(np.cross(b1n, v), w)
        phi = math.atan2(y, x)
        out["improper" if improper else "proper"] += k * (1.0 + math.cos(n * phi - math.radians(phase)))
    return out


def parameter_differences(g, t, tolerances):
    """Compare two {key: parameter tuple} maps term by term."""
    keys_g, keys_t = set(g), set(t)
    common = keys_g & keys_t
    worst = [0.0] * len(tolerances)
    differ = []
    for key in common:
        a, b = g[key], t[key]
        if isinstance(a, list):
            if len(a) != len(b) or any(x[1] != y[1] for x, y in zip(a, b)):
                differ.append(key)
                continue
            deltas = [max(abs(x[i] - y[i]) for x, y in zip(a, b)) if a else 0.0 for i in (0, 2, 3, 4)]
        else:
            deltas = [abs(x - y) for x, y in zip(a, b)]
        worst = [max(w, d) for w, d in zip(worst, deltas)]
        if any(d > tol for d, tol in zip(deltas, tolerances)):
            differ.append(key)
    return {"glysys": len(keys_g), "tleap": len(keys_t), "only_glysys": len(keys_g - keys_t),
            "only_tleap": len(keys_t - keys_g), "parameters_differ": len(differ), "max_abs_diff": worst,
            "examples": [str((k, g[k], t[k])) for k in differ[:4]] +
                        [str(("only_glysys", k, g[k])) for k in sorted(keys_g - keys_t)[:3]] +
                        [str(("only_tleap", k, t[k])) for k in sorted(keys_t - keys_g)[:3]]}


def read_inpcrd(path):
    from openmm import app
    return app.AmberInpcrdFile(str(path)).getPositions(asNumpy=True)


def compare_system(directory):
    import numpy as np
    from openmm import unit
    g = parmed_parameters(directory / "glysys" / "system.prmtop")
    t = parmed_parameters(directory / "tleap.prmtop")
    result = {"residues_equal": g["residues"] == t["residues"], "atoms": [len(g["atoms"]), len(t["atoms"])]}
    if not result["residues_equal"]:
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(g["residues"], t["residues"])) if a != b][:10]
        result["residue_differences"] = diff + ([("count", len(g["residues"]), len(t["residues"]))]
                                                if len(g["residues"]) != len(t["residues"]) else [])
    g_index = {k: i for i, k in enumerate(g["atoms"])}
    t_index = {k: i for i, k in enumerate(t["atoms"])}
    only_g = sorted(set(g_index) - set(t_index))
    only_t = sorted(set(t_index) - set(g_index))
    result["atoms_only_glysys"] = [f"{r}:{n}" for r, n in only_g[:20]]
    result["atoms_only_tleap"] = [f"{r}:{n}" for r, n in only_t[:20]]
    result["n_atoms_only_glysys"], result["n_atoms_only_tleap"] = len(only_g), len(only_t)
    common = [k for k in t["atoms"] if k in g_index]
    if only_g or only_t:
        result["comparable"] = False
        return result
    result["comparable"] = True
    # per-atom parameters
    dq = [abs(g["per_atom"][g_index[k]]["charge"] - t["per_atom"][t_index[k]]["charge"]) for k in common]
    types_diff = [(f"{k[0]}:{k[1]}", g["per_atom"][g_index[k]]["type"], t["per_atom"][t_index[k]]["type"])
                  for k in common if g["per_atom"][g_index[k]]["type"] != t["per_atom"][t_index[k]]["type"]]
    drmin = [abs(g["per_atom"][g_index[k]]["rmin"] - t["per_atom"][t_index[k]]["rmin"]) for k in common]
    deps = [abs(g["per_atom"][g_index[k]]["epsilon"] - t["per_atom"][t_index[k]]["epsilon"]) for k in common]
    result["charge_max_abs_diff"] = max(dq)
    result["charge_rms_diff"] = math.sqrt(sum(x * x for x in dq) / len(dq))
    result["charge_atoms_diff_gt_1e-4"] = sum(1 for x in dq if x > 1e-4)
    worst = sorted(((x, k) for x, k in zip(dq, common)), reverse=True)[:5]
    result["charge_worst"] = [(f"{k[0]}:{t['residues'][k[0]]}:{k[1]}", round(g['per_atom'][g_index[k]]['charge'], 5),
                               round(t['per_atom'][t_index[k]]['charge'], 5)) for x, k in worst if x > 1e-4]
    result["total_charge"] = [sum(a["charge"] for a in g["per_atom"]), sum(a["charge"] for a in t["per_atom"])]
    result["atom_types_differ"] = len(types_diff)
    result["atom_type_examples"] = types_diff[:10]
    result["lj_rmin_max_abs_diff"] = max(drmin)
    result["lj_epsilon_max_abs_diff"] = max(deps)
    # bonded terms: same atoms, same parameters (tolerances: k 1e-4, equilibrium 1e-4 A / 1e-3 deg, phase 1e-3 deg)
    result["bonds"] = parameter_differences(g["bonds"], t["bonds"], [1e-4, 1e-4])
    result["angles"] = parameter_differences(g["angles"], t["angles"], [1e-4, 1e-3])
    result["propers"] = parameter_differences(g["propers"], t["propers"], [1e-4, 1e-3, 1e-4, 1e-4])
    result["impropers"] = parameter_differences({k: v[1] for k, v in g["impropers"].items()},
                                                {k: v[1] for k, v in t["impropers"].items()}, [1e-4, 0, 1e-3])
    order_differs = [k for k in set(g["impropers"]) & set(t["impropers"]) if g["impropers"][k][0] != t["impropers"][k][0]]
    result["impropers"]["atom_order_differs"] = len(order_differs)
    result["duplicate_terms"] = {"glysys": g["duplicates"], "tleap": t["duplicates"],
                                 "glysys_examples": g["duplicate_examples"], "tleap_examples": t["duplicate_examples"]}
    result["impropers"]["order_examples"] = [
        f"{t['residues'][k[0][0]]} GlySys {'-'.join(n for _, n in g['impropers'][k][0])} tleap {'-'.join(n for _, n in t['impropers'][k][0])}"
        for k in order_differs[:5]]
    # energies at the same coordinates (GlySys inpcrd, mapped onto tleap's atom order)
    gpos = read_inpcrd(directory / "glysys" / "system.inpcrd")
    order = [g_index[k] for k in t["atoms"]]
    tpos = gpos[order]
    eg, cg = openmm_terms(directory / "glysys" / "system.prmtop", gpos)
    et, ct = openmm_terms(directory / "tleap.prmtop", tpos)
    import numpy as np
    from openmm import unit as u
    gx = np.asarray(gpos.value_in_unit(u.angstrom))
    tx = np.asarray(tpos.value_in_unit(u.angstrom))
    for energies, params, xyz in ((eg, g, gx), (et, t, tx)):
        split = torsion_energies(params["dihedral_list"], xyz)
        energies["torsion_proper"], energies["torsion_improper"] = split["proper"], split["improper"]
        energies["torsion_split_check"] = split["proper"] + split["improper"] - energies["torsion"]
    result["energy_glysys"], result["energy_tleap"] = eg, et
    result["energy_abs_diff"] = {k: abs(eg[k] - et[k]) for k in eg}
    result["counts_glysys"], result["counts_tleap"] = cg, ct
    return result


def compare(args):
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    rows = []
    for system in spec["systems"]:
        directory = out / system["name"]
        build_path = directory / "build.json"
        if not build_path.exists():
            continue
        record = json.loads(build_path.read_text())
        row = {"name": system["name"], "kind": system["kind"], "build": record}
        if record["glysys"]["exit"] != 0:
            row["status"] = "glysys_failed"
        elif not record.get("tleap", {}).get("ok"):
            row["status"] = "tleap_failed"
        else:
            try:
                cached = directory / "comparison.json"
                if cached.exists() and cached.stat().st_mtime > build_path.stat().st_mtime:
                    row["comparison"] = json.loads(cached.read_text())
                else:
                    row["comparison"] = compare_system(directory)
                    cached.write_text(json.dumps(row["comparison"], default=str))
                row["status"] = "compared" if row["comparison"]["comparable"] else "not_comparable"
            except Exception as error:  # record and continue
                row["status"] = "compare_error"
                row["error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        print(system["name"], row["status"], flush=True)
    Path(args.report + ".json").write_text(json.dumps(rows, indent=1, default=str))
    Path(args.report + ".md").write_text(summary(rows))
    print(f"wrote {args.report}.json/.md")


def summary(rows):
    lines = ["# GlySys vs tleap parameter parity", ""]
    status = Counter(r["status"] for r in rows)
    lines.append(f"Systems: {len(rows)}; " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())))
    lines.append("")
    compared = [r for r in rows if r["status"] == "compared"]
    if compared:
        terms = ["bond", "angle", "torsion", "torsion_proper", "torsion_improper", "elec_14", "lj_14", "elec_nonbonded", "lj_nonbonded", "total"]
        lines.append("| term | median abs diff (kcal/mol) | max abs diff | max relative diff | systems > 1e-6 |")
        lines.append("|---|---|---|---|---|")
        for term in terms:
            diffs = [r["comparison"]["energy_abs_diff"][term] for r in compared]
            rel = [r["comparison"]["energy_abs_diff"][term] / max(abs(r["comparison"]["energy_tleap"][term]), 1e-12) for r in compared]
            lines.append(f"| {term} | {statistics.median(diffs):.3g} | {max(diffs):.3g} | {max(rel):.3g} | {sum(1 for d in diffs if d > 1e-6)} |")
        lines.append("")
        dq = [r["comparison"]["charge_max_abs_diff"] for r in compared]
        lines.append(f"Per-atom charge, max |dq| over systems: median {statistics.median(dq):.3g}, max {max(dq):.3g} e; "
                     f"systems with any |dq| > 1e-4: {sum(1 for x in dq if x > 1e-4)}")
        lines.append(f"Atom types differing: {sum(r['comparison']['atom_types_differ'] for r in compared)} atoms in "
                     f"{sum(1 for r in compared if r['comparison']['atom_types_differ'])} systems")
        for term in ("bonds", "angles", "propers", "impropers"):
            lines.append(f"{term}: systems with a different term set {sum(1 for r in compared if r['comparison'][term]['only_glysys'] or r['comparison'][term]['only_tleap'])}, "
                         f"with different parameters {sum(1 for r in compared if r['comparison'][term]['parameters_differ'])}; "
                         f"largest parameter difference {[max(r['comparison'][term]['max_abs_diff'][i] for r in compared) for i in range(len(compared[0]['comparison'][term]['max_abs_diff']))]}")
        lines.append(f"impropers with another outer-atom order than tleap: {sum(r['comparison']['impropers']['atom_order_differs'] for r in compared)} "
                     f"in {sum(1 for r in compared if r['comparison']['impropers']['atom_order_differs'])} systems")
        for side in ("glysys", "tleap"):
            dup = [r for r in compared if any(r["comparison"].get("duplicate_terms", {}).get(side, {}).values())]
            lines.append(f"systems where {side} writes a bond/angle/improper twice: {len(dup)} "
                         f"{[(r['name'], r['comparison']['duplicate_terms'][side], r['comparison']['duplicate_terms'][side + '_examples'][:2]) for r in dup[:8]]}")
        lines.append("")
        lines.append("| system | kind | atoms | max abs dE any term | total dE | max dq | types differ | bonded differ |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in compared:
            c = r["comparison"]
            worst = max(v for k, v in c["energy_abs_diff"].items() if k not in ("nonbonded_total", "torsion_split_check"))
            bonded = sum(c[t]["only_glysys"] + c[t]["only_tleap"] + c[t]["parameters_differ"] for t in ("bonds", "angles", "propers", "impropers"))
            lines.append(f"| {r['name']} | {r['kind']} | {c['atoms'][0]} | {worst:.3g} | {c['energy_abs_diff']['total']:.3g} | "
                         f"{c['charge_max_abs_diff']:.3g} | {c['atom_types_differ']} | {bonded} |")
    others = [r for r in rows if r["status"] != "compared"]
    if others:
        lines += ["", "## Not compared", ""]
        for r in others:
            reason = r.get("error") or (r["build"].get("glysys", {}).get("error")) or ""
            if r["status"] == "tleap_failed":
                reason = "; ".join(r["build"]["tleap"].get("warnings", [])[:3])
            if r["status"] == "not_comparable":
                c = r["comparison"]
                reason = f"atoms only GlySys {c['n_atoms_only_glysys']} {c['atoms_only_glysys'][:5]}, only tleap {c['n_atoms_only_tleap']} {c['atoms_only_tleap'][:5]}"
            lines.append(f"- {r['name']} ({r['kind']}): {r['status']}: {reason}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--spec", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--glysys", required=True)
    b.add_argument("--glysys-data", required=True, help="GlySys data/amber directory (GLYCAM-Web additions library)")
    b.add_argument("--amberhome", required=True)
    b.add_argument("--ccd-cache", required=True)
    b.add_argument("--only", nargs="*")
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--spec", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--report", required=True)
    args = parser.parse_args()
    {"build": build, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
