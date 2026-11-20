#!/usr/bin/env python3
"""Generic force field at scale: GlySys's Sage 2.2.1 assignment and AM1-BCC charges vs OpenFF and AmberTools.

    sage_check.py sample      --ccd-cache DIR --out sample.json [--n 1000]
    sage_check.py glysys      --sample sample.json --ccd-cache DIR --glysys BIN --out DIR [--workers 3]
    sage_check.py openff      --sample sample.json --ccd-cache DIR --out DIR          (Python with openff-toolkit, RDKit)
    sage_check.py antechamber --sample sample.json --ccd-cache DIR --amberhome ENV --out DIR [--workers 3]
    sage_check.py compare     --sample sample.json --out DIR                            (Python with ParmEd)

Sample: CCD components that are `NON-POLYMER`, released, contain only H, C,
N, O, F, P, S, Cl, Br, I, have 2+ heavy atoms, at most 120 atoms and ideal
coordinates for every atom, drawn without replacement with probability
proportional to the number of PDB entries that contain them (RCSB search
facet on nonpolymer_comp_id; Efraimidis-Spirakis keys, fixed seed).

Each molecule is the CCD definition as written (its protonation, all
hydrogens, ideal coordinates). GlySys prepares a PDB file of it (extended
five-character CCD codes, which PDB format cannot hold, under the alias LIG
with a local copy of the definition)
(`glysysbuilder prepare comp.pdb --no-water --offline`); the OpenFF Toolkit
labels the same molecule (built with RDKit from the CCD atoms, formal
charges and bond orders) with `openff-2.2.1.offxml`; antechamber computes
AM1-BCC charges at the same geometry (`antechamber -c bcc -nc Q -ek
"maxcyc=0"`, i.e. no geometry optimization, as GlySys does).

Terms are compared in Amber units (prmtop k = SMIRNOFF k / 2 for bonds and
angles; torsion k / idivf; improper k / 3 on each of the three trefoil
permutations, compared as the sum per centre).
"""
import argparse
import json
import math
import os
import random
import re
import shlex
import signal
import subprocess
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SEED = 20261119
ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "CL", "BR", "I"}
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def read_component(path):
    """Atoms and bonds of a CCD component file (standard-library parser)."""
    text = Path(path).read_text()
    single = {}
    for key in ("type", "pdbx_release_status", "pdbx_ideal_coordinates_missing_flag", "formula", "name"):
        m = re.search(rf"^_chem_comp\.{key}\s+(.+)$", text, re.M)
        if m:
            try:
                single[key] = shlex.split(m.group(1))[0]
            except (ValueError, IndexError):
                single[key] = m.group(1).strip()

    def loop(prefix):
        lines = text.splitlines()
        rows, columns, i = [], [], 0
        while i < len(lines):
            if lines[i].startswith("loop_") and i + 1 < len(lines) and lines[i + 1].startswith(prefix):
                i += 1
                while i < len(lines) and lines[i].startswith(prefix):
                    columns.append(lines[i].strip()[len(prefix):])
                    i += 1
                buffer = []
                while i < len(lines) and not lines[i].startswith(("#", "loop_", "_")):
                    buffer += shlex.split(lines[i])
                    while len(buffer) >= len(columns):
                        rows.append(dict(zip(columns, buffer[:len(columns)])))
                        buffer = buffer[len(columns):]
                    i += 1
                return rows
            i += 1
        # single-row category written as key-value pairs
        row = {}
        for line in lines:
            if line.startswith(prefix):
                key, _, value = line[len(prefix):].partition(" ")
                try:
                    row[key.strip()] = shlex.split(value)[0]
                except (ValueError, IndexError):
                    row[key.strip()] = value.strip()
        return [row] if row else []

    atoms = []
    for row in loop("_chem_comp_atom."):
        try:
            xyz = tuple(float(row[f"pdbx_model_Cartn_{c}_ideal"]) for c in "xyz")
        except (KeyError, ValueError):
            xyz = None
        atoms.append({"name": row.get("atom_id"), "element": (row.get("type_symbol") or "").upper(),
                      "charge": int(row.get("charge", "0")) if row.get("charge", "0").lstrip("-").isdigit() else 0,
                      "aromatic": row.get("pdbx_aromatic_flag") == "Y", "xyz": xyz})
    bonds = [{"a": row.get("atom_id_1"), "b": row.get("atom_id_2"), "order": row.get("value_order", "SING").upper(),
              "aromatic": row.get("pdbx_aromatic_flag") == "Y"} for row in loop("_chem_comp_bond.")]
    return {"info": single, "atoms": atoms, "bonds": bonds}


def eligible(component):
    info = component["info"]
    if (info.get("type") or "").upper() != "NON-POLYMER" or info.get("pdbx_release_status") != "REL":
        return False
    if info.get("pdbx_ideal_coordinates_missing_flag") == "Y":
        return False
    atoms = component["atoms"]
    if not atoms or len(atoms) > 120 or any(a["xyz"] is None for a in atoms):
        return False
    if any(a["element"] not in ELEMENTS for a in atoms):
        return False
    return sum(1 for a in atoms if a["element"] != "H") >= 2


def facets():
    payload = {"query": {"type": "terminal", "service": "text",
                         "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater", "value": 0}},
               "return_type": "entry",
               "request_options": {"paginate": {"start": 0, "rows": 1}, "results_content_type": ["experimental"],
                                   "facets": [{"name": "comp", "aggregation_type": "terms", "min_interval_population": 1,
                                               "attribute": "rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
                                               "max_num_intervals": 65536}]}}
    request = urllib.request.Request(SEARCH, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        data = json.loads(response.read())
    return {b["label"]: b["population"] for b in data["facets"][0]["buckets"]}


def sample(args):
    counts = facets()
    cache = Path(args.ccd_cache)
    pool = {}
    for code, population in counts.items():
        path = cache / f"{code}.cif"
        if code in ("HOH", "DOD") or not path.exists():
            continue
        if eligible(read_component(path)):
            pool[code] = population
    rng = random.Random(SEED)
    keys = sorted(((rng.random() ** (1.0 / weight), code) for code, weight in sorted(pool.items())), reverse=True)
    chosen = [code for _, code in keys[:args.n]]
    coverage = sum(pool[c] for c in chosen) / sum(pool.values())
    Path(args.out).write_text(json.dumps({
        "seed": SEED, "rule": __doc__.split("Sample:")[1].split("Each molecule")[0].strip(),
        "eligible_components": len(pool), "eligible_entry_occurrences": sum(pool.values()),
        "sample_share_of_occurrences": coverage, "components": chosen, "entry_counts": {c: pool[c] for c in chosen}}, indent=1))
    print(f"{len(pool)} eligible components; sampled {len(chosen)} covering {100 * coverage:.1f}% of their PDB occurrences")


def pdb_of(component, code):
    lines = []
    for i, atom in enumerate(component["atoms"], 1):
        name = atom["name"]
        padded = name if len(name) == 4 else f" {name:<3}"
        x, y, z = atom["xyz"]
        element = atom["element"].capitalize() if len(atom["element"]) == 2 else atom["element"]
        lines.append(f"HETATM{i:5d} {padded:4} {code:>3} A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element.upper():>2}")
    return "\n".join(lines) + "\nEND\n"


def run(command, cwd, timeout=1800, env=None):
    started = time.time()
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True, env=env)
    try:
        out, err = process.communicate(timeout=timeout)
        return process.returncode, out, err, time.time() - started
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return None, "", "timeout", time.time() - started


def glysys_one(job):
    code, args = job
    out = Path(args["out"]) / "glysys" / code
    out.mkdir(parents=True, exist_ok=True)
    component = read_component(Path(args["ccd_cache"]) / f"{code}.cif")
    extra = []
    name = code
    if len(code) > 3:
        # PDB format holds three-character residue names; extended CCD codes are given to GlySys under the
        # alias LIG with a local copy of their definition (`--ccd` files take precedence over the cache).
        name = "LIG"
        text = (Path(args["ccd_cache"]) / f"{code}.cif").read_text()
        text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", name, text)
        (out / "LIG.cif").write_text(text)
        extra = ["--ccd", "LIG.cif"]
    (out / "comp.pdb").write_text(pdb_of(component, name))
    if (out / "out").exists():
        import shutil
        shutil.rmtree(out / "out")
    status, stdout, stderr, seconds = run([args["glysys"], "prepare", "comp.pdb", "--no-water", "-o", "out",
                                           "--ccd-cache", args["ccd_cache"], "--offline"] + extra, out)
    ok = status == 0 and (out / "out" / "system.prmtop").exists()
    row = {"code": code, "ok": ok, "seconds": round(seconds, 3), "alias": name if name != code else None}
    if ok:
        for name in ("system.gro", "system.top", "system.snapshot.json", "system.pdb", "system.inpcrd"):
            (out / "out" / name).unlink(missing_ok=True)
    else:
        errors = [l for l in stderr.splitlines() if l.startswith("Error:")]
        row["error"] = (errors[-1] if errors else (stderr.strip().splitlines() or [f"exit {status}"])[-1])[:600]
        row["panic"] = "panicked at" in stderr
    return row


def antechamber_one(job):
    code, args = job
    out = Path(args["out"]) / "antechamber" / code
    out.mkdir(parents=True, exist_ok=True)
    component = read_component(Path(args["ccd_cache"]) / f"{code}.cif")
    net = sum(a["charge"] for a in component["atoms"])
    index = {a["name"]: i + 1 for i, a in enumerate(component["atoms"])}
    order = {"SING": "1", "DOUB": "2", "TRIP": "3", "AROM": "ar", "QUAD": "4"}
    lines = ["@<TRIPOS>MOLECULE", code, f"{len(component['atoms'])} {len(component['bonds'])} 1 0 0", "SMALL", "USER_CHARGES", "",
             "@<TRIPOS>ATOM"]
    for i, atom in enumerate(component["atoms"], 1):
        element = atom["element"].capitalize()
        x, y, z = atom["xyz"]
        lines.append(f"{i:7d} {atom['name']:<6} {x:10.4f} {y:10.4f} {z:10.4f} {element:<5} 1 {code} {float(atom['charge']):8.4f}")
    lines.append("@<TRIPOS>BOND")
    for i, bond in enumerate(component["bonds"], 1):
        lines.append(f"{i:6d} {index[bond['a']]:5d} {index[bond['b']]:5d} {order.get(bond['order'], '1')}")
    (out / "in.mol2").write_text("\n".join(lines) + "\n")
    env = dict(os.environ, AMBERHOME=args["amberhome"], PATH=f"{args['amberhome']}/bin:" + os.environ["PATH"])
    status, stdout, stderr, seconds = run([f"{args['amberhome']}/bin/antechamber", "-i", "in.mol2", "-fi", "mol2",
                                           "-o", "out.mol2", "-fo", "mol2", "-c", "bcc", "-nc", str(net), "-pf", "y",
                                           "-dr", "no", "-ek", "qm_theory='AM1', maxcyc=0, scfconv=1.d-10"], out, env=env)
    row = {"code": code, "net_charge": net, "seconds": round(seconds, 3)}
    mol2 = out / "out.mol2"
    if status == 0 and mol2.exists():
        charges, in_atoms = {}, False
        for line in mol2.read_text().splitlines():
            if line.startswith("@<TRIPOS>"):
                in_atoms = line.strip() == "@<TRIPOS>ATOM"
                continue
            if in_atoms and line.strip():
                parts = line.split()
                charges[parts[1]] = float(parts[-1])
        row.update(ok=True, charges=charges)
    else:
        row.update(ok=False, error=((stderr + stdout).strip().splitlines() or [f"exit {status}"])[-1][:600])
    return row


def parallel(function, args, step):
    codes = json.loads(Path(args.sample).read_text())["components"]
    out = Path(args.out)
    (out / step).mkdir(parents=True, exist_ok=True)
    results = out / f"{step}.jsonl"
    done = {json.loads(l)["code"] for l in results.read_text().splitlines()} if results.exists() else set()
    shared = {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float))}
    for key in ("glysys", "ccd_cache", "amberhome"):
        if key in shared:
            shared[key] = str(Path(shared[key]).resolve())
    shared["out"] = str(out.resolve())
    with ProcessPoolExecutor(max_workers=args.workers) as pool, results.open("a") as sink:
        futures = [pool.submit(function, (code, shared)) for code in codes if code not in done]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            if n % 50 == 0:
                print(f"{step} {n}/{len(futures)}", flush=True)


def openff_molecule(component):
    """OpenFF Molecule of a CCD component (RDKit from the CCD atoms, charges and bond orders; ideal coordinates)."""
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    rw = Chem.RWMol()
    index = {}
    for atom in component["atoms"]:
        a = Chem.Atom(atom["element"].capitalize())
        a.SetFormalCharge(atom["charge"])
        a.SetNoImplicit(True)
        index[atom["name"]] = rw.AddAtom(a)
    for bond in component["bonds"]:
        rw.AddBond(index[bond["a"]], index[bond["b"]], order.get(bond["order"], Chem.BondType.SINGLE))
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for atom in component["atoms"]:
        conformer.SetAtomPosition(index[atom["name"]], Point3D(*atom["xyz"]))
    mol.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    return Molecule.from_rdkit(mol, allow_undefined_stereo=True, hydrogens_are_explicit=True)


def recharge(args):
    """Third reference for AM1-BCC: sqm's AM1 Mulliken charges (from the antechamber run, same geometry) plus the
    original AM1-BCC corrections as openff-recharge assigns them (its own bond typing). Run with the OpenFF Python."""
    from openff.recharge.charges.bcc import BCCGenerator, original_am1bcc_corrections
    corrections = original_am1bcc_corrections()
    codes = json.loads(Path(args.sample).read_text())["components"]
    out = Path(args.out)
    with (out / "recharge.jsonl").open("w") as sink:
        for code in codes:
            row = {"code": code}
            try:
                sqm = (out / "antechamber" / code / "sqm.out").read_text()
                block = sqm.split("Mulliken Charge", 1)[1].split("Total Mulliken Charge", 1)[0]
                am1 = [float(line.split()[-1]) for line in block.strip().splitlines() if line.split() and line.split()[0].isdigit()]
                component = read_component(Path(args.ccd_cache) / f"{code}.cif")
                molecule = openff_molecule(component)
                bcc = BCCGenerator.generate(molecule, corrections).ravel()
                names = [a["name"] for a in component["atoms"]]
                if len(am1) != len(names):
                    raise ValueError(f"{len(am1)} sqm charges for {len(names)} atoms")
                row.update(ok=True, charges={n: q + float(c) for n, q, c in zip(names, am1, bcc)})
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error:  # openff-recharge's ChargeAssignmentError is not an Exception
                row.update(ok=False, error=f"{type(error).__name__}: {error}"[:300])
            sink.write(json.dumps(row) + "\n")


def openff(args):
    """Label every sampled molecule with Sage 2.2.1 (run with the OpenFF Python)."""
    from openff.toolkit import ForceField, Molecule, Topology
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    forcefield = ForceField("openff-2.2.1.offxml")
    codes = json.loads(Path(args.sample).read_text())["components"]
    out = Path(args.out)
    results = out / "openff.jsonl"
    done = {json.loads(l)["code"] for l in results.read_text().splitlines()} if results.exists() else set()
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    with results.open("a") as sink:
        for code in codes:
            if code in done:
                continue
            row = {"code": code}
            try:
                component = read_component(Path(args.ccd_cache) / f"{code}.cif")
                rw = Chem.RWMol()
                index = {}
                for atom in component["atoms"]:
                    a = Chem.Atom(atom["element"].capitalize())
                    a.SetFormalCharge(atom["charge"])
                    a.SetNoImplicit(True)
                    index[atom["name"]] = rw.AddAtom(a)
                for bond in component["bonds"]:
                    rw.AddBond(index[bond["a"]], index[bond["b"]], order.get(bond["order"], Chem.BondType.SINGLE))
                mol = rw.GetMol()
                Chem.SanitizeMol(mol)
                conformer = Chem.Conformer(mol.GetNumAtoms())
                for atom in component["atoms"]:
                    conformer.SetAtomPosition(index[atom["name"]], Point3D(*atom["xyz"]))
                mol.AddConformer(conformer, assignId=True)
                Chem.AssignStereochemistryFrom3D(mol)
                molecule = Molecule.from_rdkit(mol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
                names = [a["name"] for a in component["atoms"]]
                labels = forcefield.label_molecules(Topology.from_molecules([molecule]))[0]
                terms = {}
                for handler in ("Bonds", "Angles", "ProperTorsions", "ImproperTorsions", "vdW"):
                    entries = []
                    for atoms, parameter in labels[handler].items():
                        value = {"atoms": [names[i] for i in atoms], "id": parameter.id}
                        if handler == "Bonds":
                            value.update(k=parameter.k.m_as("kilocalorie / mole / angstrom ** 2"), length=parameter.length.m_as("angstrom"))
                        elif handler == "Angles":
                            value.update(k=parameter.k.m_as("kilocalorie / mole / radian ** 2"), angle=parameter.angle.m_as("degree"))
                        elif handler in ("ProperTorsions", "ImproperTorsions"):
                            idivf = getattr(parameter, "idivf", None)
                            value.update(k=[k.m_as("kilocalorie / mole") for k in parameter.k], periodicity=list(parameter.periodicity),
                                         phase=[p.m_as("degree") for p in parameter.phase],
                                         idivf=[float(x) for x in idivf] if idivf else None)
                        else:
                            sigma = parameter.sigma if parameter.sigma is not None else parameter.rmin_half * 2 / 2 ** (1 / 6)
                            value.update(epsilon=parameter.epsilon.m_as("kilocalorie / mole"), sigma=sigma.m_as("angstrom"))
                        entries.append(value)
                    terms[handler] = entries
                row.update(ok=True, terms=terms, net_charge=sum(a["charge"] for a in component["atoms"]))
            except Exception as error:
                row.update(ok=False, error=f"{type(error).__name__}: {error}"[:600])
            sink.write(json.dumps(row) + "\n")
            sink.flush()


def compare(args):
    """Compare GlySys prmtops with the OpenFF labels and antechamber charges (run with ParmEd)."""
    import parmed
    out = Path(args.out)
    load = lambda name: {json.loads(l)["code"]: json.loads(l) for l in (out / f"{name}.jsonl").read_text().splitlines() if l.strip()} \
        if (out / f"{name}.jsonl").exists() else {}
    glysys, labels, charges, recharged = load("glysys"), load("openff"), load("antechamber"), load("recharge")
    codes = json.loads(Path(args.sample).read_text())["components"]
    rows = []
    for code in codes:
        row = {"code": code, "glysys_ok": glysys.get(code, {}).get("ok"), "openff_ok": labels.get(code, {}).get("ok"),
               "antechamber_ok": charges.get(code, {}).get("ok")}
        if not row["glysys_ok"]:
            row["glysys_error"] = glysys.get(code, {}).get("error")
        if not row["openff_ok"]:
            row["openff_error"] = labels.get(code, {}).get("error")
        if not row["antechamber_ok"]:
            row["antechamber_error"] = charges.get(code, {}).get("error")
        if row["glysys_ok"]:
            structure = parmed.load_file(str(out / "glysys" / code / "out" / "system.prmtop"))
            names = [a.name for a in structure.atoms]
            q = {a.name: a.charge for a in structure.atoms}
            row["glysys_net_charge"] = round(sum(q.values()), 6)
            if row["antechamber_ok"]:
                # antechamber keeps the atom order but rewrites some names (CL1 -> Cl1): map by position in the CCD
                ccd_names = [a["name"] for a in read_component(Path(args.ccd_cache) / f"{code}.cif")["atoms"]]
                values = list(charges[code]["charges"].values())
                ref = dict(zip(ccd_names, values)) if len(values) == len(ccd_names) else charges[code]["charges"]
                common = [n for n in names if n in ref]
                if len(common) == len(names):
                    d = [q[n] - ref[n] for n in common]
                    row["charge_rms"] = math.sqrt(sum(x * x for x in d) / len(d))
                    row["charge_max"] = max(abs(x) for x in d)
                    third = recharged.get(code, {})
                    if third.get("ok") and all(n in third["charges"] for n in names):
                        r3 = third["charges"]
                        row["recharge_vs_glysys_max"] = max(abs(q[n] - r3[n]) for n in names)
                        row["recharge_vs_antechamber_max"] = max(abs(ref[n] - r3[n]) for n in names)
                else:
                    row["charge_note"] = f"atom names differ ({len(common)}/{len(names)} common)"
            if row["openff_ok"]:
                row.update(term_comparison(structure, labels[code]["terms"]))
        rows.append(row)
    Path(out / "compare.json").write_text(json.dumps(rows, indent=0))
    Path(out / "summary.md").write_text(summary(rows, json.loads(Path(args.sample).read_text())))
    print((out / "summary.md").read_text())


def term_comparison(structure, terms):
    """Per-term differences between a GlySys prmtop and OpenFF's labels (Amber conventions)."""
    tol = {"k": 1e-3, "eq": 1e-3}
    result = {"term_differences": Counter(), "term_examples": defaultdict(list), "term_counts": {}}

    def note(kind, message):
        result["term_differences"][kind] += 1
        if len(result["term_examples"][kind]) < 3:
            result["term_examples"][kind].append(message)

    bonds = {tuple(sorted((b.atom1.name, b.atom2.name))): (b.type.k, b.type.req) for b in structure.bonds}
    expected = {tuple(sorted(t["atoms"])): (t["k"] / 2, t["length"], t["id"]) for t in terms["Bonds"]}
    result["term_counts"]["bonds"] = [len(bonds), len(expected)]
    for key, (k, r, pid) in expected.items():
        got = bonds.get(key)
        if got is None or abs(got[0] - k) > tol["k"] * max(1, k) or abs(got[1] - r) > tol["eq"]:
            note("bond", f"{key} {pid} expected {k:.4f},{r:.4f} got {got}")
    angles = {}
    for a in structure.angles:
        key = (a.atom1.name, a.atom2.name, a.atom3.name)
        angles[key if key[0] <= key[2] else key[::-1]] = (a.type.k, a.type.theteq)
    result["term_counts"]["angles"] = [len(angles), len(terms["Angles"])]
    for t in terms["Angles"]:
        key = tuple(t["atoms"]) if t["atoms"][0] <= t["atoms"][2] else tuple(t["atoms"][::-1])
        got = angles.get(key)
        if got is None or abs(got[0] - t["k"] / 2) > tol["k"] * max(1, t["k"] / 2) or abs(got[1] - t["angle"]) > 1e-2:
            note("angle", f"{key} {t['id']} expected {t['k'] / 2:.4f},{t['angle']:.3f} got {got}")
    propers, impropers = defaultdict(list), defaultdict(list)
    bonded = defaultdict(set)
    for b in structure.bonds:
        bonded[b.atom1.name].add(b.atom2.name)
        bonded[b.atom2.name].add(b.atom1.name)
    for d in structure.dihedrals:
        names = (d.atom1.name, d.atom2.name, d.atom3.name, d.atom4.name)
        if d.improper:
            # the centre is the atom bonded to the other three, wherever the file puts it
            centre = next((n for n in names if all(m in bonded[n] for m in names if m != n)), names[2])
            impropers[(centre, tuple(sorted(n for n in names if n != centre)))].append((d.type.phi_k, d.type.per, d.type.phase))
        else:
            key = names if names[0] <= names[3] else names[::-1]
            propers[key].append((round(d.type.phi_k, 5), d.type.per, round(d.type.phase, 3)))
            result.setdefault("scee_scnb", set()).add((round(d.type.scee, 4), round(d.type.scnb, 4)))
    result["term_counts"]["propers"] = [len(propers), len(terms["ProperTorsions"])]
    for t in terms["ProperTorsions"]:
        key = tuple(t["atoms"]) if t["atoms"][0] <= t["atoms"][3] else tuple(t["atoms"][::-1])
        idivf = t["idivf"] or [1.0] * len(t["k"])
        want = sorted((round(k / f, 5), int(n), round(p, 3)) for k, n, p, f in zip(t["k"], t["periodicity"], t["phase"], idivf) if k != 0)
        got = sorted(x for x in propers.get(key, []) if x[0] != 0)
        if len(want) != len(got) or any(abs(a[0] - b[0]) > 1e-4 or a[1] != b[1] or abs(a[2] - b[2]) > 1e-2 for a, b in zip(want, got)):
            note("proper", f"{key} {t['id']} expected {want} got {got}")
    # SMIRNOFF impropers: central atom is the second; k is shared over three trefoil permutations.
    result["term_counts"]["impropers"] = [len(impropers), len(terms["ImproperTorsions"])]
    for t in terms["ImproperTorsions"]:
        centre = t["atoms"][1]
        key = (centre, tuple(sorted((t["atoms"][0], t["atoms"][2], t["atoms"][3]))))
        got = impropers.get(key, [])
        total = sum(x[0] for x in got)
        want = sum(t["k"]) if t["k"] else 0.0
        if abs(total - want) > 1e-4 or (got and any(x[1] != int(t["periodicity"][0]) for x in got)):
            note("improper", f"{key} {t['id']} expected total {want:.4f} got {got}")
    lj = {a.name: (a.epsilon, a.rmin) for a in structure.atoms}
    for t in terms["vdW"]:
        name = t["atoms"][0]
        rmin = t["sigma"] * 2 ** (1 / 6) / 2
        got = lj.get(name)
        if got is None or abs(got[0] - t["epsilon"]) > 1e-5 or abs(got[1] - rmin) > 1e-4:
            note("vdW", f"{name} {t['id']} expected {t['epsilon']:.5f},{rmin:.4f} got {got}")
    result["term_differences"] = dict(result["term_differences"])
    result["term_examples"] = dict(result["term_examples"])
    result["scee_scnb"] = sorted(result.get("scee_scnb", []))
    result["identical"] = not result["term_differences"]
    return result


def summary(rows, sample_):
    import statistics
    lines = ["# Generic force field: GlySys vs OpenFF Toolkit (Sage 2.2.1) and AmberTools AM1-BCC", "",
             f"Sample: {len(rows)} components ({sample_['rule']}); eligible {sample_['eligible_components']} components, "
             f"the sample covers {100 * sample_['sample_share_of_occurrences']:.1f}% of their PDB occurrences.", ""]
    g_ok = [r for r in rows if r["glysys_ok"]]
    lines.append(f"GlySys prepared {len(g_ok)}/{len(rows)}; OpenFF labelled {sum(1 for r in rows if r['openff_ok'])}; "
                 f"antechamber charged {sum(1 for r in rows if r['antechamber_ok'])}.")
    both = [r for r in g_ok if r["openff_ok"] and "identical" in r]
    identical = [r for r in both if r["identical"]]
    lines.append(f"Sage assignment identical to OpenFF's label_molecules for every bond, angle, proper, improper and vdW term: "
                 f"{len(identical)}/{len(both)} ({100 * len(identical) / max(len(both), 1):.1f}%).")
    kinds = Counter()
    for r in both:
        for k, n in r["term_differences"].items():
            kinds[k] += 1
    lines.append(f"Molecules with a difference, by term: {dict(kinds)}")
    scee = Counter(tuple(map(tuple, r.get("scee_scnb", []))) for r in both)
    lines.append(f"1-4 scaling factors (SCEE, SCNB) in GlySys prmtops: {dict(scee.most_common(3))}")
    charged = [r for r in g_ok if "charge_rms" in r]
    if charged:
        rms = sorted(r["charge_rms"] for r in charged)
        mx = sorted(r["charge_max"] for r in charged)
        q = lambda xs, f: xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]
        lines += ["", f"AM1-BCC charges vs antechamber (same geometry, {len(charged)} molecules): per-molecule RMS median "
                      f"{q(rms, 0.5):.4f} e, p90 {q(rms, 0.9):.4f}, max {rms[-1]:.4f}; per-molecule max |dq| median {q(mx, 0.5):.4f}, "
                      f"p90 {q(mx, 0.9):.4f}, max {mx[-1]:.4f}; molecules with every atom within 0.05 e: "
                      f"{sum(1 for x in mx if x <= 0.05)}/{len(mx)}; RMS <= 0.01 e: {sum(1 for x in rms if x <= 0.01)}/{len(rms)}."]
        outliers = [r for r in charged if r["charge_max"] > 0.05 and "recharge_vs_glysys_max" in r]
        if outliers:
            side = Counter("GlySys = openff-recharge (<= 0.01 e), antechamber differs" if r["recharge_vs_glysys_max"] <= 0.01
                           else "antechamber = openff-recharge (<= 0.01 e), GlySys differs" if r["recharge_vs_antechamber_max"] <= 0.01
                           else "all three differ" for r in outliers)
            lines += ["", f"Molecules with an atom > 0.05 e from antechamber, against a third reference (sqm AM1 Mulliken "
                          f"charges, 3 decimals, + openff-recharge original AM1-BCC corrections with its own bond typing): "
                          f"{dict(side)}"]
        lines += ["", "| component | RMS (e) | max (e) | net charge | max vs openff-recharge (GlySys / antechamber) |",
                  "|---|---|---|---|---|"]
        for r in sorted(charged, key=lambda r: -r["charge_rms"])[:25]:
            lines.append(f"| {r['code']} | {r['charge_rms']:.4f} | {r['charge_max']:.4f} | {r.get('glysys_net_charge')} | "
                         f"{r.get('recharge_vs_glysys_max', float('nan')):.3f} / {r.get('recharge_vs_antechamber_max', float('nan')):.3f} |")
    lines += ["", "## GlySys failures", ""]
    for cls, n in Counter(re.sub(r"[A-Z0-9]{0,4}/[A-Z0-9]{1,3}/\d+", "RES", (r.get("glysys_error") or "?"))[:120]
                          for r in rows if not r["glysys_ok"]).most_common():
        lines.append(f"- {n}: {cls}")
    lines += ["", "## Term differences (first examples)", ""]
    for r in both:
        if not r["identical"]:
            lines.append(f"- {r['code']}: {r['term_differences']} {json.dumps(r['term_examples'])[:400]}")
    lines += ["", "## OpenFF / antechamber failures", ""]
    for r in rows:
        if not r["openff_ok"]:
            lines.append(f"- {r['code']} OpenFF: {r.get('openff_error')}")
        if not r["antechamber_ok"]:
            lines.append(f"- {r['code']} antechamber: {r.get('antechamber_error')}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "glysys", "openff", "antechamber", "compare", "recharge"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name != "sample":
            p.add_argument("--sample", required=True)
        if name in ("sample", "glysys", "openff", "antechamber", "compare", "recharge"):
            p.add_argument("--ccd-cache", required=True)
        if name == "sample":
            p.add_argument("--n", type=int, default=1000)
        if name == "glysys":
            p.add_argument("--glysys", required=True)
        if name == "antechamber":
            p.add_argument("--amberhome", required=True)
        if name in ("glysys", "antechamber"):
            p.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args)
    elif args.command == "glysys":
        parallel(glysys_one, args, "glysys")
    elif args.command == "antechamber":
        parallel(antechamber_one, args, "antechamber")
    elif args.command == "openff":
        openff(args)
    elif args.command == "recharge":
        recharge(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
