#!/usr/bin/env python3
"""Parity of GlySys solvated prmtops with tleap for protein force field x water model combinations.

    ffparity.py build   --spec spec.json --out DIR --combo COMBO --glysys BIN --glysys-data DATA --amberhome ENV --ccd-cache CCD [--only NAME ...]
    ffparity.py compare --spec spec.json --out DIR --combo COMBO [--only NAME ...]
    ffparity.py report  --out DIR --combos C1 C2 ... --md FILE

COMBO is ff14sb-tip3p, ff14sb-opc, ff19sb-opc, ff19sb-opc3, ff19sb-tip3p, ff14sb-spce, ff19sb-tip4pew ...

build: `glysysbuilder prepare INPUT -o glysys --protein-ff PFF --water W --padding 8 --salt 0.15` (`--fix` for
raw PDB entries, as in the prep-bench parity benchmark), then tleap reads GlySys's own solvated system.pdb (waters,
ions and, for four-site models, the EPW extra points included), with TER after every non-polymer residue and a
`bond` command for every glycosidic, glycan-protein and disulfide bond found from the coordinates, the leaprc files
of the combination in tleap's usual order (protein, DNA.OL15 + RNA.OL3, GLYCAM_06j-1, water) and the box of the
GlySys system (`set m box`). For ff19SB the DNA/RNA and GLYCAM leaprc files are sourced only when the system holds
such residues (the files a tleap user needs); for ff14SB all of them, as in the prep-bench benchmark.

compare: ParmEd per-atom charge/type/LJ, every bond/angle/torsion/CMAP term with parameters, and OpenMM 8.6.1
energies on the Reference platform at the GlySys coordinates (mapped by residue index and atom name; virtual sites
recomputed): PME, 9 A cutoff, ewaldErrorTolerance 1e-6, no constraints, rigidWater False; terms bond, angle,
torsion, CMAP, 1-4 electrostatics and LJ, nonbonded (direct + reciprocal) electrostatics and LJ.
"""
import argparse, json, math, os, re, shutil, statistics, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity as P  # read_pdb, polymer_kind, inter_residue_bonds, library_names, gmml_residues, run, tleap_charges

WATER_LEAPRC = {"tip3p": "leaprc.water.tip3p", "opc": "leaprc.water.opc", "opc3": "leaprc.water.opc3",
                "spce": "leaprc.water.spce", "tip4pew": "leaprc.water.tip4pew"}
PROTEIN_LEAPRC = {"ff14sb": "leaprc.protein.ff14SB", "ff19sb": "leaprc.protein.ff19SB"}
SOLVENT = {"WAT", "NA", "CL", "MG", "CA", "ZN", "K"}


def combo_parts(combo):
    protein, water = combo.split("-")
    return protein, water


def leaprc_files(combo, residues):
    protein, water = combo_parts(combo)
    names = {r["name"] for r in residues}
    nucleic = any(P.polymer_kind(n) == "nucleic" for n in names)
    others = {n for n in names if P.polymer_kind(n) is None and n not in SOLVENT}
    # an N-terminal HYP needs GLYCAM's NHYP (as in GlySys)
    n_terminal_hyp = any(r["name"] == "HYP" and (i == 0 or residues[i - 1]["ter_after"] or residues[i - 1]["chain"] != r["chain"])
                         for i, r in enumerate(residues))
    glycam = bool(others) or bool(names & {"NLN", "OLS", "OLT", "OLP"}) or n_terminal_hyp
    files = [PROTEIN_LEAPRC[protein]]
    if protein == "ff14sb" or nucleic:
        files += ["leaprc.DNA.OL15", "leaprc.RNA.OL3"]
    if protein == "ff14sb" or glycam:
        files.append("leaprc.GLYCAM_06j-1")
    files.append(WATER_LEAPRC[water])
    return files


def write_tleap_input(residues, directory, extra_libs, combo, box):
    notes = {"ter_breaks": 0, "bond_commands": 0, "charge_corrections": []}
    n = len(residues)
    for i, residue in enumerate(residues):
        if i == n - 1:
            residue["ter_after"] = True
            continue
        nxt = residues[i + 1]
        if P.polymer_kind(residue["name"]) is None or P.polymer_kind(nxt["name"]) is None or residue["chain"] != nxt["chain"]:
            residue["ter_after"] = True
        else:
            d = P.sequential_bond(residue, nxt)
            if d is None or d > 2.0:
                residue["ter_after"] = True
                notes["ter_breaks"] += 1
            else:
                residue["ter_after"] = False
    lines, serial = [], 1
    for r, residue in enumerate(residues):
        for name, element, xyz, record in residue["atoms"]:
            padded = name if len(name) == 4 else f" {name:<3}"
            element = "" if element == "X" else element
            lines.append(f"ATOM  {serial % 100000:5d} {padded:4} {residue['name']:>3}{residue['name'][3:]:1}"
                         f"{residue['chain']:1}{(r + 1) % 10000:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00"
                         f"          {element:>2}")
            serial += 1
        if residue["ter_after"]:
            lines.append("TER")
    lines.append("END")
    (directory / "tleap.pdb").write_text("\n".join(lines) + "\n")
    rc = leaprc_files(combo, residues)
    notes["leaprc"] = rc
    commands = [f"source {f}" for f in rc]
    if combo_parts(combo)[1] == "tip3p" and combo_parts(combo)[0] == "ff14sb":
        commands.append("loadamberparams frcmod.ions234lm_126_tip3p")  # as in the prep-bench benchmark (already in leaprc.water.tip3p)
    for kind, lib in extra_libs:
        commands.append(f"loadamberprep {lib}" if kind == "prep" else f"loadoff {lib}")
    commands.append("m = loadpdb tleap.pdb")
    solute = [r for r in residues if r["name"] not in SOLVENT]
    index = {id(r): i for i, r in enumerate(residues)}
    sub = [index[id(r)] for r in solute]
    bonds = [(sub[a], na, sub[b], nb, d) for a, na, b, nb, d in P.inter_residue_bonds(solute)]
    # one covalent bond per pair of residues, the shortest: a sugar's C1 and C2 can both lie within the
    # stretched-glycosidic-bond limit (2.2 A) of the atom it is bonded to (OG-C1-C2 is a 1-3 pair)
    shortest = {}
    for bond in bonds:
        key = (min(bond[0], bond[2]), max(bond[0], bond[2]))
        if key not in shortest or bond[4] < shortest[key][4]:
            shortest[key] = bond
    dropped = [b for b in bonds if shortest[(min(b[0], b[2]), max(b[0], b[2]))] is not b]
    notes["second_contacts_not_bonded"] = [f"{b[0] + 1}.{b[1]}-{b[2] + 1}.{b[3]} {b[4]}" for b in dropped]
    bonds = [b for b in bonds if shortest[(min(b[0], b[2]), max(b[0], b[2]))] is b]
    for ri, ni, rj, nj, d in bonds:
        a, b = residues[ri], residues[rj]
        if abs(ri - rj) == 1 and not residues[min(ri, rj)]["ter_after"]:
            continue
        if P.polymer_kind(a["name"]) and P.polymer_kind(b["name"]) and not (ni == "SG" and nj == "SG"):
            notes.setdefault("polymer_contacts_not_bonded", []).append(f"{ri + 1}.{ni}-{rj + 1}.{nj} {d}")
            continue
        commands.append(f"bond m.{ri + 1}.{ni} m.{rj + 1}.{nj}")
        notes["bond_commands"] += 1
    for ri, ni, rj, nj, d in bonds:
        for (sub_r, sub_atom), (host_r, host_atom) in (((ri, ni), (rj, nj)), ((rj, nj), (ri, ni))):
            s = residues[sub_r]["name"]
            if s in P.SUBSTITUENT_CORRECTION and host_atom.startswith("O"):
                notes["charge_corrections"].append((host_r + 1, host_atom, s, P.SUBSTITUENT_CORRECTION[s]))
    for host_r, host_atom, s, delta in notes["charge_corrections"]:
        commands.append(f"set m.{host_r}.{host_atom} charge (CHARGE_{host_r}_{host_atom} + {delta})")
    commands.append(f"set m box {{ {box[0]:.7f} {box[1]:.7f} {box[2]:.7f} }}")
    commands.append("check m")
    commands.append("charge m")
    commands.append("saveamberparm m tleap.prmtop tleap.inpcrd")
    commands.append("quit")
    return commands, notes


def build(args):
    spec = json.loads(Path(args.spec).read_text())
    protein, water = combo_parts(args.combo)
    out = Path(args.out) / args.combo
    for system in spec["systems"]:
        if args.only and system["name"] not in args.only:
            continue
        directory = out / system["name"]
        if (directory / "build.json").exists() and not args.force:
            continue
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        record = {"name": system["name"], "kind": system["kind"], "source": system["source"], "combo": args.combo}
        shutil.copy(system["input"], directory / "input.pdb")
        glysys = [args.glysys, "prepare", "input.pdb", "-o", "glysys", "--padding", "8", "--salt", "0.15",
                  "--protein-ff", protein, "--water", water, "--ccd-cache", args.ccd_cache, "--offline"] + \
                 (["--fix"] if system.get("fix") else [])
        code, out_text, err, seconds = P.run(glysys, directory)
        record["glysys"] = {"command": " ".join(["glysysbuilder"] + glysys[1:]), "exit": code, "seconds": seconds,
                            "error": err.strip().splitlines()[-1] if code != 0 and err.strip() else None}
        if code != 0:
            (directory / "build.json").write_text(json.dumps(record, indent=1))
            print(f"{system['name']}: GlySys failed: {record['glysys']['error']}", flush=True)
            continue
        residues = P.read_pdb(directory / "glysys/system.pdb")
        # tleap writes solvent (water) residues after every other residue: give it
        # GlySys's residues in that order and record where each comes from.
        order = [i for i, r in enumerate(residues) if r["name"] != "WAT"] + \
                [i for i, r in enumerate(residues) if r["name"] == "WAT"]
        residues = [residues[i] for i in order]
        manifest = json.loads((directory / "glysys" / "manifest.json").read_text())
        box = manifest["box_angstrom"]
        names = {r["name"] for r in residues}
        libs = []
        unknown = names - P.gmml_residues(args.amberhome)
        data = Path(args.glysys_data)
        gags, web = data / "lib" / "GLYCAM_06k_GAGS.lib", data / "lib" / "GLYCAM_06k_gmml2_additions.lib"
        if unknown and gags.exists() and unknown & P.library_names(gags, "off"):
            libs += [("off", str(gags)), ("prep", str(Path(args.amberhome) / "dat/leap/prep/GLYCAM_06j-1.prep"))]
        if unknown and web.exists() and unknown & P.library_names(web, "off"):
            libs.append(("off", str(web)))
        commands, notes = write_tleap_input(residues, directory, libs, args.combo, box)
        commands = P.tleap_charges(args.amberhome, directory, commands, notes)
        (directory / "leap.in").write_text("\n".join(commands) + "\n")
        env = dict(os.environ, AMBERHOME=args.amberhome)
        code, out_text, err, seconds = P.run([f"{args.amberhome}/bin/tleap", "-f", "leap.in"], directory, env)
        (directory / "tleap.log").write_text(out_text + err)
        ok = code == 0 and (directory / "tleap.prmtop").exists() and (directory / "tleap.prmtop").stat().st_size > 0
        (directory / "residue_order.json").write_text(json.dumps(order))
        record["tleap"] = {"command": "tleap -f leap.in", "exit": code, "seconds": seconds, "ok": ok,
                           "extra_libraries": libs, **{k: v for k, v in notes.items()},
                           "warnings": [l.strip() for l in out_text.splitlines() if l.strip().startswith(("WARNING", "Warning", "Error", "ERROR", "FATAL"))][:40]}
        (directory / "build.json").write_text(json.dumps(record, indent=1))
        print(f"{system['name']}: GlySys ok ({manifest['total_atoms']} atoms), tleap {'ok' if ok else 'FAILED'}", flush=True)


# ------------------------------------------------------------------ compare

def parmed_parameters(path):
    import parmed
    structure = parmed.load_file(str(path))
    atoms = [(a.residue.idx, a.name) for a in structure.atoms]
    per_atom = [{"charge": a.charge, "type": a.type, "rmin": a.rmin, "epsilon": a.epsilon, "mass": a.mass,
                 "atomic_number": a.atomic_number} for a in structure.atoms]
    residues = [r.name for r in structure.residues]

    def ref(atom):
        return (atom.residue.idx, atom.name)

    bonds = {tuple(sorted((ref(b.atom1), ref(b.atom2)))): (b.type.k, b.type.req) for b in structure.bonds}
    angles = {}
    for x in structure.angles:
        names = (ref(x.atom1), ref(x.atom2), ref(x.atom3))
        angles[names if names[0] <= names[2] else names[::-1]] = (x.type.k, x.type.theteq)
    propers, impropers = defaultdict(list), {}
    for d in structure.dihedrals:
        names = (ref(d.atom1), ref(d.atom2), ref(d.atom3), ref(d.atom4))
        term = (d.type.phi_k, d.type.per, d.type.phase)
        if d.improper:
            impropers[(names[2], tuple(sorted((names[0], names[1], names[3]))))] = (names, term)
        else:
            if names[0] > names[3]:
                names = names[::-1]
            if d.type.phi_k != 0.0:
                propers[names].append(term + (d.type.scee, d.type.scnb))
    propers = {k: sorted(v) for k, v in propers.items()}
    cmaps = {}
    for c in structure.cmaps:
        key = (ref(c.atom1), ref(c.atom2), ref(c.atom3), ref(c.atom4), ref(c.atom5))
        cmaps[key] = (c.type.resolution, tuple(c.type.grid))
    dihedral_list = [((d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx), d.type.phi_k, d.type.per, d.type.phase,
                      d.improper) for d in structure.dihedrals]
    counts = {"atoms": len(structure.atoms), "bonds": len(structure.bonds), "angles": len(structure.angles),
              "dihedrals": len(structure.dihedrals), "cmaps": len(structure.cmaps),
              "cmap_types": len({id(c.type) for c in structure.cmaps}),
              "extra_points": sum(1 for a in structure.atoms if a.atomic_number == 0)}
    return {"atoms": atoms, "per_atom": per_atom, "residues": residues, "bonds": bonds, "angles": angles,
            "propers": propers, "impropers": impropers, "cmaps": cmaps, "counts": counts,
            "dihedral_list": dihedral_list}


def torsion_split(directory, g, t, g_index):
    """Proper and improper torsion energies of both prmtops at the GlySys coordinates (prep-bench's
    torsion_energies: Amber k(1 + cos(n phi - phase)) per term)."""
    from openmm import app, unit
    import numpy as np
    gx = np.asarray(app.AmberInpcrdFile(str(directory / "glysys" / "system.inpcrd")).getPositions(asNumpy=True)
                    .value_in_unit(unit.angstrom))
    order = [g_index[k] for k in t["atoms"]]
    tx = gx[order]
    return P.torsion_energies(g["dihedral_list"], gx), P.torsion_energies(t["dihedral_list"], tx)


def openmm_terms(prmtop_path, positions, box):
    import copy
    import openmm
    from openmm import app, unit
    prmtop = app.AmberPrmtopFile(str(prmtop_path))
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=None,
                                 rigidWater=False, removeCMMotion=False, ewaldErrorTolerance=1e-6)
    for index, force in enumerate(system.getForces()):
        force.setForceGroup(index)
    nb_index = next(i for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce))
    system.getForce(nb_index).setUseDispersionCorrection(False)
    vectors = [openmm.Vec3(box[0], 0, 0), openmm.Vec3(0, box[1], 0), openmm.Vec3(0, 0, box[2])]

    def energy(sys_):
        integrator = openmm.VerletIntegrator(1.0)
        context = openmm.Context(sys_, integrator, openmm.Platform.getPlatformByName("Reference"))
        context.setPeriodicBoxVectors(*[v * 0.1 for v in vectors])
        context.setPositions(positions)
        context.computeVirtualSites()
        out = {}
        for index, force in enumerate(sys_.getForces()):
            state = context.getState(getEnergy=True, groups={index})
            out[type(force).__name__] = out.get(type(force).__name__, 0.0) + state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        return out

    base = energy(system)
    terms = {"bond": base.get("HarmonicBondForce", 0.0), "angle": base.get("HarmonicAngleForce", 0.0),
             "torsion": base.get("PeriodicTorsionForce", 0.0), "cmap": base.get("CMAPTorsionForce", 0.0),
             "nonbonded_total": base.get("NonbondedForce", 0.0)}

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

    # Two PME evaluations: the whole NonbondedForce (above) and its electrostatics without exceptions. The 1-4
    # exceptions are summed directly (OpenMM evaluates exceptions without periodic images; molecules are whole in
    # the inpcrd), and the Lennard-Jones of the pairs is what is left.
    import numpy as np
    f = system.getForce(nb_index)
    xyz = np.asarray(positions.value_in_unit(unit.nanometer)) if hasattr(positions, "value_in_unit") else np.asarray(positions)
    pairs = [f.getExceptionParameters(i) for i in range(f.getNumExceptions())]
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    qq = np.array([p[2].value_in_unit(unit.elementary_charge ** 2) for p in pairs])
    sig = np.array([p[3].value_in_unit(unit.nanometer) for p in pairs])
    eps = np.array([p[4].value_in_unit(unit.kilojoule_per_mole) for p in pairs])
    r = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        coulomb = np.where(qq != 0.0, 138.93545764 * qq / r, 0.0)
        sr6 = np.where(eps != 0.0, (sig / r) ** 6, 0.0)
        lj = 4.0 * eps * (sr6 * sr6 - sr6)
    terms["elec_14"] = float(coulomb.sum()) / 4.184
    terms["lj_14"] = float(lj.sum()) / 4.184
    terms["elec_nonbonded"] = variant(True, False, True, False)
    terms["lj_nonbonded"] = terms["nonbonded_total"] - terms["elec_nonbonded"] - terms["elec_14"] - terms["lj_14"]
    terms["total"] = sum(terms[k] for k in ("bond", "angle", "torsion", "cmap", "nonbonded_total"))
    counts = {"particles": system.getNumParticles(),
              "virtual_sites": sum(1 for i in range(system.getNumParticles()) if system.isVirtualSite(i)),
              "cmap_torsions": sum(f.getNumTorsions() for f in system.getForces() if isinstance(f, openmm.CMAPTorsionForce)),
              "cmap_maps": sum(f.getNumMaps() for f in system.getForces() if isinstance(f, openmm.CMAPTorsionForce))}
    return terms, counts


def cmap_differences(g, t):
    keys_g, keys_t = set(g), set(t)
    differ = [k for k in keys_g & keys_t if g[k][0] != t[k][0] or max(abs(a - b) for a, b in zip(g[k][1], t[k][1])) > 1e-6]
    worst = max((max(abs(a - b) for a, b in zip(g[k][1], t[k][1])) for k in keys_g & keys_t), default=0.0)
    return {"glysys": len(keys_g), "tleap": len(keys_t), "only_glysys": len(keys_g - keys_t),
            "only_tleap": len(keys_t - keys_g), "parameters_differ": len(differ), "max_abs_diff": [worst],
            "examples": [str(k) for k in sorted(keys_g - keys_t)[:3]] + [str(k) for k in sorted(keys_t - keys_g)[:3]]}


def compare_system(directory):
    import numpy as np
    from openmm import app, unit
    g = parmed_parameters(directory / "glysys" / "system.prmtop")
    t = parmed_parameters(directory / "tleap.prmtop")
    # tleap residue i is GlySys residue order[i]: key tleap's atoms by GlySys's residue index
    order = json.loads((directory / "residue_order.json").read_text())
    remap = lambda key: (order[key[0]], key[1])
    t["atoms"] = [remap(k) for k in t["atoms"]]
    for name in ("bonds", "angles", "propers", "cmaps"):
        t[name] = {tuple(sorted(tuple(remap(x) for x in k)) if name == "bonds" else tuple(remap(x) for x in k)): v
                   for k, v in t[name].items()}
    fixed = {}
    for k, v in t["angles"].items():
        fixed[k if k[0] <= k[2] else k[::-1]] = v
    t["angles"] = fixed
    fixed = {}
    for k, v in t["propers"].items():
        fixed[k if k[0] <= k[3] else k[::-1]] = v
    t["propers"] = fixed
    t["impropers"] = {(remap(k[0]), tuple(sorted(remap(x) for x in k[1]))): (tuple(remap(x) for x in v[0]), v[1])
                      for k, v in t["impropers"].items()}
    t_residues = [None] * len(t["residues"])
    for i, name in enumerate(t["residues"]):
        t_residues[order[i]] = name
    t["residues"] = t_residues
    result = {"residues_equal": g["residues"] == t["residues"], "atoms": [len(g["atoms"]), len(t["atoms"])]}
    if not result["residues_equal"]:
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(g["residues"], t["residues"])) if a != b][:10]
        result["residue_differences"] = diff
    g_index = {k: i for i, k in enumerate(g["atoms"])}
    t_index = {k: i for i, k in enumerate(t["atoms"])}
    only_g = sorted(set(g_index) - set(t_index))
    only_t = sorted(set(t_index) - set(g_index))
    result["n_atoms_only_glysys"], result["n_atoms_only_tleap"] = len(only_g), len(only_t)
    result["atoms_only_glysys"] = [f"{r}:{n}" for r, n in only_g[:10]]
    result["atoms_only_tleap"] = [f"{r}:{n}" for r, n in only_t[:10]]
    if only_g or only_t:
        result["comparable"] = False
        return result
    result["comparable"] = True
    common = t["atoms"]
    G = lambda k, f: g["per_atom"][g_index[k]][f]
    T = lambda k, f: t["per_atom"][t_index[k]][f]
    dq = [abs(G(k, "charge") - T(k, "charge")) for k in common]
    result["charge_max_abs_diff"] = max(dq)
    result["charge_atoms_diff_gt_1e-4"] = sum(1 for x in dq if x > 1e-4)
    result["total_charge"] = [sum(a["charge"] for a in g["per_atom"]), sum(a["charge"] for a in t["per_atom"])]
    types_diff = [(f"{k[0]}:{t['residues'][k[0]]}:{k[1]}", G(k, "type"), T(k, "type")) for k in common if G(k, "type") != T(k, "type")]
    result["atom_types_differ"] = len(types_diff)
    result["atom_type_examples"] = types_diff[:10]
    result["lj_rmin_max_abs_diff"] = max(abs(G(k, "rmin") - T(k, "rmin")) for k in common)
    result["lj_epsilon_max_abs_diff"] = max(abs(G(k, "epsilon") - T(k, "epsilon")) for k in common)
    result["mass_max_abs_diff"] = max(abs(G(k, "mass") - T(k, "mass")) for k in common)
    result["atomic_number_differ"] = sum(1 for k in common if G(k, "atomic_number") != T(k, "atomic_number"))
    result["bonds"] = P.parameter_differences(g["bonds"], t["bonds"], [1e-4, 1e-4])
    result["angles"] = P.parameter_differences(g["angles"], t["angles"], [1e-4, 1e-3])
    result["propers"] = P.parameter_differences(g["propers"], t["propers"], [1e-4, 1e-3, 1e-4, 1e-4])
    result["impropers"] = P.parameter_differences({k: v[1] for k, v in g["impropers"].items()},
                                                  {k: v[1] for k, v in t["impropers"].items()}, [1e-4, 0, 1e-3])
    result["impropers"]["atom_order_differs"] = sum(1 for k in set(g["impropers"]) & set(t["impropers"])
                                                    if g["impropers"][k][0] != t["impropers"][k][0])
    result["cmaps"] = cmap_differences(g["cmaps"], t["cmaps"])
    result["counts_glysys"], result["counts_tleap"] = g["counts"], t["counts"]
    gpos = app.AmberInpcrdFile(str(directory / "glysys" / "system.inpcrd")).getPositions(asNumpy=True)
    order = [g_index[k] for k in t["atoms"]]
    tpos = gpos[order]
    box = json.loads((directory / "glysys" / "manifest.json").read_text())["box_angstrom"]
    eg, cg = openmm_terms(directory / "glysys" / "system.prmtop", gpos, box)
    et, ct = openmm_terms(directory / "tleap.prmtop", tpos, box)
    sg, st = torsion_split(directory, g, t, g_index)
    eg["torsion_proper"], eg["torsion_improper"] = sg["proper"], sg["improper"]
    et["torsion_proper"], et["torsion_improper"] = st["proper"], st["improper"]
    result["energy_glysys"], result["energy_tleap"] = eg, et
    result["energy_abs_diff"] = {k: abs(eg[k] - et[k]) for k in eg}
    result["openmm_counts_glysys"], result["openmm_counts_tleap"] = cg, ct
    return result


def compare(args):
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out) / args.combo
    for system in spec["systems"]:
        if args.only and system["name"] not in args.only:
            continue
        directory = out / system["name"]
        build_path = directory / "build.json"
        if not build_path.exists():
            continue
        record = json.loads(build_path.read_text())
        cached = directory / "comparison.json"
        if cached.exists() and cached.stat().st_mtime > build_path.stat().st_mtime and not args.force:
            continue
        row = {"name": system["name"], "kind": system["kind"], "combo": args.combo}
        if record["glysys"]["exit"] != 0:
            row["status"] = "glysys_failed"
        elif not record.get("tleap", {}).get("ok"):
            row["status"] = "tleap_failed"
        else:
            try:
                started = time.time()
                row["comparison"] = compare_system(directory)
                row["seconds"] = round(time.time() - started, 1)
                row["status"] = "compared" if row["comparison"]["comparable"] else "not_comparable"
            except Exception as error:
                import traceback
                row["status"] = "compare_error"
                row["error"] = f"{type(error).__name__}: {error}"
                row["traceback"] = traceback.format_exc()[-2000:]
        cached.write_text(json.dumps(row, default=str))
        print(system["name"], row["status"], row.get("error", ""), flush=True)


def split(args):
    """Add the proper/improper torsion split to comparisons made before it existed."""
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out) / args.combo
    for system in spec["systems"]:
        if args.only and system["name"] not in args.only:
            continue
        cached = out / system["name"] / "comparison.json"
        if not cached.exists():
            continue
        row = json.loads(cached.read_text())
        c = row.get("comparison")
        if row.get("status") != "compared" or "torsion_proper" in c["energy_glysys"]:
            continue
        directory = out / system["name"]
        g = parmed_parameters(directory / "glysys" / "system.prmtop")
        t = parmed_parameters(directory / "tleap.prmtop")
        order = json.loads((directory / "residue_order.json").read_text())
        t["atoms"] = [(order[k[0]], k[1]) for k in t["atoms"]]
        g_index = {k: i for i, k in enumerate(g["atoms"])}
        sg, st = torsion_split(directory, g, t, g_index)
        for side, sp in (("energy_glysys", sg), ("energy_tleap", st)):
            c[side]["torsion_proper"], c[side]["torsion_improper"] = sp["proper"], sp["improper"]
        for k in ("torsion_proper", "torsion_improper"):
            c["energy_abs_diff"][k] = abs(c["energy_glysys"][k] - c["energy_tleap"][k])
        cached.write_text(json.dumps(row, default=str))
        print(system["name"], "split", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    for a in ("--spec", "--out", "--combo", "--glysys", "--glysys-data", "--amberhome", "--ccd-cache"):
        b.add_argument(a, required=True)
    b.add_argument("--only", nargs="*")
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("compare")
    for a in ("--spec", "--out", "--combo"):
        c.add_argument(a, required=True)
    c.add_argument("--only", nargs="*")
    c.add_argument("--force", action="store_true")
    sp = sub.add_parser("split")
    for a in ("--spec", "--out", "--combo"):
        sp.add_argument(a, required=True)
    sp.add_argument("--only", nargs="*")
    args = parser.parse_args()
    {"build": build, "compare": compare, "split": split}[args.command](args)


if __name__ == "__main__":
    main()
