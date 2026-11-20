#!/usr/bin/env python3
"""Independent check of how GlySys reads carbohydrate residues.

    carb_check.py --dry RUN.jsonl --pdb-dir DIR --ccd-cache DIR --saccharides saccharides.json \
        --out carb [--limit-entries N] [--examples 30] [--cif-dir DIR]

For every carbohydrate residue GlySys prepared in the PDB-wide run
(pdbwide_run.py: "read from its atoms as GLYCAM <template>") three readings
are compared:

* GlySys: the GLYCAM template (parent monosaccharide, D/L, ring size, anomer;
  the first character gives the positions that carry another residue);
* the deposited name: the wwPDB Chemical Component Dictionary entry of the
  residue's code (its IUPAC carbohydrate symbol, or its name);
* the coordinates, read here without GlySys or crabWURCS code: the sign of
  the signed volume at every stereocentre of the deposited coordinates,
  compared with the same centre in the CCD ideal coordinates of (a) the
  deposited code and (b) the CCD code with GlySys's reading. The leaving O1
  of a linked residue is replaced by the atom of another residue bonded to
  the anomeric carbon (nearest atom within 2.2 A). A centre is unreadable if a neighbour is missing or
  the volume is under 0.3 A^3 (GlySys's own threshold).

Deposited linkage positions are the ring-substituent oxygens of the residue
that lie within 1.75 A of another carbohydrate residue's anomeric carbon.

Outputs: carb.json (per-residue rows), carb.md (summary, confusion table
and the per-centre tables of the first --examples disagreements).
"""
import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

# GLYCAM residue letters (second character; lower case = L configuration).
GLYCAM_LETTER = {
    "A": "Ara", "C": "Fru", "D": "Lyx", "E": "Alt", "F": "Fuc", "G": "Glc", "H": "Rha", "I": "Ido",
    "K": "Gul", "L": "Gal", "M": "Man", "N": "All", "O": "GalA", "P": "Psi", "Q": "Qui", "R": "Rib",
    "S": "Neu5Ac", "T": "Tal", "U": "IdoA", "V": "GalNAc", "W": "ManNAc", "X": "Xyl", "Y": "GlcNAc", "Z": "GlcA",
    "B": "Sor", "J": "Tag",
}
GLYCAM_TWO = {"GL": ("Neu5Gc", "D", "p", "a"), "KN": ("Kdn", "D", "p", None), "KO": ("Kdo", "D", "p", None)}
GLYCAM_FORM = {"A": ("p", "a"), "B": ("p", "b"), "D": ("f", "a"), "U": ("f", "b")}
LINKAGE = {"0": [], "Z": [2, 3], "Y": [2, 4], "X": [2, 6], "W": [3, 4], "V": [3, 6], "U": [4, 6],
           "T": [2, 3, 4], "S": [2, 3, 6], "R": [2, 4, 6], "Q": [3, 4, 6], "P": [2, 3, 4, 6]}
for digit in "123456789":
    LINKAGE[digit] = [int(digit)]
NAME_PARENT = {"gluco": "Glc", "galacto": "Gal", "manno": "Man", "fuco": "Fuc", "xylo": "Xyl", "arabino": "Ara",
               "rhamno": "Rha", "ribo": "Rib", "allo": "All", "altro": "Alt", "gulo": "Gul", "ido": "Ido",
               "talo": "Tal", "lyxo": "Lyx", "fructo": "Fru", "quinovo": "Qui", "psico": "Psi", "tagato": "Tag",
               "sorbo": "Sor"}
MIN_VOLUME = 0.3


def glycam_reading(template):
    """(identity, config, ring, anomer, linkage positions) of a GLYCAM template, or None."""
    if len(template) != 3:
        return None
    link, body = template[0], template[1:]
    positions = LINKAGE.get(link)
    if body in GLYCAM_TWO:
        identity, config, ring, anomer = GLYCAM_TWO[body]
        return identity, config, ring, anomer, positions
    letter, form = body[0], body[1]
    if letter.upper() not in GLYCAM_LETTER or form not in GLYCAM_FORM:
        return None
    ring, anomer = GLYCAM_FORM[form]
    return GLYCAM_LETTER[letter.upper()], ("D" if letter.isupper() else "L"), ring, anomer, positions


def base_identity(parent, modifications):
    mods = modifications or ""
    if parent == "Neu":
        return "Neu5Gc" if mods.startswith("5Gc") else "Neu5Ac" if mods.startswith("5Ac") else "Neu"
    if mods.startswith("NAc"):
        return parent + "NAc"
    if mods.startswith("A") and not mods.startswith("Ac"):
        return parent + "A"
    if re.match(r"N(?!Ac)", mods):
        return parent + "N"
    return parent


def deposited_reading(code, table):
    """(identity, config, ring, anomer) the CCD gives for a code, or None."""
    row = table.get(code)
    if not row:
        return None
    parsed = row.get("parsed")
    if parsed and parsed.get("config") and parsed.get("ring"):
        return (base_identity(parsed["parent"], parsed["modifications"]), parsed["config"], parsed["ring"],
                parsed.get("anomer"))
    name = (row.get("name") or "").lower()
    match = re.search(r"(alpha|beta)-(d|l)-(\w+?)(pyran|furan)os", name)
    if not match:
        return None
    stem = match.group(3)
    parent = next((p for k, p in NAME_PARENT.items() if stem.startswith(k)), None)
    if parent is None:
        return None
    identity = parent
    if "acetamido" in name and "2-deoxy" in name:
        identity = parent + "NAc"
    elif "uronic" in name or "pyranuron" in name:
        identity = parent + "A"
    elif re.search(r"2-amino-2-deoxy", name):
        identity = parent + "N"
    return identity, match.group(2).upper(), match.group(4)[0], {"alpha": "a", "beta": "b"}[match.group(1)]


class Ccd:
    def __init__(self, cache):
        import gemmi
        self.gemmi, self.cache, self.memo = gemmi, Path(cache), {}

    def component(self, code):
        if code in self.memo:
            return self.memo[code]
        path = self.cache / f"{code}.cif"
        result = None
        if path.exists():
            block = self.gemmi.cif.read_file(str(path)).sole_block()
            atoms = {}
            for row in block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "pdbx_leaving_atom_flag",
                                                         "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal",
                                                         "pdbx_model_Cartn_z_ideal", "model_Cartn_x", "model_Cartn_y",
                                                         "model_Cartn_z"]):
                name = row[0].strip('"')
                try:
                    xyz = tuple(float(row[i]) for i in (3, 4, 5))
                except ValueError:
                    try:
                        xyz = tuple(float(row[i]) for i in (6, 7, 8))
                    except ValueError:
                        xyz = None
                atoms[name] = {"element": row[1].upper(), "leaving": row[2] == "Y", "xyz": xyz}
            bonds = defaultdict(set)
            for row in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"]):
                a, b = row[0].strip('"'), row[1].strip('"')
                bonds[a].add(b)
                bonds[b].add(a)
            result = {"atoms": atoms, "bonds": bonds}
        self.memo[code] = result
        return result


def heavy(component, name):
    return component["atoms"][name]["element"] not in ("H", "D")


def ring_atoms(component):
    """Heavy atoms of the 5/6-membered ring that holds an oxygen (the sugar ring)."""
    graph = {a: [b for b in component["bonds"][a] if heavy(component, b)] for a in component["atoms"] if heavy(component, a)}
    for start in graph:
        if component["atoms"][start]["element"] != "O":
            continue
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            for nxt in graph[node]:
                if nxt == start and len(path) in (5, 6):
                    return path
                if nxt not in path and len(path) < 6:
                    stack.append((nxt, path + [nxt]))
    return None


def stereocentres(component):
    """Ring carbons and exocyclic carbons with 3+ heavy neighbours and an O/N substituent."""
    centres = []
    for name, atom in component["atoms"].items():
        if atom["element"] != "C":
            continue
        neighbours = sorted(b for b in component["bonds"][name] if heavy(component, b))
        hydrogens = [b for b in component["bonds"][name] if not heavy(component, b)]
        if len(neighbours) == 3 and len(hydrogens) == 1 or len(neighbours) == 4:
            if len(set(neighbours)) == len(neighbours):
                centres.append((name, neighbours))
    return centres


def volume(centre, a, b, c):
    u = [a[i] - centre[i] for i in range(3)]
    v = [b[i] - centre[i] for i in range(3)]
    w = [c[i] - centre[i] for i in range(3)]
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0]))


def read_pdb_model(text):
    residues = defaultdict(dict)
    order = []
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        alt = line[16]
        key = (line[21], line[22:26].strip(), line[26].strip(), line[17:20].strip())
        name = line[12:16].strip()
        if name in residues[key] and alt not in (" ", "A", "1"):
            continue
        if key not in residues or not residues[key]:
            order.append(key)
        try:
            residues[key][name] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            pass
    return residues


CIF_TOKEN = re.compile(r"'[^']*'(?=\s|$)|\"[^\"]*\"(?=\s|$)|\S+")


def read_cif_model(text):
    """read_pdb_model for PDBx/mmCIF: the first model of `_atom_site`, author chain/number/insertion/residue name
    (the identifiers GlySys reports for mmCIF input by default)."""
    residues = defaultdict(dict)
    lines = text.splitlines()
    columns, start = [], None
    for index, line in enumerate(lines):
        if line.startswith("_atom_site."):
            columns.append(line.split()[0][len("_atom_site."):])
            start = index + 1
        elif columns:
            break
    col = {name: i for i, name in enumerate(columns)}
    get = lambda f, *names: next((f[col[n]] for n in names if n in col), "?")
    model = None
    for line in lines[start or len(lines):]:
        if not line.startswith(("ATOM", "HETATM")):
            if line.startswith(("#", "_", "loop_")):
                break
            continue
        f = [t[1:-1] if t[:1] in "'\"" else t for t in CIF_TOKEN.findall(line)]
        if len(f) != len(columns):
            continue
        number = get(f, "pdbx_PDB_model_num")
        model = model or number
        if number != model:
            break
        alt = get(f, "label_alt_id")
        insertion = get(f, "pdbx_PDB_ins_code")
        key = (get(f, "auth_asym_id", "label_asym_id"), get(f, "auth_seq_id", "label_seq_id"),
               "" if insertion in (".", "?") else insertion, get(f, "auth_comp_id", "label_comp_id"))
        name = get(f, "auth_atom_id", "label_atom_id")
        if name in residues[key] and alt not in (".", "?", "A", "1"):
            continue
        try:
            residues[key][name] = (float(get(f, "Cartn_x")), float(get(f, "Cartn_y")), float(get(f, "Cartn_z")))
        except ValueError:
            pass
    return residues


def compare_centres(residue_atoms, all_atoms_near, ccd_dep, ccd_glysys):
    """Per-centre signs: deposit vs CCD ideal of the deposited code and of GlySys's reading."""
    rows = []
    for name, neighbours in stereocentres(ccd_dep):
        if name not in residue_atoms or ccd_dep["atoms"][name]["xyz"] is None:
            rows.append({"centre": name, "state": "missing"})
            continue
        deposit_points, ideal_points, missing = [], [], []
        for n in neighbours[:3]:
            ideal = ccd_dep["atoms"][n]["xyz"]
            if n in residue_atoms:
                deposit_points.append(residue_atoms[n])
            elif ccd_dep["atoms"][n]["leaving"]:
                # the leaving O1 is replaced by the bonded atom of another residue
                partner = all_atoms_near(residue_atoms[name], 2.2)  # stretched deposited links (LINK records up to ~2.1 A)
                if partner is None:
                    missing.append(n)
                    continue
                deposit_points.append(partner)
            else:
                missing.append(n)
                continue
            ideal_points.append(ideal)
        if missing or any(p is None for p in ideal_points):
            rows.append({"centre": name, "state": "missing neighbour", "missing": missing})
            continue
        v_dep = volume(residue_atoms[name], *deposit_points)
        v_ref = volume(ccd_dep["atoms"][name]["xyz"], *ideal_points)
        row = {"centre": name, "volume": round(v_dep, 3), "ideal_deposited_code": round(v_ref, 3)}
        if ccd_glysys is not None and name in ccd_glysys["atoms"] and all(n in ccd_glysys["atoms"] for n in neighbours[:3]) \
                and ccd_glysys["atoms"][name]["xyz"] is not None:
            row["ideal_glysys_code"] = round(volume(ccd_glysys["atoms"][name]["xyz"],
                                                    *[ccd_glysys["atoms"][n]["xyz"] for n in neighbours[:3]]), 3)
        row["state"] = "flat" if abs(v_dep) < MIN_VOLUME else ("matches" if (v_dep > 0) == (v_ref > 0) else "inverted")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--cif-dir", help="ID.cif.gz of entries without a PDB-format file")
    parser.add_argument("--ccd-cache", required=True)
    parser.add_argument("--saccharides", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--entries", help="entries.json: restrict to the first --limit-entries of its random order")
    parser.add_argument("--limit-entries", type=int)
    parser.add_argument("--set", choices=["order", "lectins"], help="with --entries: the random-order prefix or the lectin set")
    parser.add_argument("--examples", type=int, default=30)
    args = parser.parse_args()
    table = json.loads(Path(args.saccharides).read_text())
    ccd = Ccd(args.ccd_cache)
    # CCD code for a reading (identity, config, ring, anomer) without O-substituents, for the ideal of GlySys's reading.
    code_for = {}
    for code, row in sorted(table.items()):
        reading = deposited_reading(code, table)
        mods = ((row.get("parsed") or {}).get("modifications") or "")
        if reading and reading[3] and re.fullmatch(r"(NAc|A|N|5Ac|5Gc)?", mods) and row.get("status") in ("REL", None):
            code_for.setdefault(reading, code)
    for preferred in ("NAG", "NDG", "MAN", "BMA", "GAL", "GLA", "GLC", "BGC", "FUC", "FUL", "XYS", "XYP", "SIA", "SLB",
                      "A2G", "NGA", "RAM", "RM4", "ARA", "ARB", "IDR", "GCU", "BDP", "ADA", "GTR", "FRU", "Z9N"):
        reading = deposited_reading(preferred, table)
        if reading:
            code_for[reading] = preferred
    rows_in = [json.loads(l) for l in Path(args.dry).read_text().splitlines() if l.strip()]
    if args.entries:
        entries = json.loads(Path(args.entries).read_text())
        if args.set == "lectins":
            keep = set(entries["lectin_reference_entries"])
        else:
            done = {r["id"] for r in rows_in}
            prefix = []
            for pdb_id in entries["order"]:  # the complete prefix of the random order
                if pdb_id not in done:
                    break
                prefix.append(pdb_id)
            keep = set(prefix[:args.limit_entries] if args.limit_entries else prefix)
        rows_in = [r for r in rows_in if r["id"] in keep]
    out_rows = []
    for entry in rows_in:
        if entry["status"] != "ok":
            continue
        notes = entry["result"]["glycam_residues"]
        if not notes:
            continue
        path = Path(args.pdb_dir) / f"{entry['id']}.pdb.gz"
        if path.exists() or not args.cif_dir:
            model = read_pdb_model(gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace"))
        else:  # an entry without a PDB-format file, prepared from its mmCIF file
            path = Path(args.cif_dir) / f"{entry['id']}.cif.gz"
            model = read_cif_model(gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace"))
        by_key = {}
        for key, atoms in model.items():
            by_key[(key[0], key[1], key[2])] = (key[3], atoms)
        sugar_keys = [k for k in model if k[3] in table]
        anomeric_points = []  # anomeric carbons of every carbohydrate residue (for linkage positions)
        for key in sugar_keys:
            component = ccd.component(key[3])
            if component is None:
                continue
            ring = ring_atoms(component)
            if not ring:
                continue
            for name in ring:
                atom = component["atoms"][name]
                if atom["element"] == "C" and any(component["atoms"][b]["element"] == "O" for b in component["bonds"][name]
                                                  if b in ring) and any(component["atoms"][b]["leaving"] for b in component["bonds"][name]):
                    if name in model[key]:
                        anomeric_points.append((key, model[key][name]))
        all_points = [(key, name, xyz) for key, atoms in model.items() for name, xyz in atoms.items()]
        grid = defaultdict(list)
        for point in all_points:
            grid[tuple(int(math.floor(c / 2.5)) for c in point[2])].append(point)
        for note in notes:
            key3 = (note["chain"], note["number"], note["icode"])
            code = note["name"]
            row = {"entry": entry["id"], "residue": f"{note['chain']}/{code}/{note['number']}{note['icode']}",
                   "code": code, "template": note["template"], "anomer_from_name": note["anomer_from_name"],
                   "rebuilt_o1": note["rebuilt_o1"], "fragments": note["fragments"]}
            g = glycam_reading(note["template"])
            d = deposited_reading(code, table)
            row["glysys"] = list(g[:4]) if g else None
            row["deposited"] = list(d) if d else None
            if g is None:
                row["status"] = "template not in the GLYCAM letter table"
            elif d is None:
                row["status"] = "no CCD carbohydrate symbol for the code"
            else:
                row["identity_agrees"] = g[0] == d[0] and g[1] == d[1] and g[2] == d[2]
                row["anomer_agrees"] = (g[3] == d[3]) if (g[3] and d[3]) else None
                row["status"] = "compared"
            found = by_key.get(key3)
            component = ccd.component(code)
            if found and component and found[0] == code:
                residue_atoms = found[1]
                own = set(residue_atoms)

                def near(point, cutoff, key=(note["chain"], note["number"], note["icode"], code)):
                    best, best_d = None, cutoff
                    cell = tuple(int(math.floor(c / 2.5)) for c in point)
                    nearby = [p for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                              for p in grid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ())]
                    for other_key, other_name, xyz in nearby:
                        if other_key == key or other_name.startswith("H") or other_key[3] in ("HOH", "DOD", "WAT"):
                            continue
                        dist = math.dist(point, xyz)
                        if dist < best_d:
                            best, best_d = xyz, dist
                    return best

                ccd_glysys = None
                if g is not None:
                    implied = code_for.get(tuple(g[:4]))
                    row["glysys_code"] = implied
                    ccd_glysys = ccd.component(implied) if implied else None
                centres = compare_centres(residue_atoms, near, component, ccd_glysys)
                row["centres"] = centres
                inverted = [c["centre"] for c in centres if c["state"] == "inverted"]
                unreadable = [c["centre"] for c in centres if c["state"] in ("flat", "missing", "missing neighbour")]
                row["coordinates_vs_name"] = ("agree" if not inverted and not unreadable else
                                              "contradict" if inverted else "partly unreadable")
                row["inverted_centres"], row["unreadable_centres"] = inverted, unreadable
                if ccd_glysys is not None:
                    vs_glysys = [c for c in centres if "ideal_glysys_code" in c and c["state"] in ("matches", "inverted")]
                    row["coordinates_vs_glysys"] = ("agree" if vs_glysys and all((c["volume"] > 0) == (c["ideal_glysys_code"] > 0) for c in vs_glysys)
                                                    else "contradict" if vs_glysys else "unreadable")
                # deposited linkage positions: ring-substituent O within 1.75 A of another residue's anomeric C
                ring = ring_atoms(component) or []
                positions = set()
                for atom_name, xyz in residue_atoms.items():
                    m = re.fullmatch(r"O(\d)", atom_name)
                    if not m or atom_name in ring:
                        continue
                    for other_key, point in anomeric_points:
                        if other_key[:3] != key3 and math.dist(xyz, point) < 1.75:
                            positions.add(int(m.group(1)))
                row["deposited_linkage_positions"] = sorted(positions)
                if g is not None and g[4] is not None and not note["fragments"]:
                    row["linkage_agrees"] = sorted(g[4]) == sorted(positions)
            out_rows.append(row)
    Path(args.out + ".json").write_text(json.dumps(out_rows, indent=0))
    Path(args.out + ".md").write_text(summary(out_rows, args.examples))
    print(Path(args.out + ".md").read_text())


def verdict(row):
    """Who the coordinates side with, for a residue where GlySys and the name differ."""
    if row.get("coordinates_vs_glysys") == "agree" and row.get("coordinates_vs_name") == "contradict":
        weakest = min((abs(c["volume"]) for c in row.get("centres", []) if c["state"] == "inverted"), default=0.0)
        if weakest < 1.0:
            return "deposited name contradicts the coordinates at a distorted centre (|V| < 1.0 A^3); GlySys follows the coordinates"
        return "deposited name contradicts the coordinates; GlySys follows the coordinates"
    if row.get("coordinates_vs_name") == "agree" and row.get("coordinates_vs_glysys") == "contradict":
        return "GlySys misreading: the coordinates match the deposited name"
    return "undecided (unreadable or missing centres, or neither code matches)"


def summary(rows, examples):
    lines = ["# GlySys carbohydrate reading vs deposited names and coordinates", ""]
    status = Counter(r["status"] for r in rows)
    lines.append(f"Residues: {len(rows)} in {len({r['entry'] for r in rows})} entries; " +
                 ", ".join(f"{k}: {v}" for k, v in status.most_common()))
    compared = [r for r in rows if r["status"] == "compared"]
    if not compared:
        return "\n".join(lines) + "\n"
    ident = sum(1 for r in compared if r["identity_agrees"])
    anomer_rows = [r for r in compared if r["anomer_agrees"] is not None]
    both = sum(1 for r in anomer_rows if r["identity_agrees"] and r["anomer_agrees"])
    lines += ["", f"Identity (parent, D/L, ring) agrees with the deposited name: {ident}/{len(compared)} "
                  f"({100 * ident / len(compared):.2f}%)",
              f"Identity and anomer agree: {both}/{len(anomer_rows)} ({100 * both / len(anomer_rows):.2f}%)"]
    linkage = [r for r in compared if "linkage_agrees" in r]
    if linkage:
        agree = sum(1 for r in linkage if r["linkage_agrees"])
        lines.append(f"Linkage positions (GLYCAM template vs bonded anomeric carbons in the deposit, residues without "
                     f"split substituents): {agree}/{len(linkage)} ({100 * agree / len(linkage):.2f}%)")
    # three-way table on residues whose centres were read here
    lines += ["", "## Coordinates (signed volumes vs CCD ideal geometry) against name and GlySys", "",
              "| coordinates vs deposited name | GlySys = name | GlySys != name |", "|---|---|---|"]
    for state in ("agree", "contradict", "partly unreadable"):
        subset = [r for r in compared if r.get("coordinates_vs_name") == state]
        same = sum(1 for r in subset if r["identity_agrees"] and r["anomer_agrees"] is not False)
        lines.append(f"| {state} | {same} | {len(subset) - same} |")
    disagreements = [r for r in compared if not (r["identity_agrees"] and r["anomer_agrees"] is not False)]
    verdicts = Counter(verdict(r) for r in disagreements)
    lines += ["", f"## Disagreements with the deposited name: {len(disagreements)}", ""]
    for v, n in verdicts.most_common():
        lines.append(f"- {v}: {n}")
    kinds = Counter((r["code"], r["template"][1:], verdict(r)) for r in disagreements)
    lines += ["", "| deposited code | GlySys template | verdict | residues |", "|---|---|---|---|"]
    for (code, template, v), n in kinds.most_common(40):
        lines.append(f"| {code} | {template} | {v} | {n} |")
    missed = [r for r in compared if r.get("coordinates_vs_name") == "contradict" and r["identity_agrees"]
              and r["anomer_agrees"] is not False]
    lines += ["", f"## Coordinates contradict the name but GlySys kept the name: {len(missed)}", ""]
    for r in missed[:15]:
        lines.append(f"- {r['entry']} {r['residue']} -> {r['template']} inverted {r['inverted_centres']} "
                     f"unreadable {r['unreadable_centres']} anomer_from_name={r['anomer_from_name']}")
    lines += ["", f"## First {examples} disagreements, centre by centre", ""]
    for r in disagreements[:examples]:
        lines.append(f"### {r['entry']} {r['residue']}: deposited {r['deposited']} GlySys {r['template']} {r['glysys']} "
                     f"(ideal of {r.get('glysys_code')}) -> {verdict(r)}")
        lines.append("| centre | deposit volume | ideal, deposited code | ideal, GlySys reading | state |")
        lines.append("|---|---|---|---|---|")
        for c in r.get("centres", []):
            lines.append(f"| {c['centre']} | {c.get('volume', '')} | {c.get('ideal_deposited_code', '')} | "
                         f"{c.get('ideal_glysys_code', '')} | {c['state']} {c.get('missing', '')} |")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
