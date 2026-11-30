#!/usr/bin/env python3
"""List the PDB entries with a C-mannosylated (C-glycosylated) tryptophan, through the RCSB search API.

    cman_survey.py candidates --out DIR      # RCSB search -> DIR/candidates.json
    cman_survey.py verify --out DIR          # header mmCIF of each candidate -> DIR/entries.json (struct_conn TRP CD1 - C1)
    cman_survey.py coordinates --out DIR     # coordinates of every candidate (needs gemmi): TRP CD1 within 1.9 A of a C1, record or not
    cman_survey.py run --out DIR --glysys BIN --ccd-cache DIR   # prepare --fix --no-water on every entry of DIR/final_list.json
    cman_survey.py fetch --out DIR           # the coordinate files (PDB format when it exists, else mmCIF) of the verified entries

candidates: entries that hold a polymer entity of a UniProt entry with a "C-linked (Man)" glycosylation feature
(UniProtKB search, xrefs to RCSB entries by accession) and a non-polymer entity, plus every entry with a non-polymer MAN or BMA (checked by its connections only), plus the entries with the sequence motif W-x(2)-[WC]
and a MAN or BMA component, plus the entries the RCSB full-text search returns for "tryptophan C-mannosylation", "C-mannosylated tryptophan", "C-mannosyl tryptophan".
verify: `_struct_conn` of each candidate's header file (files.rcsb.org/header/ID.cif): a covalent connection between
the CD1 of a TRP and the C1 of a non-polymer (any component name: MAN, BMA, GLYCAM or CHARMM names too).
Only polymer-or-sugar codes, no coordinates, no sequences, leave the machine; the requests carry entry ids.
"""
import argparse, concurrent.futures, json, re, urllib.parse, urllib.request
from pathlib import Path

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def post(query):
    req = urllib.request.Request(SEARCH, data=json.dumps(query).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=180))


def candidates(out):
    out.mkdir(parents=True, exist_ok=True)
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
        "query": '(ft_carbohyd:"C-linked (Man)") AND (database:pdb)', "fields": "accession", "format": "tsv", "size": "500"})
    accessions = urllib.request.urlopen(url, timeout=120).read().decode().split("\n")[1:]
    accessions = [a.strip() for a in accessions if a.strip()]
    ids = {}
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "operator": "in", "value": accessions}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater", "value": 0}}]},
         "return_type": "entry", "request_options": {"return_all_hits": True}}
    for hit in post(q)["result_set"]:
        ids.setdefault(hit["identifier"], []).append("uniprot C-linked (Man)")
    for text in ["tryptophan C-mannosylation", "C-mannosylated tryptophan", "C-mannosyl tryptophan"]:
        q = {"query": {"type": "terminal", "service": "full_text", "parameters": {"value": text}},
             "return_type": "entry", "request_options": {"return_all_hits": True}}
        for hit in post(q)["result_set"]:
            ids.setdefault(hit["identifier"], []).append("text: " + text)
    # the sequence motif of the C-mannosylation site, W-x-x-W/C, in an entry with a mannose component
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "seqmotif", "parameters": {"value": "W-x(2)-[WC]", "pattern_type": "prosite", "sequence_type": "protein"}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", "operator": "in", "value": ["MAN", "BMA"]}}]},
         "return_type": "entry", "request_options": {"return_all_hits": True}}
    for hit in post(q)["result_set"]:
        ids.setdefault(hit["identifier"], []).append("sequence motif W-x(2)-[WC] with MAN or BMA")
    # every entry with a mannose as a separate (non-polymer) entity: a C-linked sugar is one, checked by its connections only
    q = {"query": {"type": "terminal", "service": "text", "parameters": {
        "attribute": "rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", "operator": "in", "value": ["MAN", "BMA"]}},
         "return_type": "entry", "request_options": {"return_all_hits": True}}
    for hit in post(q)["result_set"]:
        ids.setdefault(hit["identifier"], []).append("non-polymer MAN or BMA")
    (out / "candidates.json").write_text(json.dumps({"uniprot_accessions": accessions, "entries": ids}, indent=1))
    print(len(accessions), "UniProt entries,", len(ids), "candidate PDB entries")


def struct_conn(text):
    """(comp1, atom1, comp2, atom2, type) for every row of _struct_conn of a CIF text (no gemmi needed)."""
    rows = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j, tags = i + 1, []
            while j < len(lines) and lines[j].startswith("_"):
                tags.append(lines[j].strip())
                j += 1
            if tags and tags[0].startswith("_struct_conn."):
                want = {t.split(".", 1)[1]: k for k, t in enumerate(tags)}
                block = []
                while j < len(lines) and not lines[j].startswith(("loop_", "_", "#")):
                    block.append(lines[j])
                    j += 1
                for row in block:
                    f = row.split()
                    if len(f) == len(tags):
                        rows.append(tuple(f[want[k]] for k in ("ptnr1_label_comp_id", "ptnr1_label_atom_id", "ptnr1_auth_asym_id",
                                                                 "ptnr1_auth_seq_id", "ptnr2_label_comp_id", "ptnr2_label_atom_id",
                                                                 "ptnr2_auth_asym_id", "ptnr2_auth_seq_id", "conn_type_id")))
                return rows
            i = j
        else:
            i += 1
    return rows


def header(entry):
    url = f"https://files.rcsb.org/header/{entry}.cif"
    for attempt in range(3):
        try:
            return urllib.request.urlopen(url, timeout=120).read().decode()
        except Exception:
            pass
    return None


def verify(out):
    cand = json.loads((out / "candidates.json").read_text())["entries"]
    result = {}

    def one(entry):
        text = header(entry)
        if text is None:
            return entry, None
        sites = []
        for c1, a1, ch1, n1, c2, a2, ch2, n2, kind in struct_conn(text):
            for t, s in (((c1, a1, ch1, n1), (c2, a2, ch2, n2)), ((c2, a2, ch2, n2), (c1, a1, ch1, n1))):
                if t[0] == "TRP" and t[1] == "CD1" and s[1] == "C1" and kind == "covale":
                    sites.append({"trp": f"{t[2]}/{t[3]}", "sugar": f"{s[2]}/{s[3]}", "sugar_name": s[0]})
        return entry, sites

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for entry, sites in pool.map(one, sorted(cand)):
            result[entry] = sites
    verified = {k: v for k, v in result.items() if v}
    failed = [k for k, v in result.items() if v is None]
    (out / "entries.json").write_text(json.dumps({"verified": verified, "header_failed": failed, "checked": len(result)}, indent=1))
    print(f"{len(verified)} of {len(result)} candidates have a TRP CD1 - C1 covalent connection; {len(failed)} headers failed")
    from collections import Counter
    print(Counter(s["sugar_name"] for v in verified.values() for s in v))


def coordinates(out):
    """Entries whose coordinates put a TRP CD1 within 1.9 A of the C1 of another residue (a C-C bond is 1.5 A), connection
    record or not: the candidates' files are fetched into DIR/files (PDB format when it exists, else mmCIF)."""
    import gemmi
    cand = {k: v for k, v in json.loads((out / "candidates.json").read_text())["entries"].items()
            if v != ["non-polymer MAN or BMA"]}   # the broad route is checked by connections only
    fetch_entries(out, sorted(cand))
    found = {}
    for entry in sorted(cand):
        path = next((out / "files" / f"{entry}.{ext}" for ext in ("pdb", "cif") if (out / "files" / f"{entry}.{ext}").exists()), None)
        if path is None:
            continue
        try:
            structure = gemmi.read_structure(str(path))
        except Exception:
            continue
        structure.setup_entities()
        model = structure[0]
        search = gemmi.NeighborSearch(model, structure.cell, 3).populate()
        sites = []
        for chain in model:
            for residue in chain:
                if residue.name != "TRP":
                    continue
                cd1 = residue.find_atom("CD1", "*")
                if cd1 is None:
                    continue
                for mark in search.find_atoms(cd1.pos, "\0", radius=1.9):
                    cra = mark.to_cra(model)
                    if cra.atom.name == "C1" and cra.residue.name != "TRP":
                        d = cd1.pos.dist(cra.atom.pos)
                        sites.append({"trp": f"{chain.name}/{residue.seqid.num}", "sugar": f"{cra.chain.name}/{cra.residue.seqid.num}",
                                      "sugar_name": cra.residue.name, "distance": round(d, 2)})
        if sites:
            found[entry] = sites
    (out / "entries_by_coordinates.json").write_text(json.dumps(found, indent=1))
    print(f"{len(found)} entries have a TRP CD1 within 1.9 A of the C1 of another residue")
    from collections import Counter
    print(Counter(s["sugar_name"] for v in found.values() for s in v))


def fetch_entries(out, entries):
    (out / "files").mkdir(exist_ok=True)
    import concurrent.futures
    def one(entry):
        for ext, url in (("pdb", f"https://files.rcsb.org/download/{entry}.pdb"), ("cif", f"https://files.rcsb.org/download/{entry}.cif")):
            path = out / "files" / f"{entry}.{ext}"
            if path.exists():
                return
            try:
                data = urllib.request.urlopen(url, timeout=180).read()
            except Exception:
                continue
            path.write_bytes(data)
            return
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(one, entries))


def fetch(out):
    entries = json.loads((out / "entries.json").read_text())["verified"]
    (out / "files").mkdir(exist_ok=True)
    for entry in sorted(entries):
        for ext, url in (("pdb", f"https://files.rcsb.org/download/{entry}.pdb"), ("cif", f"https://files.rcsb.org/download/{entry}.cif")):
            path = out / "files" / f"{entry}.{ext}"
            if path.exists():
                break
            try:
                data = urllib.request.urlopen(url, timeout=180).read()
            except Exception:
                continue
            path.write_bytes(data)
            break


def run(out, glysys, ccd_cache, extra):
    """`glysysbuilder prepare ENTRY --fix --no-water` on each verified entry: status, seconds and the refusal."""
    import subprocess, time
    entries = json.loads((out / "final_list.json").read_text())
    rows = []
    (out / "runs").mkdir(exist_ok=True)
    for entry in entries:
        path = next((out / "files" / f"{entry}.{ext}" for ext in ("pdb", "cif") if (out / "files" / f"{entry}.{ext}").exists()), None)
        target = out / "runs" / entry
        if target.exists():
            import shutil
            shutil.rmtree(target)
        started = time.time()
        command = [glysys, "prepare", str(path), "--fix", "--no-water", "-o", str(target), "--ccd-cache", ccd_cache, "--offline"] + extra
        done = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        row = {"entry": entry, "file": path.name, "exit": done.returncode, "seconds": round(time.time() - started, 1),
               "error": (done.stderr.strip().splitlines() or [""])[-1] if done.returncode else None}
        if done.returncode == 0:
            manifest = json.loads((target / "manifest.json").read_text())
            row["atoms"] = manifest["total_atoms"]
            row["solute_charge"] = manifest["solute_charge"]
            row["c_glycosylated_sites"] = sum(1 for w in manifest["warnings"] if w["code"] == "glycan_name_normalized" and "C-mannosylated" in w["message"])
            row["small_molecules"] = sum(1 for w in manifest["warnings"] if w["code"] == "small_molecule_parameterized")
        rows.append(row)
        print(entry, row["exit"], row.get("c_glycosylated_sites"), row["error"] or "", flush=True)
    (out / "runs.json").write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "verify", "coordinates", "fetch", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--glysys")
    ap.add_argument("--ccd-cache")
    ap.add_argument("extra", nargs="*", help="further options for `prepare`")
    a = ap.parse_args()
    if a.cmd == "run":
        return run(Path(a.out), a.glysys, a.ccd_cache, a.extra)
    {"candidates": candidates, "verify": verify, "coordinates": coordinates, "fetch": fetch}[a.cmd](Path(a.out))


if __name__ == "__main__":
    main()
