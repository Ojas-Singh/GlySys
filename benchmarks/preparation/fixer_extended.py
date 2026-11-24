#!/usr/bin/env python3
"""The structure-repair benchmark (benchmarks/fixer) on ~300 entries, with an independent clash score.

    fixer_extended.py sample --out sample.json [--per-category 30]
    fixer_extended.py run --sample sample.json --out DIR --glysys BIN --ccd-cache DIR --python PY --probe PROBE [--workers 3]
    fixer_extended.py summarize --sample sample.json --out DIR

Sample: for each category of benchmarks/fixer/cases.json an RCSB search
(QUERIES below) returns every matching entry; the list is shuffled with a
fixed seed and the first --per-category entries that have a PDB-format file
and are not among the 30 original cases are taken. The 30 original cases are
added, so the set is 30 + 10 x per-category.

Both tools run their full repair exactly as benchmarks/fixer does: GlySys
`glysysbuilder fix` (defaults: pH 7, modified residues replaced, water and
heterogens kept; missing residues: `internal` by default since the D28
change, `--glysys-args "--missing-residues all"` models terminal tails too,
as PDBFixer and the original benchmark do) and PDBFixer via
benchmarks/fixer/pdbfixer_reference.py (findMissingResidues,
replaceNonstandardResidues, addMissingAtoms, addMissingHydrogens(7.0)), here
in a local Python with OpenMM 8.6.1 / PDBFixer 1.12 instead of the Cookbook
container. Each tool has 900 s per entry.

Every output is scored by (1) the repository's own metrics
(benchmarks/fixer/run_benchmark.py `evaluate`) and (2) an independent
MolProbity-style clashscore computed with the Richardson lab's `probe`
(2.27, built from github.com/rlabduke/probe): `probe -u -q -mc -het -once
-NOVDWOUT "not water" "not water"`, counting unique atom pairs with a bad
overlap (>= 0.4 A, probe type "bo") per 1,000 non-water atoms, hydrogens as
the tool placed them (no Reduce step), with nuclear-position radii
(-NUClear; both tools build nuclear X-H lengths) and, for reference, probe's
default electron-cloud radii.
"""
import argparse
import gzip
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXER = HERE.parent / "fixer"
SEED = 20261119
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"


def text(attribute, operator, value):
    return {"type": "terminal", "service": "text", "parameters": {"attribute": attribute, "operator": operator, "value": value}}


def all_of(*nodes):
    return {"type": "group", "logical_operator": "and", "nodes": list(nodes)}


XRAY = text("exptl.method", "exact_match", "X-RAY DIFFRACTION")
PROTEIN = text("rcsb_entry_info.polymer_entity_count_protein", "greater", 0)
QUERIES = {
    "clean": all_of(XRAY, PROTEIN, text("rcsb_entry_info.resolution_combined", "less_or_equal", 2.0),
                    text("rcsb_entry_info.nonpolymer_entity_count", "equals", 0),
                    text("rcsb_entry_info.polymer_entity_count_nucleic_acid", "equals", 0),
                    text("rcsb_entry_info.deposited_atom_count", "less", 10000)),
    "altloc": all_of(XRAY, PROTEIN, text("rcsb_entry_info.resolution_combined", "less_or_equal", 1.0)),
    "nmr": all_of(text("exptl.method", "exact_match", "SOLUTION NMR"), PROTEIN,
                  text("rcsb_entry_info.polymer_entity_count_nucleic_acid", "equals", 0)),
    "modified": all_of(PROTEIN, {"type": "terminal", "service": "text_chem", "parameters": {
        "attribute": "rcsb_chem_comp_container_identifiers.comp_id", "operator": "in",
        "value": ["MSE", "SEP", "TPO", "PTR", "PCA", "KCX", "CSO", "CME", "HYP", "MLY", "LLP", "CSD", "OCS", "M3L",
                  "ALY", "CSS", "SCH", "CAS", "SNC", "NEP", "HIC", "MLZ", "TYS", "FME"]}}),
    "ligand": all_of(XRAY, PROTEIN, text("rcsb_nonpolymer_entity_annotation.type", "exact_match", "SUBJECT_OF_INVESTIGATION")),
    "metal": all_of(PROTEIN, text("rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", "in",
                                  ["ZN", "FE", "FE2", "CU", "CU1", "MN", "CO", "NI"])),
    "nucleic": text("rcsb_entry_info.polymer_entity_count_nucleic_acid", "greater", 0),
    "glycan": all_of(PROTEIN, text("rcsb_entry_info.branched_entity_count", "greater", 0)),
    "insertion": all_of(PROTEIN, text("struct_keywords.pdbx_keywords", "contains_phrase", "IMMUNE SYSTEM")),
    "large": all_of(PROTEIN, text("rcsb_entry_info.deposited_atom_count", "range",
                                  {"from": 30000, "to": 99999, "include_lower": True, "include_upper": True})),
}


def post(url, payload):
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def search(node):
    node = json.loads(json.dumps(node))

    def clean(n):  # "exists" takes no value
        if n["type"] == "terminal" and n["parameters"]["operator"] == "exists" and n["parameters"].get("value") is None:
            n["parameters"].pop("value", None)
        for child in n.get("nodes", []):
            clean(child)
    clean(node)
    result = post(SEARCH, {"query": node, "return_type": "entry",
                           "request_options": {"return_all_hits": True, "results_content_type": ["experimental"]}})
    return sorted(hit["identifier"] for hit in result.get("result_set", []))


def pdb_format(ids):
    out = {}
    for start in range(0, len(ids), 300):
        batch = ids[start:start + 300]
        query = "{ entries(entry_ids: %s) { rcsb_id pdbx_database_status { pdb_format_compatible } } }" % json.dumps(batch)
        for entry in post(GRAPHQL, {"query": query})["data"]["entries"]:
            out[entry["rcsb_id"]] = (entry.get("pdbx_database_status") or {}).get("pdb_format_compatible") == "Y"
    return out


def sample(args):
    original = json.loads((FIXER / "cases.json").read_text())["cases"]
    taken = {case["id"] for case in original}
    cases = [{**case, "set": "original"} for case in original]
    counts = {}
    for category, node in QUERIES.items():
        ids = search(node)
        counts[category] = len(ids)
        random.Random(f"{SEED}-{category}").shuffle(ids)
        chosen = []
        for start in range(0, len(ids), 120):
            batch = [i for i in ids[start:start + 120] if i not in taken]
            fmt = pdb_format(batch)
            for pdb_id in batch:
                if fmt.get(pdb_id) and len(chosen) < args.per_category:
                    chosen.append(pdb_id)
                    taken.add(pdb_id)
            if len(chosen) >= args.per_category:
                break
        cases += [{"id": pdb_id, "category": category, "set": "drawn"} for pdb_id in chosen]
        print(f"{category}: {len(ids)} matching entries, {len(chosen)} drawn", flush=True)
    Path(args.out).write_text(json.dumps({"seed": SEED, "queries": QUERIES, "matching": counts, "cases": cases}, indent=1))
    print(f"{len(cases)} cases -> {args.out}")


def run(command, stdin=None, timeout=900):
    started = time.time()
    process = subprocess.Popen(command, stdin=subprocess.PIPE if stdin is not None else None, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = process.communicate(input=stdin, timeout=timeout)
        return process.returncode, out, err, time.time() - started
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return -1, "", f"timed out after {timeout}s", time.time() - started


def clashscore(probe, pdb_text):
    """MolProbity-style clashscore with probe: unique bad-overlap atom pairs per 1,000 non-water atoms.

    `clashscore` uses probe's nuclear-position radii (-NUClear), which match the
    nuclear X-H lengths both tools build; `clashscore_ecloud` is probe's default
    (electron-cloud radii, MolProbity's default for Reduce-built hydrogens)."""
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as handle:
        handle.write(pdb_text)
        path = handle.name
    atoms = sum(1 for line in pdb_text.splitlines() if line.startswith(("ATOM  ", "HETATM")) and line[17:20] not in ("HOH", "WAT", "DOD"))
    result = {"ok": True, "atoms": atoms}
    try:
        for key, extra in (("clashscore", ["-NUClear"]), ("clashscore_ecloud", [])):
            code, out, err, _ = run([probe, "-u", "-q", "-mc", "-het", "-once", "-NOVDWOUT"] + extra +
                                    ["not water", "not water", path], timeout=900)
            if code != 0:
                return {"ok": False, "error": (err.strip().splitlines() or ["probe failed"])[-1][:300]}
            pairs = set()
            for line in out.splitlines():
                fields = line.split(":")
                if len(fields) > 4 and fields[2] == "bo":
                    pairs.add(tuple(sorted((fields[3], fields[4]))))
            result[key] = round(1000 * len(pairs) / max(atoms, 1), 3)
            result[key.replace("clashscore", "bad_overlaps")] = len(pairs)
    finally:
        os.unlink(path)
    return result


def hydrogen_bond_lengths(pdb_text):
    """X-H distances (each hydrogen to the nearest heavy atom of its residue): median, max, count > 1.15 A."""
    import math
    from collections import defaultdict
    residues = defaultdict(lambda: ([], []))
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line[17:20] not in ("HOH", "WAT", "DOD"):
            element = (line[76:78].strip() if len(line) >= 78 else "") or line[12:16].strip()[:1]
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            residues[(line[21], line[22:27])][0 if element.upper() in ("H", "D") else 1].append(xyz)
    lengths = []
    for hydrogens, heavy in residues.values():
        for h in hydrogens:
            if heavy:
                lengths.append(min(math.dist(h, x) for x in heavy))
    if not lengths:
        return {"n": 0}
    lengths.sort()
    return {"n": len(lengths), "median": round(lengths[len(lengths) // 2], 4), "max": round(lengths[-1], 4),
            "over_1.15": sum(1 for x in lengths if x > 1.15)}


def run_case(job):
    case, args = job
    sys.path.insert(0, str(FIXER))
    from run_benchmark import evaluate  # the repository's own scorer
    cache = Path(args["cache"])
    path = cache / f"{case['id']}.pdb.gz"
    if not path.exists():
        with urllib.request.urlopen(f"https://files.rcsb.org/download/{case['id']}.pdb.gz", timeout=300) as response:
            path.write_bytes(response.read())
    pdb = gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")
    row = {**case, "input": evaluate(pdb), "input_clashscore": clashscore(args["probe"], pdb)}
    keep = Path(args["out"]) / "outputs"
    for tool in args.get("tools") or ("pdbfixer", "glysys"):
        if tool == "pdbfixer":
            script = (FIXER / "pdbfixer_reference.py").read_text()
            code, out, err, seconds = run([args["python"], "-c", script], stdin=json.dumps({"mode": "fix", "pdb": pdb}),
                                          timeout=args["timeout"])
            if code == 0 and out.strip():
                result = json.loads(out)
            else:
                result = {"ok": False, "error": (err or out).strip()[-600:] or f"exit {code}"}
            result["wall_seconds"] = round(seconds, 3)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                source, output, report = Path(tmp, "in.pdb"), Path(tmp, "out.pdb"), Path(tmp, "report.json")
                source.write_text(pdb)
                code, out, err, seconds = run([args["glysys"], "fix", str(source), "--output", str(output), "--report",
                                               str(report), "--ccd-cache", args["ccd_cache"], "--offline"]
                                              + list(args.get("glysys_args") or []), timeout=args["timeout"])
                if code == 0 and output.exists():
                    result = {"ok": True, "pdb": output.read_text(), "seconds": round(seconds, 3)}
                elif code == 0 and output.with_suffix(".cif").exists():
                    # PDB format cannot hold the repaired structure: GlySys wrote mmCIF, which the PDB-text scorers
                    # (evaluate, probe) cannot read; the repair counts, its scores are left out.
                    result = {"ok": True, "output_format": "mmcif", "seconds": round(seconds, 3),
                              "notice": (out.strip() + " " + err.strip()).strip()[-600:]}
                else:
                    lines = [l for l in err.splitlines() if l.startswith("Error:")]
                    result = {"ok": False, "error": (lines[-1] if lines else (err.strip().splitlines() or [f"exit {code}"])[-1])[:600],
                              "panic": "panicked at" in err}
                result["wall_seconds"] = round(seconds, 3)
        entry = {k: v for k, v in result.items() if k != "pdb"}
        if result.get("ok") and "pdb" in result:
            entry["output"] = evaluate(result["pdb"])
            entry["clashscore"] = clashscore(args["probe"], result["pdb"])
            entry["x_h_lengths"] = hydrogen_bond_lengths(result["pdb"])
            (keep / tool).mkdir(parents=True, exist_ok=True)
            (keep / tool / f"{case['id']}.pdb.gz").write_bytes(gzip.compress(result["pdb"].encode()))
        row[tool] = entry
    return row


def run_all(args):
    cases = json.loads(Path(args.sample).read_text())["cases"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    done = {json.loads(l)["id"] for l in results.read_text().splitlines()} if results.exists() else set()
    shared = {"cache": args.cache, "out": str(out), "glysys": args.glysys, "ccd_cache": args.ccd_cache,
              "python": args.python, "probe": args.probe, "timeout": args.timeout,
              "glysys_args": args.glysys_args.split() if args.glysys_args else [], "tools": args.tools}
    todo = [case for case in cases if case["id"] not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, results.open("a") as sink:
        futures = [pool.submit(run_case, (case, shared)) for case in todo]
        for n, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except Exception as error:  # record and continue
                print(f"case failed in the harness: {error}", flush=True)
                continue
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(f"{n}/{len(todo)} {row['id']} {row['category']} " + " ".join(
                f"{tool}={'ok' if row[tool].get('ok') else 'FAIL'}" for tool in ("pdbfixer", "glysys") if tool in row), flush=True)


NUCLEAR_XH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}


def normalize_xh(pdb_text):
    """Every hydrogen moved along its bond to the standard nuclear X-H length (parent = nearest heavy atom of its
    residue). Applied to both tools' outputs alike, it separates where a hydrogen points from how long its bond is."""
    import math
    from collections import defaultdict
    lines = pdb_text.splitlines()
    heavy = defaultdict(list)
    for i, line in enumerate(lines):
        if line.startswith(("ATOM  ", "HETATM")):
            element = (line[76:78].strip() if len(line) >= 78 else "") or line[12:16].strip()[:1]
            if element.upper() not in ("H", "D"):
                heavy[(line[21], line[22:27])].append((element.upper(), (float(line[30:38]), float(line[38:46]), float(line[46:54]))))
    out = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            element = (line[76:78].strip() if len(line) >= 78 else "") or line[12:16].strip()[:1]
            if element.upper() in ("H", "D") and heavy[(line[21], line[22:27])]:
                h = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                parent_element, parent = min(heavy[(line[21], line[22:27])], key=lambda a: math.dist(a[1], h))
                d = math.dist(parent, h)
                target = NUCLEAR_XH.get(parent_element)
                if target and 0.5 < d < 1.5:
                    new = tuple(parent[k] + (h[k] - parent[k]) * target / d for k in range(3))
                    line = f"{line[:30]}{new[0]:8.3f}{new[1]:8.3f}{new[2]:8.3f}{line[54:]}"
        out.append(line)
    return "\n".join(out) + "\n"


def rescore(args):
    """Clashscore of every kept output after X-H normalization (both tools)."""
    out = Path(args.out)
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    results = out / "rescore_xh.jsonl"
    done = {json.loads(l)["id"] for l in results.read_text().splitlines()} if results.exists() else set()
    with results.open("a") as sink:
        for row in rows:
            if row["id"] in done:
                continue
            entry = {"id": row["id"]}
            for tool in ("pdbfixer", "glysys"):
                path = out / "outputs" / tool / f"{row['id']}.pdb.gz"
                if row.get(tool, {}).get("ok") and path.exists():
                    entry[tool] = clashscore(args.probe, normalize_xh(gzip.decompress(path.read_bytes()).decode()))
            sink.write(json.dumps(entry) + "\n")
            sink.flush()


def summarize(args):
    cases = json.loads(Path(args.sample).read_text())
    rows = [json.loads(l) for l in (Path(args.out) / "results.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:  # a run limited by --tools
        for tool in ("pdbfixer", "glysys"):
            r.setdefault(tool, {"ok": False, "error": "not run (--tools)"})
    lines = ["# Structure repair on the extended set: GlySys `fix` vs PDBFixer", "",
             f"{len(rows)} of {len(cases['cases'])} cases finished. Category queries matched: {cases['matching']}", ""]
    lines += ["| category | n | PDBFixer ok | GlySys ok | both ok | clashscore median (input / PDBFixer / GlySys, both ok) | "
              "H clashes <1.5 A total (PDBFixer / GlySys) | heavy clashes total (PDBFixer / GlySys) | time median s (PDBFixer / GlySys) |",
              "|---|---|---|---|---|---|---|---|---|"]
    categories = sorted({r["category"] for r in rows})
    summary = {}
    for category in categories + ["all"]:
        subset = [r for r in rows if category == "all" or r["category"] == category]
        both = [r for r in subset if r["pdbfixer"].get("ok") and r["glysys"].get("ok")
                and r["pdbfixer"].get("clashscore", {}).get("ok") and r["glysys"].get("clashscore", {}).get("ok")]
        med = lambda xs: round(statistics.median(xs), 2) if xs else None
        s = {"n": len(subset), "pdbfixer_ok": sum(1 for r in subset if r["pdbfixer"].get("ok")),
             "glysys_ok": sum(1 for r in subset if r["glysys"].get("ok")), "both_ok": len(both),
             "clashscore_median": [med([r["input_clashscore"]["clashscore"] for r in both if r["input_clashscore"].get("ok")]),
                                   med([r["pdbfixer"]["clashscore"]["clashscore"] for r in both]),
                                   med([r["glysys"]["clashscore"]["clashscore"] for r in both])],
             "glysys_lower_clashscore": sum(1 for r in both if r["glysys"]["clashscore"]["clashscore"] < r["pdbfixer"]["clashscore"]["clashscore"]),
             "pdbfixer_lower_clashscore": sum(1 for r in both if r["glysys"]["clashscore"]["clashscore"] > r["pdbfixer"]["clashscore"]["clashscore"]),
             "h_clashes": [sum(r["pdbfixer"]["output"]["hydrogen_clashes"] for r in both), sum(r["glysys"]["output"]["hydrogen_clashes"] for r in both)],
             "heavy_clashes": [sum(r["pdbfixer"]["output"]["heavy_clashes"] for r in both), sum(r["glysys"]["output"]["heavy_clashes"] for r in both)],
             "seconds_median": [med([r["pdbfixer"].get("seconds") or r["pdbfixer"]["wall_seconds"] for r in both]),
                                med([r["glysys"].get("seconds") or r["glysys"]["wall_seconds"] for r in both])],
             "seconds_total_both_ok": [round(sum(r["pdbfixer"].get("seconds") or r["pdbfixer"]["wall_seconds"] for r in both), 1),
                                       round(sum(r["glysys"].get("seconds") or r["glysys"]["wall_seconds"] for r in both), 1)]}
        summary[category] = s
        lines.append(f"| {category} | {s['n']} | {s['pdbfixer_ok']} | {s['glysys_ok']} | {s['both_ok']} | "
                     f"{' / '.join(str(x) for x in s['clashscore_median'])} | {s['h_clashes'][0]} / {s['h_clashes'][1]} | "
                     f"{s['heavy_clashes'][0]} / {s['heavy_clashes'][1]} | {s['seconds_median'][0]} / {s['seconds_median'][1]} |")
    rescored = Path(args.out, "rescore_xh.jsonl")
    if rescored.exists():
        norm = {json.loads(l)["id"]: json.loads(l) for l in rescored.read_text().splitlines() if l.strip()}
        lines += ["", "Clashscore after setting every X-H bond to its nuclear length (C-H 1.09, N-H 1.01, O-H 0.96, S-H 1.34 A) "
                      "in both tools' outputs (PDBFixer 1.12 with OpenMM 8.6.1 writes X-H of about 1.19 A):", "",
                  "| category | n (both ok) | median PDBFixer | median GlySys | GlySys lower / PDBFixer lower |", "|---|---|---|---|---|"]
        for category in categories + ["all"]:
            pairs = [(norm[r["id"]]["pdbfixer"]["clashscore"], norm[r["id"]]["glysys"]["clashscore"]) for r in rows
                     if (category == "all" or r["category"] == category) and r["id"] in norm
                     and (norm[r["id"]].get("pdbfixer") or {}).get("ok") and (norm[r["id"]].get("glysys") or {}).get("ok")]
            if pairs:
                summary[category]["clashscore_xh_normalized_median"] = [statistics.median(p for p, _ in pairs), statistics.median(g for _, g in pairs)]
                lines.append(f"| {category} | {len(pairs)} | {statistics.median(p for p, _ in pairs):.2f} | {statistics.median(g for _, g in pairs):.2f} | "
                             f"{sum(1 for p, g in pairs if g < p)} / {sum(1 for p, g in pairs if p < g)} |")
    a = summary["all"]
    lines += ["", f"Clashscore lower with GlySys in {a['glysys_lower_clashscore']} and with PDBFixer in "
                  f"{a['pdbfixer_lower_clashscore']} of {a['both_ok']} entries both repaired. Total time on those: "
                  f"PDBFixer {a['seconds_total_both_ok'][0]} s, GlySys {a['seconds_total_both_ok'][1]} s (shared machine).", "",
              "## Failures", ""]
    for r in rows:
        for tool in ("pdbfixer", "glysys"):
            if not r[tool].get("ok"):
                lines.append(f"- {r['id']} ({r['category']}) {tool}: {(r[tool].get('error') or '')[:300]}"
                             + (" [PANIC]" if r[tool].get("panic") else ""))
    Path(args.out, "summary.json").write_text(json.dumps(summary, indent=1))
    Path(args.out, "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--per-category", type=int, default=30)
    r = sub.add_parser("run")
    r.add_argument("--sample", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--glysys", required=True)
    r.add_argument("--ccd-cache", required=True)
    r.add_argument("--python", required=True, help="Python with OpenMM and PDBFixer")
    r.add_argument("--probe", required=True)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--timeout", type=float, default=900)
    r.add_argument("--glysys-args", default="", help="extra options for `glysysbuilder fix`, e.g. '--missing-residues all'")
    r.add_argument("--tools", nargs="+", choices=["pdbfixer", "glysys"], help="run only these tools (default both)")
    m = sub.add_parser("summarize")
    m.add_argument("--sample", required=True)
    m.add_argument("--out", required=True)
    q = sub.add_parser("rescore")
    q.add_argument("--out", required=True)
    q.add_argument("--probe", required=True)
    args = parser.parse_args()
    {"sample": sample, "run": run_all, "summarize": summarize, "rescore": rescore}[args.command](args)


if __name__ == "__main__":
    main()
