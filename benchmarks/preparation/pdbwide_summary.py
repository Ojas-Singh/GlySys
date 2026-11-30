#!/usr/bin/env python3
"""Tables for the PDB-wide preparation run (pdbwide_run.py).

    pdbwide_summary.py --entries entries.json --results run.jsonl --saccharides saccharides.json --out summary
        [--solvated solvated.jsonl]

Two samples are reported separately:

* the random sample: the longest prefix of the random order in which every
  entry has a result (a uniform random sample of the carbohydrate entries);
* the SugarGLIDER lectin reference entries.

Failures are classified from the GlySys error text (rules in CLASSES, first
match wins). Carbohydrate residues are counted from the input's first model
with the CCD saccharide table; in prepared entries each is parameterized
with GLYCAM (GlySys reports "read from its atoms as GLYCAM ...") or the
generic force field ("small molecule: ... Sage"). Residue names corrected
from the coordinates compare GlySys's GLYCAM reading with the CCD meaning of
the deposited code (carb_check.py has the independent check).
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carb_check import deposited_reading, glycam_reading  # noqa: E402

METALS = {"CA", "MG", "ZN", "MN", "FE", "FE2", "CU", "CU1", "CO", "NI", "CD", "HG", "NA", "K", "SR", "BA", "LI",
          "CS", "RB", "YB", "GD", "TB", "EU", "SM", "LA", "PB", "AL", "GA", "IN", "TL", "AG", "AU", "PT", "PD", "IR"}

CLASSES = [
    ("format: no PDB-format file (mmCIF-only entry)", lambda r, e: r["status"] == "mmcif_only"),
    ("crash (panic)", lambda r, e: r["status"] == "panic"),
    ("timeout (1,800 s)", lambda r, e: r["status"] == "timeout"),
    ("download failed", lambda r, e: r["status"] == "download_failed"),
    ("non-integral charge: a LINK to a metal ion read as a covalent bond (sugar linkage form or Asn/Ser/Thr made NLN/OLS/OLT)",
     lambda r, e: "not within tolerance of an integer" in e and r.get("_metal_linked_sugar")),
    ("carbohydrate: non-integral charge, Asn/Ser/Thr linkage residue whose glycan is not on GLYCAM",
     lambda r, e: "not within tolerance of an integer" in e and r.get("_linkage_only")),
    ("carbohydrate: non-integral charge, other", lambda r, e: "not within tolerance of an integer" in e),
    ("ligand containing a metal or other element outside the generic force field",
     lambda r, e: "covers H, C, N, O" in e or "unknown element" in e),
    ("covalently bound ligand (or unrecognized carbohydrate bonded to another residue)",
     lambda r, e: "covalently bound small molecules are not supported" in e),
    ("incomplete coordinates: polymer residue still missing heavy atoms after --fix", lambda r, e: "is missing heavy atoms" in e),
    ("incomplete coordinates: ligand or carbohydrate missing atoms", lambda r, e: "incomplete ligand" in e),
    ("non-carbohydrate residue taken for a carbohydrate ('too few heavy atoms')",
     lambda r, e: "too few heavy atoms for a carbohydrate" in e),
    ("generic force field: AM1 open-shell molecule", lambda r, e: "closed-shell" in e),
    ("generic force field: AM1 SCF did not converge", lambda r, e: "SCF did not converge" in e),
    ("generic force field: no AM1-BCC bond-charge correction", lambda r, e: "no AM1-BCC bond correction" in e),
    ("no parameter for a bond/angle across force fields (GLYCAM/ff14SB to generic)",
     lambda r, e: re.search(r"no parameter for \w+ atom types \S*s\d+", e) is not None),
    ("no GLYCAM/ff14SB parameter", lambda r, e: "no parameter for" in e),
    ("generic force field: no Sage parameter", lambda r, e: "no Sage" in e),
    ("input atom names do not match the CCD definition", lambda r, e: re.search(r"is not in the \S+ chemical component definition", e) is not None),
    ("CCD definition: bond missing", lambda r, e: "no small-molecule bond" in e),
    ("hydrogens still missing after --fix", lambda r, e: "hydrogens are missing" in e),
    ("terminal OXT not in the residue template", lambda r, e: "OXT is not present" in e),
    ("atoms overlap", lambda r, e: "atoms overlap" in e),
    ("size/format: crabWURCS cannot read GlySys's repaired file (hybrid-36 atom serials)",
     lambda r, e: "failed to parse structure file" in e),
    ("other", lambda r, e: True),
]
RESIDUE = re.compile(r"(?P<chain>[A-Za-z0-9]{0,4})/(?P<name>[A-Z0-9]{1,3})/(?P<number>-?\d+)")


def classify(row):
    error = row.get("error") or ""
    for name, rule in CLASSES:
        if rule(row, error):
            return name
    return "other"


def method(meta):
    methods = (meta or {}).get("methods") or []
    if "X-RAY DIFFRACTION" in methods:
        return "X-ray"
    if "ELECTRON MICROSCOPY" in methods:
        return "cryo-EM"
    if "SOLUTION NMR" in methods or "SOLID-STATE NMR" in methods:
        return "NMR"
    return "other" if methods else "unknown"


def year_bin(meta):
    released = (meta or {}).get("released") or ""
    if not released:
        return "unknown"
    year = int(released[:4])
    if year < 1995:
        return "<1995"
    start = 1995 + 5 * ((year - 1995) // 5)
    return f"{start}-{start + 4}"


def metal_linked_sugars(path, saccharides):
    """(chain, number) of residues with a LINK record to a metal ion."""
    import gzip
    found = set()
    try:
        text = gzip.decompress(Path(path).read_bytes()).decode("utf-8", errors="replace")
    except OSError:
        return found
    for line in text.splitlines():
        if not line.startswith("LINK"):
            continue
        a = (line[21], line[22:26].strip(), line[17:20].strip())
        b = (line[51], line[52:56].strip(), line[47:50].strip())
        if a[2] in METALS and b[2] not in METALS:
            found.add(b[:2])
        if b[2] in METALS and a[2] not in METALS:
            found.add(a[:2])
    return found


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/0"


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]
    return {"n": len(values), "median": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": values[-1],
            "mean": statistics.fmean(values)}


def analyse(rows, saccharides, table, pdb_dir, census=None):
    out = {"entries": len(rows)}
    status = Counter(r["status"] for r in rows)
    out["status"] = dict(status)
    for r in rows:
        if "not within tolerance of an integer" in (r.get("error") or ""):
            linked = metal_linked_sugars(Path(pdb_dir) / f"{r['id']}.pdb.gz", saccharides)
            fractional = [(m.group(1), m.group(2)) for m in re.finditer(r"([A-Za-z0-9]*):(-?\d+)[A-Z]? (\S+) [+-]\d", r["error"])
                          if m.group(3) not in ("ROH", "OME")]  # sugars and NLN/OLS/OLT/OLP
            r["_metal_linked_sugar"] = bool(fractional) and any(f in linked for f in fractional)
            names = [m.group(3) for m in re.finditer(r"([A-Za-z0-9]*):(-?\d+)[A-Z]? (\S+) [+-]\d", r["error"])]
            # every fractional residue is a GLYCAM protein-linkage residue or an aglycone/sugar pair that sums to an integer
            linkage = [n for n in names if n in ("NLN", "OLS", "OLT", "OLP")]
            charges = [float(m.group(4)) for m in re.finditer(r"([A-Za-z0-9]*):(-?\d+)[A-Z]? (\S+) ([+-]\d+\.\d+)", r["error"])
                       if m.group(3) not in ("NLN", "OLS", "OLT", "OLP")]
            r["_linkage_only"] = bool(linkage) and abs(sum(charges) - round(sum(charges))) < 1e-3
    classes = Counter(classify(r) for r in rows if r["status"] != "ok")
    out["failure_classes"] = dict(classes.most_common())
    examples = defaultdict(list)
    for r in rows:
        if r["status"] != "ok":
            examples[classify(r)].append(r["id"])
    out["failure_examples"] = {k: v[:10] for k, v in examples.items()}
    # failures whose culprit residue is a carbohydrate
    culprit = Counter()
    for r in rows:
        if r["status"] in ("error", "panic"):
            error = r.get("error") or ""
            if "not within tolerance of an integer" in error:
                culprit["carbohydrate charge (glycan or its linkage residue)"] += 1
                continue
            m = RESIDUE.search(error)
            culprit["carbohydrate residue named" if m and m.group("name") in saccharides else
                    "other residue named" if m else "no residue named"] += 1
    out["failure_culprit"] = dict(culprit)
    ok = [r for r in rows if r["status"] == "ok"]
    out["prepared"] = len(ok)
    # breakdowns
    kind = lambda r: ("glycoprotein (glycosylation census)" if r["id"] in census else "other carbohydrate entry") \
        if census is not None else "all"
    for key, fn in (("by_method", lambda r: method(r.get("meta"))), ("by_release_year", lambda r: year_bin(r.get("meta"))),
                    ("by_kind", kind)):
        groups = defaultdict(lambda: [0, 0])
        for r in rows:
            g = fn(r)
            groups[g][1] += 1
            groups[g][0] += r["status"] == "ok"
        out[key] = {g: {"prepared": a, "entries": b} for g, (a, b) in sorted(groups.items())}
    # carbohydrate residues
    total_in = sum((r.get("input") or {}).get("saccharide_residues", 0) for r in rows)
    in_ok = sum((r.get("input") or {}).get("saccharide_residues", 0) for r in ok)
    glycam = sum(len(r["result"]["glycam_residues"]) for r in ok)
    sage = sum(sum(1 for s in r["result"]["sage_residues"] if s["saccharide"]) for r in ok)
    out["carbohydrate_residues"] = {
        "in_all_entries_with_pdb_file": total_in, "in_prepared_entries": in_ok,
        "glycam": glycam, "generic_force_field": sage, "in_failed_entries": total_in - in_ok,
        "note": "counts from the first model's residue names (CCD saccharide types); GLYCAM count from GlySys notes"}
    # names corrected from the coordinates
    corrected = Counter()
    kinds = Counter()
    for r in ok:
        for g in r["result"]["glycam_residues"]:
            reading = glycam_reading(g["template"])
            dep = deposited_reading(g["name"], table)
            if reading is None or dep is None:
                corrected["not comparable"] += 1
                continue
            same_identity = reading[:3] == dep[:3]
            same_anomer = reading[3] == dep[3] or reading[3] is None or dep[3] is None
            if same_identity and same_anomer:
                corrected["same as the deposited name"] += 1
            else:
                what = "anomer" if same_identity else "identity"
                corrected[f"{what} differs from the deposited name"] += 1
                kinds[f"{g['name']} -> {g['template'][1:]}"] += 1
            if g["anomer_from_name"]:
                corrected["anomer taken from the name (O1 absent or centre unreadable)"] += 1
    out["names_vs_coordinates"] = dict(corrected)
    out["corrections_by_code"] = dict(kinds.most_common(30))
    # sizes, charges, times
    out["atoms_prepared"] = quantiles([r["result"]["total_atoms"] for r in ok])
    charges = [r["result"]["solute_charge"] for r in ok]
    out["charge_integral_within_1e-6"] = sum(1 for q in charges if abs(q - round(q)) < 1e-6)
    out["net_charge"] = quantiles([round(q) for q in charges])
    out["wall_seconds_ok"] = quantiles([r["seconds"] for r in ok if r.get("seconds") is not None])
    out["cpu_seconds_ok"] = quantiles([r["cpu_seconds"] for r in ok if r.get("cpu_seconds") is not None])
    out["max_rss_mb_ok"] = quantiles([r["max_rss_kb"] / 1024 for r in ok if r.get("max_rss_kb")])
    out["warning_codes"] = dict(sum((Counter(r["result"]["warning_counts"]) for r in ok), Counter()))
    return out


def markdown(name, a):
    lines = [f"## {name}", "", f"Entries: {a['entries']}; prepared: {pct(a['prepared'], a['entries'])}; status {a['status']}", ""]
    lines += ["| failure class | entries | examples |", "|---|---|---|"]
    for cls, n in a["failure_classes"].items():
        lines.append(f"| {cls} | {n} | {' '.join(a['failure_examples'][cls][:6])} |")
    lines += ["", f"Failures naming a residue: {a['failure_culprit']}", "", "| method | prepared |", "|---|---|"]
    for g, v in a["by_method"].items():
        lines.append(f"| {g} | {pct(v['prepared'], v['entries'])} |")
    lines += ["", "| released | prepared |", "|---|---|"]
    for g, v in a["by_release_year"].items():
        lines.append(f"| {g} | {pct(v['prepared'], v['entries'])} |")
    lines += ["", "| entry kind | prepared |", "|---|---|"]
    for g, v in a["by_kind"].items():
        lines.append(f"| {g} | {pct(v['prepared'], v['entries'])} |")
    c = a["carbohydrate_residues"]
    lines += ["", f"Carbohydrate residues (first model): {c['in_all_entries_with_pdb_file']} in entries with a PDB file; "
                  f"{pct(c['in_prepared_entries'], c['in_all_entries_with_pdb_file'])} in prepared entries; of those, GLYCAM "
                  f"{c['glycam']}, generic force field {c['generic_force_field']}.",
              f"Deposited names vs GlySys reading: {a['names_vs_coordinates']}",
              f"Most frequent corrections: {a['corrections_by_code']}", "",
              f"Atoms (prepared, dry): {fmt(a['atoms_prepared'])}",
              f"Net charge integral (|q - round(q)| < 1e-6): {a['charge_integral_within_1e-6']}/{a['prepared']}; net charge {fmt(a['net_charge'])}",
              f"Wall time per prepared entry (s, {a['wall_seconds_ok'].get('n', 0)} entries, 5-7 concurrent jobs on a shared 20-core machine at load 35-90): {fmt(a['wall_seconds_ok'])}",
              f"CPU time per prepared entry (s, user+system): {fmt(a['cpu_seconds_ok'])}",
              f"Peak memory (MB): {fmt(a['max_rss_mb_ok'])}", ""]
    return "\n".join(lines)


def fmt(q):
    if not q:
        return "n/a"
    return ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in q.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--saccharides", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--solvated")
    parser.add_argument("--census", help="glycosylation census entries.csv (column 'entry') for the glycoprotein breakdown")
    args = parser.parse_args()
    entries = json.loads(Path(args.entries).read_text())
    table = json.loads(Path(args.saccharides).read_text())
    saccharides = set(table)
    results = {}
    for line in Path(args.results).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            results[row["id"]] = row
    prefix = []
    for pdb_id in entries["order"]:
        if pdb_id not in results:
            break
        prefix.append(results[pdb_id])
    lectins = [results[i] for i in entries["lectin_reference_entries"] if i in results]
    census = None
    if args.census:
        import csv
        with open(args.census) as handle:
            census = {row["entry"] for row in csv.DictReader(handle)}
    report = {"random_sample": analyse(prefix, saccharides, table, args.pdb_dir, census),
              "lectin_reference": analyse(lectins, saccharides, table, args.pdb_dir, census),
              "population": len(entries["order"]), "search_query": entries["search_query"],
              "retrieved": entries["retrieved"]}
    lines = ["# GlySys `prepare --fix --no-water` on PDB entries with carbohydrates", "",
             f"Population: {len(entries['order'])} entries found by the RCSB search on {entries['retrieved'][:10]} "
             f"(saccharide chemical components or branched entities). Random sample = first {len(prefix)} entries of a "
             f"seeded random order (seed {entries['seed']}), every one run. Lectin set = {len(lectins)} of "
             f"{len(entries['lectin_reference_entries'])} SugarGLIDER reference entries.", "",
             markdown(f"Random sample ({len(prefix)} entries)", report["random_sample"]),
             markdown(f"SugarGLIDER lectin reference entries ({len(lectins)})", report["lectin_reference"])]
    if args.solvated and Path(args.solvated).exists():
        solv = [json.loads(l) for l in Path(args.solvated).read_text().splitlines() if l.strip()]
        ok = [r for r in solv if r["status"] == "ok"]
        report["solvated"] = {"entries": len(solv), "status": dict(Counter(r["status"] for r in solv)),
                              "wall_seconds_ok": quantiles([r["seconds"] for r in ok]),
                              "cpu_seconds_ok": quantiles([r["cpu_seconds"] for r in ok if r.get("cpu_seconds")]),
                              "atoms_ok": quantiles([r["result"]["total_atoms"] for r in ok]),
                              "max_rss_mb_ok": quantiles([r["max_rss_kb"] / 1024 for r in ok if r.get("max_rss_kb")])}
        s = report["solvated"]
        lines += [f"## Solvated (TIP3P, 0.15 M NaCl, defaults) on the first {len(solv)} entries of the random order", "",
                  f"Status {s['status']}", f"Wall time (s): {fmt(s['wall_seconds_ok'])}",
                  f"CPU time (s): {fmt(s['cpu_seconds_ok'])}", f"Atoms: {fmt(s['atoms_ok'])}",
                  f"Peak memory (MB): {fmt(s['max_rss_mb_ok'])}", ""]
    Path(args.out + ".json").write_text(json.dumps(report, indent=1))
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
