#!/usr/bin/env python3
"""Final PDB-wide tables: one run of pdbwide_run.py (PDB-format entries from their PDB file, entries without one
from their mmCIF file, --cif-dir) compared with the earlier runs on the same entries.

    pdbwide_final.py --entries entries.json --saccharides saccharides.json --pdb-dir PDB --census entries.csv \
        --final dry.jsonl [--solvated solvated.jsonl] \
        --run NAME=PATH ...            # earlier pdbwide_run.py result files (same rows), oldest first
        --io-mmcif PATH                # prep-io equiv_run.py results of the mmCIF-only entries (variant cif)
        --io-pdb PATH ...              # other prep-io equiv_run.py results (variants pdb / cif)
        --out PREFIX

Samples as in pdbwide_summary.py: the random sample is the prefix of the seeded random order that the final run
covers (5,137 entries), the lectin set the SugarGLIDER reference entries. Each is split by input format (PDB-format
file, or mmCIF only). Failure classes: the messages of the preparation-chemistry work first (NEW_CLASSES), then the
benchmark's own rules (pdbwide_summary.CLASSES); first match.

Regressions: entries an earlier run prepared (any --run, the prep-io mmCIF-only run, or a prep-io PDB-file run) that
the final run did not; each is listed with both outcomes for an individual explanation. Among entries prepared by
both the last --run and the final run, changes of atom count or rounded charge are listed too.

Carbohydrate residues (first model, CCD saccharide types): in prepared entries each input residue is GLYCAM (GlySys's
"read from its atoms as GLYCAM" note), a saccharide parameterized with the generic force field, or not in the
system (removed by the repair: alternate copies, duplicates); residues of entries that were not prepared are counted
as rejected with their entry.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdbwide_summary import CLASSES, analyse, method, year_bin  # noqa: E402

NEW_CLASSES = [
    ("free amino acid (both termini): no ff14SB template", lambda r, e: "bonded to no other residue of a chain" in e),
    ("glycan bonded to an amino acid without a GLYCAM linkage residue",
     lambda r, e: "is not supported: GLYCAM06j-1 links glycans to" in e),
    ("heavy atoms overlap (two copies of one group / broken geometry)",
     lambda r, e: re.search(r"atoms \S+ \S+ and \S+ \S+ overlap|overlap at full occupancy", e) is not None),
    ("monatomic ion without TIP3P parameters or template",
     lambda r, e: "no TIP3P ion parameters" in e or "without an Amber ion template" in e),
    ("carbohydrate incomplete (name defines atoms the residue lacks)",
     lambda r, e: "not read as a GLYCAM carbohydrate (incomplete" in e),
    ("carbohydrate GLYCAM lacks / not readable, then generic FF failed",
     lambda r, e: "not read as a GLYCAM carbohydrate" in e),
]


def classify(row):
    error = row.get("error") or ""
    for name, rule in NEW_CLASSES + CLASSES:
        if rule(row, error):
            return name
    return "other"


def load_rows(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def load_io(path, command="prepare_fix"):
    """prep-io equiv_run.py rows -> {(id, variant): (ok, error, solute_atoms, charge)}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("command") != command:
            continue
        summary = row.get("summary") or {}
        out[(row["id"], row["variant"])] = {"ok": row.get("exit") == 0, "error": row.get("error") or "",
                                            "atoms": row.get("total_atoms", summary.get("total_atoms")),
                                            "charge": row.get("solute_charge", summary.get("solute_charge"))}
    return out


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/0"


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]
    return {"n": len(values), "min": values[0], "median": pick(0.5), "p90": pick(0.9), "p99": pick(0.99),
            "max": values[-1], "mean": statistics.fmean(values), "sum": sum(values)}


def fmt(q):
    if not q:
        return "n/a"
    return ", ".join(f"{k} {v:.6g}" if isinstance(v, float) else f"{k} {v}" for k, v in q.items())


def fmt_of(row):
    if row.get("format"):
        return row["format"]
    return "mmcif" if row.get("status") == "mmcif_only" else "pdb"


def residues_table(rows, saccharides):
    """Carbohydrate residues of the input (first model) by fate."""
    t = Counter()
    for r in rows:
        n = (r.get("input") or {}).get("saccharide_residues", 0)
        t["input residues"] += n
        if r["status"] == "ok":
            g = sum(1 for x in r["result"]["glycam_residues"] if x["name"] in saccharides)
            other = len(r["result"]["glycam_residues"]) - g
            s = sum(1 for x in r["result"]["sage_residues"] if x["saccharide"])
            t["in prepared entries"] += n
            t["GLYCAM"] += g
            t["generic force field (Sage + AM1-BCC)"] += s
            t["in prepared entries, not in the system (removed by the repair: alternate copies, duplicates)"] += n - g - s
            t["also read as GLYCAM: residues whose CCD code is not a saccharide type"] += other
        else:
            t["in entries not prepared (rejected with the entry)"] += n
    return dict(t)


def warnings_table(rows):
    entries, count = Counter(), Counter()
    for r in rows:
        if r["status"] != "ok":
            continue
        for code, n in (r["result"].get("warning_counts") or {}).items():
            entries[code] += 1
            count[code] += n
    return {code: {"entries": entries[code], "warnings": count[code]} for code in sorted(entries)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entries", required=True)
    p.add_argument("--saccharides", required=True)
    p.add_argument("--pdb-dir", required=True)
    p.add_argument("--census", required=True)
    p.add_argument("--final", required=True)
    p.add_argument("--final-name", default="final")
    p.add_argument("--solvated")
    p.add_argument("--run", nargs="*", default=[], help="NAME=PATH of earlier pdbwide_run.py results, oldest first")
    p.add_argument("--io-mmcif", help="prep-io equiv_run.py results for the mmCIF-only entries")
    p.add_argument("--io-mmcif-name", default="prep-io")
    p.add_argument("--io-pdb", nargs="*", default=[], help="NAME=PATH of prep-io equiv_run.py results (variant pdb used)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    entries = json.loads(Path(a.entries).read_text())
    table = json.loads(Path(a.saccharides).read_text())
    saccharides = set(table)
    with open(a.census) as handle:
        census = {row["entry"] for row in csv.DictReader(handle)}
    final = load_rows(a.final)
    runs = [(name, load_rows(path)) for name, path in (x.split("=", 1) for x in a.run)]
    io_mmcif = load_io(a.io_mmcif) if a.io_mmcif else {}
    io_pdb = [(name, load_io(path)) for name, path in (x.split("=", 1) for x in a.io_pdb)]

    prefix = []
    for pdb_id in entries["order"]:
        if pdb_id not in final:
            break
        prefix.append(pdb_id)
    sets = {"random sample": prefix, "lectin set": [i for i in entries["lectin_reference_entries"] if i in final]}
    report = {"final": a.final_name, "runs": [n for n, _ in runs], "sets": {}}
    md = [f"# PDB-wide preparation, final binary ({a.final_name})", "",
          f"Population {len(entries['order'])} RCSB carbohydrate entries ({entries['retrieved'][:10]}); random sample = "
          f"first {len(prefix)} of the seeded random order (seed {entries['seed']}); lectin set = "
          f"{len(sets['lectin set'])} of {len(entries['lectin_reference_entries'])} SugarGLIDER reference entries. Command "
          f"per entry: `glysysbuilder prepare ID.pdb|ID.cif --fix --no-water -o OUT --ccd-cache CCD --offline` "
          f"(PDB-format file when the RCSB has one, else the mmCIF file).", ""]

    for set_name, ids in sets.items():
        rows = [final[i] for i in ids]
        s = {"entries": len(rows)}
        by_format = defaultdict(list)
        for r in rows:
            by_format[fmt_of(r)].append(r)
        s["status"] = dict(Counter(r["status"] for r in rows))
        s["prepared"] = sum(r["status"] == "ok" for r in rows)
        s["by_format"] = {f: {"entries": len(v), "prepared": sum(r["status"] == "ok" for r in v)} for f, v in sorted(by_format.items())}
        # three-way history
        history = []
        for name, old in runs:
            have = [i for i in ids if i in old]
            ok = sum(old[i]["status"] == "ok" for i in have)
            pdbonly = [i for i in have if fmt_of(final[i]) == "pdb"]
            history.append({"run": name, "entries_with_result": len(have), "prepared": ok,
                            "prepared_pdb_format": sum(old[i]["status"] == "ok" for i in pdbonly),
                            "pdb_format_entries": len(pdbonly),
                            "mmcif_only_status": dict(Counter(old[i]["status"] for i in have if fmt_of(final[i]) == "mmcif"))})
        mm = [i for i in ids if fmt_of(final[i]) == "mmcif"]
        io_ok = [i for i in mm if io_mmcif.get((i, "cif"), {}).get("ok")]
        history.append({"run": f"{a.io_mmcif_name} (mmCIF-only entries)", "entries_with_result": sum((i, "cif") in io_mmcif for i in mm),
                        "prepared": len(io_ok)})
        s["history"] = history
        # failure taxonomy
        fails = [r for r in rows if r["status"] != "ok"]
        classes = Counter(classify(r) for r in fails)
        examples = defaultdict(list)
        for r in fails:
            examples[classify(r)].append(r["id"])
        s["failure_classes"] = dict(classes.most_common())
        s["failure_classes_by_format"] = {f: dict(Counter(classify(r) for r in v if r["status"] != "ok").most_common())
                                          for f, v in by_format.items()}
        s["failure_examples"] = {k: v[:12] for k, v in examples.items()}
        s["other_errors"] = {r["id"]: r.get("error") for r in fails if classify(r) == "other"}
        # breakdowns
        for key, fn in (("by_method", lambda r: method(r.get("meta"))), ("by_release_year", lambda r: year_bin(r.get("meta"))),
                        ("by_kind", lambda r: "glycoprotein (glycosylation census)" if r["id"] in census else "other carbohydrate entry")):
            groups = defaultdict(lambda: [0, 0])
            for r in rows:
                groups[fn(r)][1] += 1
                groups[fn(r)][0] += r["status"] == "ok"
            s[key] = {g: {"prepared": x, "entries": n} for g, (x, n) in sorted(groups.items())}
        s["carbohydrate_residues"] = residues_table(rows, saccharides)
        s["carbohydrate_residues_by_format"] = {f: residues_table(v, saccharides) for f, v in sorted(by_format.items())}
        ok = [r for r in rows if r["status"] == "ok"]
        s["atoms_prepared"] = quantiles([r["result"]["total_atoms"] for r in ok])
        s["atoms_prepared_by_format"] = {f: quantiles([r["result"]["total_atoms"] for r in v if r["status"] == "ok"])
                                         for f, v in sorted(by_format.items())}
        s["prepared_over_99999_atoms"] = sum(r["result"]["total_atoms"] > 99999 for r in ok)
        edges = [0, 1000, 5000, 10000, 20000, 50000, 100000, 200000, None]
        s["size_bins_prepared_dry_atoms"] = {f"{lo}-{hi - 1 if hi else ''}": sum(1 for r in ok if r["result"]["total_atoms"] >= lo
                                                                              and (hi is None or r["result"]["total_atoms"] < hi))
                                             for lo, hi in zip(edges, edges[1:])}
        s["largest_prepared"] = [{"id": r["id"], "atoms": r["result"]["total_atoms"], "format": fmt_of(r),
                                  "method": method(r.get("meta")), "cpu_seconds": r.get("cpu_seconds"),
                                  "max_rss_mb": round(r["max_rss_kb"] / 1024, 1) if r.get("max_rss_kb") else None}
                                 for r in sorted(ok, key=lambda r: -r["result"]["total_atoms"]) if r["result"]["total_atoms"] > 99999]
        in_edges = [0, 2000, 5000, 10000, 20000, 50000, None]
        s["prepared_by_input_atoms"] = {f"{lo}-{hi - 1 if hi else ''}": {
            "entries": sum(1 for r in rows if r.get("input") and r["input"]["atoms_model1"] >= lo and (hi is None or r["input"]["atoms_model1"] < hi)),
            "prepared": sum(1 for r in ok if r["input"]["atoms_model1"] >= lo and (hi is None or r["input"]["atoms_model1"] < hi))}
            for lo, hi in zip(in_edges, in_edges[1:])}
        offs = [abs(r["result"]["solute_charge"] - round(r["result"]["solute_charge"])) for r in ok]
        s["charge_offset"] = {"within_1e-6": sum(o <= 1e-6 for o in offs), "within_1e-4": sum(o <= 1e-4 for o in offs),
                              "within_1e-3": sum(o <= 1e-3 for o in offs), "max": max(offs) if offs else None,
                              "over_1e-6": {r["id"]: r["result"]["solute_charge"] for r, o in zip(ok, offs) if o > 1e-6}}
        s["cpu_seconds_ok"] = quantiles([r["cpu_seconds"] for r in ok if r.get("cpu_seconds") is not None])
        s["wall_seconds_ok"] = quantiles([r["seconds"] for r in ok if r.get("seconds") is not None])
        s["max_rss_mb_ok"] = quantiles([r["max_rss_kb"] / 1024 for r in ok if r.get("max_rss_kb")])
        s["cpu_seconds_all"] = quantiles([r["cpu_seconds"] for r in rows if r.get("cpu_seconds") is not None])
        s["max_rss_mb_all"] = quantiles([r["max_rss_kb"] / 1024 for r in rows if r.get("max_rss_kb")])
        s["warnings"] = warnings_table(rows)
        # benchmark's own summary (pdbwide_summary.analyse) for the record: name corrections etc.
        own = analyse([dict(r) for r in rows], saccharides, table, a.pdb_dir, census)
        s["names_vs_coordinates"] = own["names_vs_coordinates"]
        s["corrections_by_code"] = own["corrections_by_code"]
        s["benchmark_failure_classes"] = own["failure_classes"]
        # regressions: prepared by an earlier run, not now
        regress = {}
        for name, old in runs:
            for i in ids:
                if old.get(i, {}).get("status") == "ok" and final[i]["status"] != "ok":
                    regress.setdefault(i, {"prepared_by": [], "error_now": final[i].get("error")})["prepared_by"].append(name)
        for i in mm:
            if io_mmcif.get((i, "cif"), {}).get("ok") and final[i]["status"] != "ok":
                regress.setdefault(i, {"prepared_by": [], "error_now": final[i].get("error")})["prepared_by"].append(
                    f"{a.io_mmcif_name} mmCIF")
        for name, io in io_pdb:
            for i in ids:
                variant = "pdb" if fmt_of(final[i]) == "pdb" else "cif"
                if io.get((i, variant), {}).get("ok") and final[i]["status"] != "ok":
                    regress.setdefault(i, {"prepared_by": [], "error_now": final[i].get("error")})["prepared_by"].append(
                        f"{name} ({variant})")
        s["regressions"] = regress
        # gains over the last run
        if runs:
            last_name, last = runs[-1]
            s["gained_over_" + last_name] = [i for i in ids if i in last and last[i]["status"] != "ok" and final[i]["status"] == "ok"
                                             and fmt_of(final[i]) == "pdb"]
            changed = {}
            for i in ids:
                o, n = last.get(i), final[i]
                if o and o["status"] == "ok" and n["status"] == "ok":
                    oa, na = o["result"]["total_atoms"], n["result"]["total_atoms"]
                    oq, nq = round(o["result"]["solute_charge"]), round(n["result"]["solute_charge"])
                    og, ng = len(o["result"]["glycam_residues"]), len(n["result"]["glycam_residues"])
                    if (oa, oq, og) != (na, nq, ng):
                        changed[i] = {"atoms": [oa, na], "charge": [oq, nq], "glycam_residues": [og, ng]}
            s["changed_vs_" + last_name] = changed
        mm_ok = [i for i in mm if final[i]["status"] == "ok"]
        s["mmcif_vs_io"] = {"io_ok_final_ok": sum(1 for i in mm_ok if io_mmcif.get((i, "cif"), {}).get("ok")),
                            "io_error_final_ok": [i for i in mm_ok if (i, "cif") in io_mmcif and not io_mmcif[(i, "cif")]["ok"]],
                            "no_io_result": [i for i in mm if (i, "cif") not in io_mmcif],
                            "atom_count_differs": {i: [io_mmcif[(i, "cif")]["atoms"], final[i]["result"]["total_atoms"]]
                                                   for i in mm_ok if io_mmcif.get((i, "cif"), {}).get("ok")
                                                   and io_mmcif[(i, "cif")]["atoms"] != final[i]["result"]["total_atoms"]},
                            "charge_differs": {i: [io_mmcif[(i, "cif")]["charge"], final[i]["result"]["solute_charge"]]
                                               for i in mm_ok if io_mmcif.get((i, "cif"), {}).get("ok")
                                               and round(io_mmcif[(i, "cif")]["charge"]) != round(final[i]["result"]["solute_charge"])}}
        report["sets"][set_name] = s

        # markdown
        md += [f"## {set_name}: {len(rows)} entries", "",
               f"- prepared: {pct(s['prepared'], len(rows))}; " + "; ".join(
                   f"{f}: {pct(v['prepared'], v['entries'])}" for f, v in s["by_format"].items()),
               f"- status: {s['status']}", ""]
        md += ["| run | prepared (all entries) | PDB-format entries prepared | mmCIF-only entries |", "|---|---|---|---|"]
        for h in history:
            if "pdb_format_entries" in h:
                md.append(f"| {h['run']} | {pct(h['prepared'], len(rows))} | {pct(h['prepared_pdb_format'], h['pdb_format_entries'])} | {h['mmcif_only_status']} |")
            else:
                md.append(f"| {h['run']} | | | {h['prepared']}/{h['entries_with_result']} prepared |")
        md.append(f"| {a.final_name} | {pct(s['prepared'], len(rows))} | {pct(s['by_format'].get('pdb', {}).get('prepared', 0), s['by_format'].get('pdb', {}).get('entries', 0))} | "
                  f"{pct(s['by_format'].get('mmcif', {}).get('prepared', 0), s['by_format'].get('mmcif', {}).get('entries', 0))} |")
        md += ["", "| failure class (first match) | entries | % of set | PDB-format | mmCIF-only | examples |", "|---|---|---|---|---|---|"]
        for cls, n in classes.most_common():
            md.append(f"| {cls} | {n} | {100 * n / len(rows):.1f} | {s['failure_classes_by_format'].get('pdb', {}).get(cls, 0)} | "
                      f"{s['failure_classes_by_format'].get('mmcif', {}).get(cls, 0)} | {' '.join(examples[cls][:8])} |")
        md += ["", "| method | prepared |", "|---|---|"] + [f"| {g} | {pct(v['prepared'], v['entries'])} |" for g, v in s["by_method"].items()]
        md += ["", "| released | prepared |", "|---|---|"] + [f"| {g} | {pct(v['prepared'], v['entries'])} |" for g, v in s["by_release_year"].items()]
        md += ["", "| entry kind | prepared |", "|---|---|"] + [f"| {g} | {pct(v['prepared'], v['entries'])} |" for g, v in s["by_kind"].items()]
        md += ["", "Carbohydrate residues (first model of the input, CCD saccharide types):", ""]
        md += ["| | all | PDB-format | mmCIF-only |", "|---|---|---|---|"]
        for k in s["carbohydrate_residues"]:
            md.append(f"| {k} | {s['carbohydrate_residues'][k]} | {s['carbohydrate_residues_by_format'].get('pdb', {}).get(k, 0)} | "
                      f"{s['carbohydrate_residues_by_format'].get('mmcif', {}).get(k, 0)} |")
        md += ["", f"Deposited names vs GlySys reading (prepared GLYCAM residues): {s['names_vs_coordinates']}",
               f"Most frequent corrections: {s['corrections_by_code']}", "",
               f"Atoms (prepared, dry): {fmt(s['atoms_prepared'])}"]
        for f, q in s["atoms_prepared_by_format"].items():
            md.append(f"  - {f}: {fmt(q)}")
        md += [f"Prepared dry systems by atom count: {s['size_bins_prepared_dry_atoms']}",
               f"Prepared / entries by deposited atoms (model 1): {s['prepared_by_input_atoms']}",
               f"Prepared systems above 99,999 atoms: {s['prepared_over_99999_atoms']}: " + ", ".join(
                   f"{x['id']} {x['atoms']} ({x['format']}, {x['method']}, {x['cpu_seconds']} s CPU, {x['max_rss_mb']} MB)" for x in s["largest_prepared"]),
               f"Net charge |q - round(q)|: <= 1e-6 in {s['charge_offset']['within_1e-6']}/{s['prepared']}, <= 1e-4 in "
               f"{s['charge_offset']['within_1e-4']}, <= 1e-3 in {s['charge_offset']['within_1e-3']}; max {s['charge_offset']['max']}; "
               f"over 1e-6: {s['charge_offset']['over_1e-6']}",
               f"CPU time per prepared entry (s, user+system): {fmt(s['cpu_seconds_ok'])}",
               f"Wall time per prepared entry (s, concurrent jobs on a shared machine): {fmt(s['wall_seconds_ok'])}",
               f"Peak RSS per prepared entry (MB): {fmt(s['max_rss_mb_ok'])}",
               f"CPU time, every entry run (s): {fmt(s['cpu_seconds_all'])}; peak RSS every entry (MB): {fmt(s['max_rss_mb_all'])}", "",
               "Warnings in prepared entries (entries / warnings): " + ", ".join(
                   f"{k} {v['entries']}/{v['warnings']}" for k, v in s["warnings"].items()), ""]
        md += [f"Regressions (prepared by an earlier run, not now): {len(regress)}", ""]
        for i, v in regress.items():
            md.append(f"- {i} [{', '.join(v['prepared_by'])}]: {(v['error_now'] or '')[:300]}")
        if runs:
            md += ["", f"Gained over {runs[-1][0]} (PDB-format entries): {len(s['gained_over_' + runs[-1][0]])}",
                   f"Prepared by both {runs[-1][0]} and {a.final_name} with another atom count, rounded charge or GLYCAM residue count: "
                   f"{len(s['changed_vs_' + runs[-1][0]])}", ""]
            for i, v in list(s["changed_vs_" + runs[-1][0]].items())[:80]:
                md.append(f"- {i}: {v}")
        md += ["", f"mmCIF-only entries vs {a.io_mmcif_name}: both prepared {s['mmcif_vs_io']['io_ok_final_ok']}; "
                   f"{a.io_mmcif_name} error -> now prepared {s['mmcif_vs_io']['io_error_final_ok']}; no {a.io_mmcif_name} result "
                   f"{len(s['mmcif_vs_io']['no_io_result'])}; atom count differs {s['mmcif_vs_io']['atom_count_differs']}; rounded charge "
                   f"differs {s['mmcif_vs_io']['charge_differs']}", ""]
        if s["other_errors"]:
            md += ["Errors in no class:", ""] + [f"- {i}: {(e or '')[:300]}" for i, e in s["other_errors"].items()] + [""]

    if a.solvated and Path(a.solvated).exists():
        solv = load_rows(a.solvated)
        ids = [i for i in entries["order"][:500] if i in solv]
        rows = [solv[i] for i in ids]
        ok = [r for r in rows if r["status"] == "ok"]
        same = sum(1 for r in rows if final.get(r["id"], {}).get("status") == r["status"])
        diff = {r["id"]: [final.get(r["id"], {}).get("status"), r["status"], (r.get("error") or "")[:200]]
                for r in rows if final.get(r["id"], {}).get("status") != r["status"]}
        s = {"entries": len(rows), "status": dict(Counter(r["status"] for r in rows)),
             "by_format": {f: {"entries": sum(fmt_of(r) == f for r in rows), "prepared": sum(fmt_of(r) == f for r in ok)}
                           for f in ("pdb", "mmcif")},
             "same_outcome_as_dry": same, "differs_from_dry": diff,
             "atoms": quantiles([r["result"]["total_atoms"] for r in ok]),
             "waters": quantiles([r["result"]["waters"] or 0 for r in ok]),
             "wall_seconds": quantiles([r["seconds"] for r in ok]),
             "cpu_seconds": quantiles([r["cpu_seconds"] for r in ok if r.get("cpu_seconds") is not None]),
             "max_rss_mb": quantiles([r["max_rss_kb"] / 1024 for r in ok if r.get("max_rss_kb")]),
             "charge_after_ions_within_1e-6": sum(1 for r in ok if abs(r["result"]["solute_charge"] - round(r["result"]["solute_charge"])) <= 1e-6)}
        report["solvated"] = s
        md += [f"## Solvated, first {len(rows)} entries of the random order (`prepare --fix`, defaults: TIP3P, 0.15 M NaCl)", "",
               f"- status {s['status']}; by format {s['by_format']}; same outcome as the dry run: {same}/{len(rows)}; differs: {diff}",
               f"- atoms: {fmt(s['atoms'])}", f"- wall s: {fmt(s['wall_seconds'])}", f"- CPU s: {fmt(s['cpu_seconds'])}",
               f"- peak RSS MB: {fmt(s['max_rss_mb'])}", ""]
    Path(a.out + ".json").write_text(json.dumps(report, indent=1))
    Path(a.out + ".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
