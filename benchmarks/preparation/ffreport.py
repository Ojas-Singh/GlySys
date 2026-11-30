#!/usr/bin/env python3
"""Summarize ffparity comparisons: ffreport.py RUNS_DIR COMBO [COMBO ...] > report.md (and report.json)."""
import json, statistics, sys
from collections import Counter
from pathlib import Path

runs = Path(sys.argv[1])
combos = sys.argv[2:]
TERMS = ["bond", "angle", "torsion", "torsion_proper", "torsion_improper", "cmap", "elec_14", "lj_14",
         "elec_nonbonded", "lj_nonbonded", "total"]
out, summary = [], {}
out.append("# GlySys vs tleap: protein force field x water model\n")
for combo in combos:
    rows = [json.loads(p.read_text()) for p in sorted((runs / combo).glob("*/comparison.json"))]
    status = Counter(r["status"] for r in rows)
    compared = [r for r in rows if r["status"] == "compared"]
    kinds = Counter(r["kind"] for r in compared)
    s = {"systems": len(rows), "status": dict(status), "compared_by_kind": dict(kinds)}
    out.append(f"## {combo}\n")
    out.append(f"Systems {len(rows)}: " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())) +
               "; compared by kind: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + "\n")
    if compared:
        atoms = [r["comparison"]["atoms"][0] for r in compared]
        s["atoms"] = {"min": min(atoms), "median": statistics.median(atoms), "max": max(atoms), "sum": sum(atoms)}
        c = lambda r: r["comparison"]
        checks = {
            "residue names equal": sum(1 for r in compared if c(r)["residues_equal"]),
            "max |dq| = 0": sum(1 for r in compared if c(r)["charge_max_abs_diff"] == 0.0),
            "max |dq| <= 1e-6": sum(1 for r in compared if c(r)["charge_max_abs_diff"] <= 1e-6),
            "atom types identical": sum(1 for r in compared if c(r)["atom_types_differ"] == 0),
            "LJ Rmin/eps identical (<=1e-9)": sum(1 for r in compared if c(r)["lj_rmin_max_abs_diff"] <= 1e-9 and c(r)["lj_epsilon_max_abs_diff"] <= 1e-9),
            "masses identical": sum(1 for r in compared if c(r)["mass_max_abs_diff"] == 0.0),
            "atomic numbers identical": sum(1 for r in compared if c(r)["atomic_number_differ"] == 0),
            "term counts equal (atoms, bonds, angles, dihedrals, CMAP, CMAP types, extra points)":
                sum(1 for r in compared if c(r)["counts_glysys"] == c(r)["counts_tleap"]),
            "OpenMM particles/virtual sites/CMAP torsions/maps equal":
                sum(1 for r in compared if c(r)["openmm_counts_glysys"] == c(r)["openmm_counts_tleap"]),
        }
        for term in ("bonds", "angles", "propers", "impropers", "cmaps"):
            checks[f"{term}: same set and parameters"] = sum(
                1 for r in compared if not (c(r)[term]["only_glysys"] or c(r)[term]["only_tleap"] or c(r)[term]["parameters_differ"]))
        s["checks"] = checks
        out.append("| check | systems |\n|---|---|")
        out += [f"| {k} | {v}/{len(compared)} |" for k, v in checks.items()]
        out.append("")
        tot = {k: sum(c(r)["counts_glysys"][k] for r in compared) for k in compared[0]["comparison"]["counts_glysys"]}
        s["totals"] = tot
        out.append("Totals over compared systems: " + ", ".join(f"{k} {v:,}" for k, v in tot.items()) + "\n")
        maxdiff = {t: max((max(c(r)[t]["max_abs_diff"]) if c(r)[t]["max_abs_diff"] else 0.0) for r in compared)
                   for t in ("bonds", "angles", "propers", "impropers", "cmaps")}
        s["largest_parameter_difference"] = maxdiff
        out.append("Largest bonded parameter difference (k, equilibrium/phase): " +
                   ", ".join(f"{k} {v:.3g}" for k, v in maxdiff.items()) + "\n")
        order = sum(c(r)["impropers"].get("atom_order_differs", 0) for r in compared)
        s["impropers_with_other_atom_order"] = order
        out.append(f"Impropers with another outer-atom order than tleap (D8, prep-bench): {order:,} in "
                   f"{sum(1 for r in compared if c(r)['impropers'].get('atom_order_differs', 0))} systems\n")
        out.append("| term | median abs diff (kcal/mol) | max abs diff | max relative | systems > 1e-6 |\n|---|---|---|---|---|")
        s["energy"] = {}
        for term in TERMS:
            vals = [(c(r)["energy_abs_diff"].get(term), abs(c(r)["energy_tleap"].get(term, 0.0)), r["name"])
                    for r in compared if term in c(r)["energy_abs_diff"]]
            if not vals:
                continue
            d = [v[0] for v in vals]
            rel = max(v[0] / max(v[1], 1e-12) for v in vals)
            worst = max(vals)[2]
            s["energy"][term] = {"n": len(d), "median": statistics.median(d), "max": max(d), "max_relative": rel,
                                 "worst_system": worst, "over_1e-6": sum(1 for x in d if x > 1e-6)}
            out.append(f"| {term} | {statistics.median(d):.3g} | {max(d):.3g} ({worst}) | {rel:.3g} | {sum(1 for x in d if x > 1e-6)}/{len(d)} |")
        out.append("")
    others = [r for r in rows if r["status"] != "compared"]
    if others:
        s["not_compared"] = [(r["name"], r["status"], r.get("error")) for r in others]
        out.append("Not compared: " + "; ".join(f"{r['name']} {r['status']} {r.get('error') or ''}" for r in others) + "\n")
    summary[combo] = s
print("\n".join(out))
Path(str(runs) + "_report.json").write_text(json.dumps(summary, indent=1))
