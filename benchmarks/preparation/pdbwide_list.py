#!/usr/bin/env python3
"""List every PDB entry that contains a carbohydrate, with its metadata.

An entry "contains a carbohydrate" when the RCSB search finds in it a
chemical component whose `_chem_comp.type` is one of the wwPDB saccharide
types, or a branched (oligosaccharide) entity. The list, the RCSB metadata
used for the breakdowns (method, dates, resolution, deposited atoms, whether
a PDB-format file exists) and a fixed random processing order are written to
one JSON file. Processing the entries in that order means that whatever
prefix has been run is a uniform random sample of the whole list.

    pdbwide_list.py --out entries.json [--lectins sites.tsv]

`--lectins` adds the PDB entries of the SugarGLIDER reference tier
(`/data/projects/sugarglider/build/sites.tsv`, tier == "reference").
"""
import argparse
import csv
import datetime
import json
import random
import time
import urllib.request

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"
SACCHARIDE_TYPES = ["D-saccharide", "D-saccharide, alpha linking", "D-saccharide, beta linking",
                    "L-saccharide", "L-saccharide, alpha linking", "L-saccharide, beta linking", "saccharide"]
QUERY = {
    "query": {"type": "group", "logical_operator": "or", "nodes": [
        {"type": "terminal", "service": "text",
         "parameters": {"attribute": "chem_comp.type", "operator": "in", "value": SACCHARIDE_TYPES}},
        {"type": "terminal", "service": "text",
         "parameters": {"attribute": "rcsb_entry_info.branched_entity_count", "operator": "greater", "value": 0}},
    ]},
    "return_type": "entry",
    "request_options": {"return_all_hits": True, "results_content_type": ["experimental"]},
}
FIELDS = """rcsb_id exptl { method }
 rcsb_accession_info { deposit_date initial_release_date }
 rcsb_entry_info { deposited_atom_count deposited_model_count resolution_combined polymer_composition
                   branched_entity_count nonpolymer_entity_count }
 pdbx_database_status { pdb_format_compatible }"""
SEED = 20261119


def post(url, payload, attempts=5):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except Exception:  # retry transient network errors
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))


def metadata(ids):
    out = {}
    for start in range(0, len(ids), 300):
        batch = ids[start:start + 300]
        query = "{ entries(entry_ids: %s) { %s } }" % (json.dumps(batch), FIELDS)
        for entry in post(GRAPHQL, {"query": query})["data"]["entries"]:
            info = entry.get("rcsb_entry_info") or {}
            access = entry.get("rcsb_accession_info") or {}
            status = entry.get("pdbx_database_status") or {}
            resolution = info.get("resolution_combined") or []
            out[entry["rcsb_id"]] = {
                "methods": sorted({m["method"] for m in entry.get("exptl") or []}),
                "deposited": (access.get("deposit_date") or "")[:10],
                "released": (access.get("initial_release_date") or "")[:10],
                "atoms": info.get("deposited_atom_count"),
                "models": info.get("deposited_model_count"),
                "resolution": resolution[0] if resolution else None,
                "composition": info.get("polymer_composition"),
                "branched_entities": info.get("branched_entity_count"),
                "nonpolymer_entities": info.get("nonpolymer_entity_count"),
                "pdb_format": status.get("pdb_format_compatible"),
            }
        print(f"metadata {min(start + 300, len(ids))}/{len(ids)}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lectins", help="SugarGLIDER sites.tsv; its reference-tier entries are listed")
    args = parser.parse_args()
    found = post(SEARCH, QUERY)
    ids = sorted({hit["identifier"] for hit in found["result_set"]})
    print(f"RCSB search: {found['total_count']} entries ({len(ids)} identifiers)")
    lectins = []
    if args.lectins:
        with open(args.lectins) as handle:
            lectins = sorted({row["pdb"].upper() for row in csv.DictReader(handle, delimiter="\t")
                              if row["tier"] == "reference"})
        print(f"SugarGLIDER reference tier: {len(lectins)} entries, {len(set(lectins) - set(ids))} not in the search")
    meta = metadata(sorted(set(ids) | set(lectins)))
    order = list(ids)
    random.Random(SEED).shuffle(order)
    payload = {
        "retrieved": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "search_query": QUERY,
        "search_total": found["total_count"],
        "seed": SEED,
        "order": order,
        "lectin_reference_entries": lectins,
        "meta": meta,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=0)
    print(f"wrote {args.out}: {len(order)} entries in random order (seed {SEED}), {len(lectins)} lectin entries")


if __name__ == "__main__":
    main()
