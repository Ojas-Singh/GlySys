#!/usr/bin/env python3
"""Remove metal-coordination LINK and CONECT records from a PDB file.

    strip_metal_links.py IN.pdb[.gz] OUT.pdb

A PDB LINK record does not say whether it is a covalent bond or metal
coordination; mmCIF `_struct_conn` does (`metalc`). This writes the PDB file
without the LINK records whose partner is a metal atom and without CONECT
pairs that involve a metal atom, i.e. the connectivity GlySys reads from the
entry's mmCIF file. Prints the number of LINK records removed.
"""
import gzip
import sys

METALS = {
    "LI", "NA", "K", "RB", "CS", "BE", "MG", "CA", "SR", "BA", "AL", "GA", "IN", "TL", "SN", "PB", "BI",
    "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "Y", "ZR", "NB", "MO", "TC", "RU", "RH",
    "PD", "AG", "CD", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "LA", "CE", "PR", "ND", "SM",
    "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "U",
}


def main():
    source, target = sys.argv[1], sys.argv[2]
    opener = gzip.open if source.endswith(".gz") else open
    with opener(source, "rt", errors="replace") as handle:
        lines = handle.read().splitlines()
    metal_keys, metal_serials = set(), set()
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")) and line[76:78].strip().upper() in METALS:
            metal_keys.add((line[12:16].strip(), line[17:20].strip(), line[21], line[22:27]))
            metal_serials.add(line[6:11].strip())
    out, removed = [], 0
    for line in lines:
        if line.startswith("LINK  "):
            first = (line[12:16].strip(), line[17:20].strip(), line[21], line[22:27])
            second = (line[42:46].strip(), line[47:50].strip(), line[51], line[52:57])
            if first in metal_keys or second in metal_keys:
                removed += 1
                continue
        if line.startswith("CONECT"):
            fields = [line[i:i + 5].strip() for i in range(6, len(line), 5)]
            fields = [field for field in fields if field]
            if not fields or fields[0] in metal_serials:
                continue
            kept = [field for field in fields[1:] if field not in metal_serials]
            if not kept:
                continue
            line = "CONECT" + "".join(f"{field:>5}" for field in [fields[0]] + kept)
        out.append(line)
    with open(target, "w") as handle:
        handle.write("\n".join(out) + "\n")
    print(removed)


if __name__ == "__main__":
    main()
