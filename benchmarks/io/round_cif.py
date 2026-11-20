#!/usr/bin/env python3
"""Round an mmCIF file to the precision of the PDB format (run with gemmi).

    round_cif.py IN.cif[.gz] OUT.cif

Coordinates to 3 decimals, occupancy and B-factor to 2, as the PDB-format file
of the same entry has them (ties toward +infinity, no negative zero); everything else is written back unchanged by gemmi.
The rounded file carries exactly the information of the PDB-format file's
coordinate records, so GlySys reading it must agree with GlySys reading the PDB
file wherever the two formats hold the same records.
"""
import sys
from decimal import ROUND_FLOOR, Decimal

import gemmi


def rounded(text, places):
    """`text` rounded with ties toward +infinity on its decimal digits, as the
    wwPDB PDB-format files are (mmCIF 155.795 is 155.80 there, -5.7765 is
    -5.776; binary printf would give 155.79 and -5.777), without a negative
    zero (mmCIF -0.000 is 0.000 there)."""
    unit = Decimal(1).scaleb(-places)
    value = (Decimal(text) + unit / 2).quantize(unit, rounding=ROUND_FLOOR)
    if value == 0:
        value = abs(value)
    return f"{value:.{places}f}"


def main():
    source, target = sys.argv[1], sys.argv[2]
    doc = gemmi.cif.read(source)
    block = doc.sole_block()
    table = block.find("_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z", "?occupancy", "?B_iso_or_equiv"])
    decimals = [3, 3, 3, 2, 2]
    for row in table:
        for index, places in enumerate(decimals):
            if not row.has(index):
                continue
            value = row[index]
            if value in ("?", "."):
                continue
            row[index] = rounded(value, places)
    doc.write_file(target)


if __name__ == "__main__":
    main()
