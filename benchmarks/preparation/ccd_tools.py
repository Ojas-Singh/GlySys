#!/usr/bin/env python3
"""Chemical Component Dictionary helpers for the preparation benchmarks.

    ccd_tools.py split components.cif.gz CACHE_DIR
        Write every component as CACHE_DIR/<ID>.cif, the layout of the
        `glysysbuilder --ccd-cache` directory, so runs can use `--offline`
        and every entry sees the same dictionary.

    ccd_tools.py saccharides components.cif.gz OUT.json
        Components whose `_chem_comp.type` contains "saccharide" (the wwPDB
        definition of a carbohydrate component), with their wwPDB
        carbohydrate identifiers (IUPAC, condensed IUPAC, SNFG) parsed into
        configuration, parent monosaccharide, ring form and anomer.

Only the standard library is used.
"""
import gzip
import json
import re
import shlex
import sys
from pathlib import Path


def blocks(path):
    """(component id, block text) for every data_ block of the dictionary."""
    opener = gzip.open if str(path).endswith(".gz") else open
    current, lines = None, []
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("data_"):
                if current is not None:
                    yield current, "".join(lines)
                current, lines = line[5:].strip(), [line]
            else:
                lines.append(line)
    if current is not None:
        yield current, "".join(lines)


def field(text, name):
    """Value of a single-valued `_chem_comp.<name>` item (quoted or bare)."""
    match = re.search(rf"^_chem_comp\.{name}\s+(.*)$", text, re.M)
    if not match:
        return None
    value = match.group(1).strip()
    if value == "":
        # multi-line ; text field
        after = text[match.end():].lstrip("\n")
        if after.startswith(";"):
            return after[1:].split("\n;", 1)[0].strip()
        return None
    try:
        return shlex.split(value)[0]
    except ValueError:
        return value.strip("\"'")


def identifiers(text):
    """(type, program, identifier) rows of `_pdbx_chem_comp_identifier`."""
    rows = []
    if "_pdbx_chem_comp_identifier." not in text:
        return rows
    loop = text.split("_pdbx_chem_comp_identifier.identifier", 1)
    if len(loop) == 2 and "loop_" in text.split("_pdbx_chem_comp_identifier.comp_id", 1)[0][-40:]:
        for line in loop[1].splitlines():
            if line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                break
            if not line.strip():
                continue
            try:
                parts = shlex.split(line)
            except ValueError:
                continue
            if len(parts) >= 5:
                rows.append((parts[1], parts[2], " ".join(parts[4:])))
    else:  # single row written as key-value pairs
        values = {}
        for key in ("type", "program", "identifier"):
            match = re.search(rf"^_pdbx_chem_comp_identifier\.{key}\s+(.*)$", text, re.M)
            if match:
                try:
                    values[key] = shlex.split(match.group(1))[0]
                except (ValueError, IndexError):
                    values[key] = match.group(1).strip()
        if "identifier" in values:
            rows.append((values.get("type"), values.get("program"), values["identifier"]))
    return rows


def parse_iupac(symbol):
    """Split an IUPAC carbohydrate symbol into its parts, or None."""
    if not symbol:
        return None
    match = re.match(r"^(?:([ab])-)?(?:([DL])-)?([A-Z][a-z]{2})([pf])?(.*)$", symbol)
    if not match:
        return None
    anomer, config, parent, ring, rest = match.groups()
    return {"anomer": anomer, "config": config, "parent": parent, "ring": ring, "modifications": rest}


def split(source, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    count = 0
    for component, text in blocks(source):
        (cache / f"{component}.cif").write_text(text)
        count += 1
    print(f"wrote {count} components to {cache}")


def saccharides(source, output):
    table = {}
    for component, text in blocks(source):
        kind = field(text, "type") or ""
        if "saccharide" not in kind.lower():
            continue
        ids = identifiers(text)
        iupac = next((i for t, _, i in ids if t == "IUPAC CARBOHYDRATE SYMBOL"), None)
        condensed = next((i for t, _, i in ids if t == "CONDENSED IUPAC CARBOHYDRATE SYMBOL"), None)
        snfg = next((i for t, _, i in ids if t == "SNFG CARBOHYDRATE SYMBOL"), None)
        table[component] = {
            "type": kind,
            "name": field(text, "name"),
            "formula": field(text, "formula"),
            "status": field(text, "pdbx_release_status"),
            "iupac": iupac,
            "condensed_iupac": condensed,
            "snfg": snfg,
            "parsed": parse_iupac(iupac),
        }
    Path(output).write_text(json.dumps(table, indent=1, sort_keys=True))
    with_symbol = sum(1 for row in table.values() if row["iupac"])
    print(f"{len(table)} saccharide components ({with_symbol} with an IUPAC carbohydrate symbol) -> {output}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("split", "saccharides"):
        sys.exit(__doc__)
    {"split": split, "saccharides": saccharides}[sys.argv[1]](sys.argv[2], sys.argv[3])
