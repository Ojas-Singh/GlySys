#!/usr/bin/env python3
"""Download gzipped mmCIF files from files.rcsb.org.

    download_cif.py --ids LIST.txt --out DIR [--workers 4]

Files that exist are kept; a 404 is recorded as DIR/ID.missing.
"""
import argparse
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def fetch(pdb_id, out):
    path = out / f"{pdb_id}.cif.gz"
    if path.exists() or (out / f"{pdb_id}.missing").exists():
        return pdb_id, "cached"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=300) as response:
                data = response.read()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            return pdb_id, "ok"
        except urllib.error.HTTPError as error:
            if error.code == 404:
                (out / f"{pdb_id}.missing").write_text("404\n")
                return pdb_id, "404"
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    return pdb_id, "failed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [line.strip() for line in Path(args.ids).read_text().split() if line.strip()]
    counts = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for pdb_id, status in pool.map(lambda i: fetch(i, out), ids):
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                print("failed", pdb_id, flush=True)
    print(counts)


if __name__ == "__main__":
    main()
