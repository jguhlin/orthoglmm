#!/usr/bin/env python3
"""
Scan a directory of OG JSON results for duplicate input fingerprints and environment drifts.

Usage:
  python -m orthoglmm.scan_fingerprints --glob "OG*.json" --out duplicates.csv
"""

import argparse
import glob
import json
from pathlib import Path
import pandas as pd


def load(path: Path) -> dict:
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as e:
        return {"orthogroup_id": path.stem, "error": str(e)}


def rows_from_files(files: list[Path]) -> list[dict]:
    """Build normalized scan rows from result JSON paths."""

    rows = []
    for f in files:
        d = load(f)
        og = d.get("orthogroup_id") or f.stem
        fp = d.get("input_fingerprint") or {}
        env = d.get("environment") or {}
        rows.append(
            {
                "path": str(f),
                "orthogroup_id": og,
                "sha256": fp.get("sha256"),
                "n_species": (fp.get("summary") or {}).get("n_species"),
                "presence_sum": (fp.get("summary") or {}).get("presence_sum"),
                "copynumber_sum": (fp.get("summary") or {}).get("copynumber_sum"),
                "python": env.get("python"),
                "jax": env.get("jax"),
                "jaxlib": env.get("jaxlib"),
            }
        )
    return rows


def scan_fingerprints(files: list[Path]) -> pd.DataFrame:
    """Return a fingerprint scan table with duplicate counts."""

    df = pd.DataFrame(rows_from_files(files))
    if df.empty:
        return df
    df["dup_count"] = df.groupby("sha256")["sha256"].transform("count")
    return df


def main():
    p = argparse.ArgumentParser(
        description="Scan OG result JSONs for duplicate input_fingerprint sha256 and environment summaries"
    )
    p.add_argument("--glob", default="OG*.json", help="Glob of JSONs to scan")
    p.add_argument("--out", default="fingerprints_scan.csv", help="Output CSV path")
    args = p.parse_args()

    files = [Path(x) for x in glob.glob(args.glob)]
    df = scan_fingerprints(files)
    if df.empty:
        print("No files matched.")
        return
    df.to_csv(args.out, index=False)
    dups = df[df["dup_count"] > 1]
    if not dups.empty:
        print(
            f"Found {dups.shape[0]} entries with duplicate input fingerprints across {dups['sha256'].nunique()} hashes."
        )
    else:
        print("No duplicate input fingerprints detected.")
    print("Wrote:", args.out)


if __name__ == "__main__":
    main()
