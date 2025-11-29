"""Filter long-format benchmark CSV to families with variation."""
from __future__ import annotations

import argparse
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Filter OG entries for parity benchmarks")
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-csv", required=True)
    p.add_argument("--species-column", default="species")
    p.add_argument("--family-column", default="orthogroup_id")
    p.add_argument("--trait-column", default="trait")
    p.add_argument("--presence-column", default="gene_presence")
    p.add_argument("--copy-column", default="copy_number")
    p.add_argument("--min-species", type=int, default=20)
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)
    keep = []
    for fam, sub in df.groupby(args.family_column):
        if sub[args.trait_column].nunique() < 2:
            continue
        if sub[args.presence_column].nunique() < 2 and sub[args.copy_column].nunique() < 2:
            continue
        if sub[args.species_column].nunique() < args.min_species:
            continue
        keep.append(sub)
    if not keep:
        raise SystemExit("No families met the criteria")
    out = pd.concat(keep, ignore_index=True)
    out.to_csv(args.output_csv, index=False)
    print(f"Filtered to {out[args.family_column].nunique()} families -> {args.output_csv}")


if __name__ == "__main__":
    main()
