"""Convert long-format copy-number data into a CAFE gene-family matrix."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Pivot copy-number CSV into a CAFE matrix")
    p.add_argument("--input-csv", required=True)
    p.add_argument("--family-column", default="orthogroup_id")
    p.add_argument("--species-column", default="species")
    p.add_argument("--copy-column", default="copy_number")
    p.add_argument("--output-tsv", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)
    pivot = df.pivot_table(index=args.family_column, columns=args.species_column, values=args.copy_column, aggfunc="first", fill_value=0)
    pivot.to_csv(args.output_tsv, sep="\t")
    print(f"Wrote {args.output_tsv} with shape {pivot.shape}")


if __name__ == "__main__":
    main()
