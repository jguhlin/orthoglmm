"""Export per-orthogroup presence/copy vectors for benchmarking external tools."""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import dendropy
import numpy as np
import pandas as pd

from orthoglmm.predictors import generate_predictors_from_tree


def main():
    p = argparse.ArgumentParser(description="Export long-format predictors (presence/copy) per OG")
    p.add_argument("--species-list", required=True, type=Path)
    p.add_argument("--tree-glob", required=True, help="Glob of gene tree files (OG*_tree.txt)")
    p.add_argument("--output-csv", required=True, type=Path)
    args = p.parse_args()

    species = [line.strip() for line in args.species_list.read_text().splitlines() if line.strip()]
    rows = []
    for tree_path in sorted(glob.glob(args.tree_glob)):
        tree = dendropy.Tree.get(path=tree_path, schema="newick", preserve_underscores=True)
        x_presence, x_copy = generate_predictors_from_tree(tree, species)
        og_id = Path(tree_path).stem.replace("_tree", "")
        for sp, pres, copies in zip(species, np.array(x_presence), np.array(x_copy)):
            rows.append({
                "orthogroup_id": og_id,
                "species": sp,
                "gene_presence": int(pres),
                "copy_number": int(copies)
            })
    df = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Exported {len(df)} rows across {df['orthogroup_id'].nunique()} OGs -> {args.output_csv}")


if __name__ == "__main__":
    main()
