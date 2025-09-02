#!/usr/bin/env python3
"""Visualize results for a single orthogroup run.

This utility loads gene counts and model results for an orthogroup,
prints them as tables, and produces simple plots to aid exploration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Tree plotting requires ete3 and its Qt dependencies, which may not be
# available in all environments. Import lazily and fall back gracefully.
try:  # pragma: no cover - optional dependency
    from ete3 import Tree
    from ete3.treeview import TreeStyle
except Exception:  # pragma: no cover - optional dependency
    Tree = None
    TreeStyle = None


def plot_counts(counts: pd.DataFrame, out_path: Path) -> None:
    """Create a bar plot of gene counts per species."""
    counts_sorted = counts.sort_values("gene_count", ascending=False)
    ax = counts_sorted.plot.bar(x="species", y="gene_count", legend=False)
    ax.set_xlabel("Species")
    ax.set_ylabel("Gene count")
    ax.set_title("Orthogroup gene counts")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_tree(tree_file: Path, counts: pd.DataFrame, out_path: Path) -> None:
    """Render a species tree annotated with gene counts if ete3 is available."""
    if Tree is None:
        print("ete3 not installed; skipping tree plot.")
        return
    tree = Tree(str(tree_file), format=1)
    count_map = dict(zip(counts["species"], counts["gene_count"]))
    for leaf in tree:
        if leaf.name in count_map:
            leaf.name = f"{leaf.name} ({count_map[leaf.name]})"
    ts = TreeStyle()
    ts.show_leaf_name = True
    tree.render(str(out_path), tree_style=ts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize a single orthogroup run",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--orthogroup", required=True, help="Orthogroup ID")
    parser.add_argument(
        "--counts-csv",
        default=None,
        help="Path to counts CSV (default: <ID>_counts.csv)",
    )
    parser.add_argument(
        "--results-csv",
        default="orthogroup_results.csv",
        help="Path to overall results CSV",
    )
    parser.add_argument(
        "--tree-file",
        default=None,
        help="Path to Newick tree (default: <ID>_tree.txt)",
    )
    parser.add_argument(
        "--outdir", default=".", help="Directory to write plots"
    )
    args = parser.parse_args()

    og_id = args.orthogroup
    counts_path = Path(args.counts_csv or f"{og_id}_counts.csv")
    tree_path = Path(args.tree_file or f"{og_id}_tree.txt")
    results_path = Path(args.results_csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    counts_df = pd.read_csv(counts_path)
    print("Counts:")
    print(counts_df.to_string(index=False))
    plot_counts(counts_df, outdir / f"{og_id}_counts.png")

    if tree_path.exists():
        plot_tree(tree_path, counts_df, outdir / f"{og_id}_tree.png")
    else:
        print(f"Tree file {tree_path} not found; skipping tree plot.")

    if results_path.exists():
        results_df = pd.read_csv(results_path)
        row = results_df[results_df["orthogroup_id"] == og_id]
        if not row.empty:
            print("\nModel results:")
            print(row.to_string(index=False))
        else:
            print(f"No results found for {og_id} in {results_path}.")
    else:
        print(f"Results file {results_path} not found; skipping model results.")


if __name__ == "__main__":
    main()
