"""
Reconciliation helpers using dendropy.

Note: dendropy does not provide built-in gene-tree/species-tree reconciliation with
event annotation like ETE3's ``PhyloTree.reconcile``. To keep the pipeline free of
``ete3`` (and Python's deprecated ``cgi`` dependency), this module currently returns
no reconciliation events. The rest of the pipeline remains fully functional; the
duplication/loss predictors are simply omitted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import dendropy


def load_newick_tree(path: str | Path):
    """Load a Newick tree with underscore-preserving labels."""

    return dendropy.Tree.get(path=str(path), schema="newick", preserve_underscores=True)


def validate_reconciliation_inputs(
    species_tree_file: str | Path, gene_tree_file: str | Path
) -> None:
    """Validate that the requested trees are readable Newick files."""

    load_newick_tree(species_tree_file)
    load_newick_tree(gene_tree_file)


def reconcile_and_count_events(
    species_tree_file: str, gene_tree_file: str, quiet: bool = False
):
    """
    Placeholder reconciliation: loads trees via dendropy and returns no events.

    Returns an empty dict to signal that duplication/loss predictors should be skipped.
    """
    try:
        validate_reconciliation_inputs(species_tree_file, gene_tree_file)
    except Exception as e:
        if not quiet:
            print(
                f"Error: Could not load trees for {gene_tree_file}. Details: {e}",
                file=sys.stderr,
            )
        return {}
    # No reconciliation performed; return empty to skip predictors
    return {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile a gene tree with a species tree and count events.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--species_tree", required=True, help="Path to the species tree file."
    )
    parser.add_argument(
        "--gene_tree", required=True, help="Path to the gene tree file."
    )
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)

    return reconcile_and_count_events(args.species_tree, args.gene_tree, quiet=False)


if __name__ == "__main__":
    main()
