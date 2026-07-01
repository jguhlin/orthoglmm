"""Shared helpers for gene tree path discovery and loading."""

from __future__ import annotations

from pathlib import Path
import glob

import dendropy


def iter_gene_tree_paths(
    *, glob_expr: str | None = None, list_file: str | None = None
) -> list[Path]:
    if list_file:
        return [
            Path(line.strip())
            for line in Path(list_file).read_text().splitlines()
            if line.strip()
        ]
    if glob_expr:
        return [Path(p) for p in sorted(glob.glob(glob_expr))]
    raise ValueError("Provide gene_tree_glob or gene_tree_list")


def load_gene_tree(path: str | Path) -> dendropy.Tree:
    return dendropy.Tree.get(
        path=str(path),
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )
