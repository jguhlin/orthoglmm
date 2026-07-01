"""Shared OrthoFinder path discovery helpers."""

from __future__ import annotations

import glob
from pathlib import Path


GENE_TREE_PATTERNS = (
    Path("Resolved_Gene_Trees") / "OG*_tree.txt",
    Path("Resolved_Gene_Trees") / "*_tree.txt",
    Path("Gene_Trees") / "OG*_tree.txt",
    Path("Gene_Trees") / "*_tree.txt",
)

COMBINED_TREE_FILES = (
    Path("Resolved_Gene_Trees") / "Resolved_Gene_Trees.txt",
    Path("Gene_Trees") / "Gene_Trees.txt",
)

ORTHOGROUP_SEQUENCE_DIRS = (
    Path("Orthogroup_Sequences"),
    Path("Sequences") / "Orthogroup_Sequences",
)


def first_matching_gene_tree_pattern(root: Path) -> Path | None:
    for relative_pattern in GENE_TREE_PATTERNS:
        pattern = root / relative_pattern
        if glob.glob(str(pattern)):
            return pattern
    return None


def combined_gene_tree_files(root: Path) -> list[str]:
    return [
        str(root / relative_path)
        for relative_path in COMBINED_TREE_FILES
        if (root / relative_path).exists()
    ]


def missing_gene_tree_message(root: Path) -> str:
    found = combined_gene_tree_files(root)
    extra = (
        f" Found combined tree file(s): {found}. Split them into per-OG tree files or pass --gene-tree-list."
        if found
        else ""
    )
    return (
        f"Could not discover per-OG gene trees under --orthofinder-results {root}."
        + extra
    )


def require_gene_tree_glob(root: Path) -> str:
    pattern = first_matching_gene_tree_pattern(root)
    if pattern is None:
        raise SystemExit(missing_gene_tree_message(root))
    return str(pattern)


def first_existing_orthogroup_sequence_dir(root: Path) -> Path | None:
    for relative_path in ORTHOGROUP_SEQUENCE_DIRS:
        candidate = root / relative_path
        if candidate.exists():
            return candidate
    return None


def require_orthogroup_sequence_dir(root: Path) -> str:
    sequence_dir = first_existing_orthogroup_sequence_dir(root)
    if sequence_dir is None:
        raise SystemExit(
            f"Could not discover Orthogroup_Sequences under --orthofinder-results {root}; pass --orthogroup-sequences-dir."
        )
    return str(sequence_dir)
