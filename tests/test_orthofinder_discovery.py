from __future__ import annotations

from pathlib import Path

import pytest

from orthoglmm import orthofinder_discovery


def test_require_gene_tree_glob_prefers_resolved_og_pattern(tmp_path: Path) -> None:
    tree_dir = tmp_path / "Resolved_Gene_Trees"
    tree_dir.mkdir()
    (tree_dir / "OG0001_tree.txt").write_text("(A:1,B:1);", encoding="utf-8")

    assert orthofinder_discovery.require_gene_tree_glob(tmp_path) == str(
        tree_dir / "OG*_tree.txt"
    )


def test_require_gene_tree_glob_reports_combined_tree_file(tmp_path: Path) -> None:
    tree_dir = tmp_path / "Gene_Trees"
    tree_dir.mkdir()
    combined = tree_dir / "Gene_Trees.txt"
    combined.write_text("(A:1,B:1);", encoding="utf-8")

    with pytest.raises(SystemExit, match="combined tree file"):
        orthofinder_discovery.require_gene_tree_glob(tmp_path)


def test_require_orthogroup_sequence_dir_finds_primary_or_nested_dir(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "Sequences" / "Orthogroup_Sequences"
    nested.mkdir(parents=True)

    assert orthofinder_discovery.require_orthogroup_sequence_dir(tmp_path) == str(
        nested
    )


def test_require_orthogroup_sequence_dir_reports_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Orthogroup_Sequences"):
        orthofinder_discovery.require_orthogroup_sequence_dir(tmp_path)
