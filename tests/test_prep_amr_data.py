"""Tests for AMR preparation helpers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

prep_amr = pytest.importorskip("scripts.prep_amr_data")


def test_sanitize_id_is_stable_ascii_and_unique() -> None:
    seen: defaultdict[str, int] = defaultdict(int)

    assert prep_amr.sanitize_id("gene-A (beta)", seen) == "gene_A_beta"
    assert prep_amr.sanitize_id("gene-A (beta)", seen) == "gene_A_beta_1"
    assert prep_amr.sanitize_id("!!!", seen) == "OG"


def test_write_dummy_tree_skips_singletons_and_writes_star_tree(tmp_path: Path) -> None:
    singleton = tmp_path / "singleton.nwk"
    prep_amr.write_dummy_tree(["A"], 0.5, singleton)
    assert not singleton.exists()

    tree_path = tmp_path / "gene.nwk"
    prep_amr.write_dummy_tree(["A", "B"], 0.25, tree_path)
    assert tree_path.read_text(encoding="utf-8") == "(A:0.250000,B:0.250000);\n"


def test_load_common_samples_prunes_to_shared_isolates(tmp_path: Path) -> None:
    tree_path = tmp_path / "core.nwk"
    leaves = ",".join(f"S{i}:1" for i in range(12))
    tree_path.write_text(f"({leaves});\n", encoding="utf-8")
    phenotype = pd.DataFrame({"sample": [f"S{i}" for i in range(1, 13)]})
    matrix_samples = [f"S{i}" for i in range(0, 11)]

    tree, ordered = prep_amr.load_common_samples(
        tree_path,
        phenotype,
        "sample",
        matrix_samples,
    )

    assert ordered == [f"S{i}" for i in range(1, 11)]
    assert [leaf.taxon.label for leaf in tree.leaf_node_iter()] == ordered


def test_load_common_samples_rejects_too_few_shared_isolates(tmp_path: Path) -> None:
    tree_path = tmp_path / "core.nwk"
    tree_path.write_text("(A:1,B:1,C:1);\n", encoding="utf-8")
    phenotype = pd.DataFrame({"sample": ["A", "B", "C"]})

    with pytest.raises(ValueError, match="Only 3 shared isolates"):
        prep_amr.load_common_samples(tree_path, phenotype, "sample", ["A", "B", "C"])


def test_parse_args_accepts_required_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "prep_amr_data.py",
            "--gene-matrix",
            "matrix.tsv",
            "--phenotype-file",
            "phenotypes.tsv",
            "--species-tree",
            "tree.nwk",
            "--phenotype-columns",
            "drug_a",
            "drug_b",
        ],
    )

    args = prep_amr.parse_args()
    assert args.gene_matrix == "matrix.tsv"
    assert args.phenotype_file == "phenotypes.tsv"
    assert args.species_tree == "tree.nwk"
    assert args.phenotype_columns == ["drug_a", "drug_b"]
