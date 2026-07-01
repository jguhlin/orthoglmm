from __future__ import annotations

import argparse
from pathlib import Path

import dendropy
import pytest

from orthoglmm import tools_tree


def _tree(data: str) -> dendropy.Tree:
    return dendropy.Tree.get(data=data, schema="newick", preserve_underscores=True)


def test_load_mapping_infers_columns_and_rejects_conflicts(tmp_path: Path) -> None:
    mapping_path = tmp_path / "aliases.csv"
    mapping_path.write_text(
        "alias,canonical\nA_old,A\nB_old,B\n",
        encoding="utf-8",
    )

    mapping, cols = tools_tree._load_mapping(
        mapping_path,
        cols=None,
        casefold=False,
        left_candidates=("alias",),
        right_candidates=("canonical",),
    )

    assert mapping == {"A_old": "A", "B_old": "B"}
    assert cols == ("alias", "canonical")

    conflict_path = tmp_path / "conflict.csv"
    conflict_path.write_text(
        "alias,canonical\nA_old,A\nA_old,Other\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="conflicting mapping"):
        tools_tree._load_mapping(
            conflict_path,
            cols=None,
            casefold=False,
            left_candidates=("alias",),
            right_candidates=("canonical",),
        )


def test_canonical_species_list_rejects_duplicate_after_alias() -> None:
    with pytest.raises(SystemExit, match="duplicates after aliasing"):
        tools_tree._canonical_species_list(
            ["A_old", "A"],
            {"A_old": "A"},
            casefold=False,
        )


def test_graft_missing_species_cycles_donors_and_reports_drops() -> None:
    tree = _tree("(Genus_sp1:0.4,Genus_sp2:0.7,Other_sp1:0.2);")
    args = argparse.Namespace(
        graft_missing=True,
        graft_branch_length=None,
        genus_casefold=False,
        donor_policy="cycle",
    )

    grafted, dropped = tools_tree._graft_missing_species(
        tree,
        ["Genus_sp3", "Genus_sp4", "Absent_sp1"],
        args=args,
        genus_map={},
        genus_seps=["_"],
    )

    assert grafted == {"Genus_sp3": "Genus_sp1", "Genus_sp4": "Genus_sp2"}
    assert dropped == {"Absent_sp1": "no_genus_match"}
    assert sorted(tools_tree._tree_leaf_labels(tree)) == [
        "Genus_sp1",
        "Genus_sp2",
        "Genus_sp3",
        "Genus_sp4",
        "Other_sp1",
    ]


def test_rename_and_prune_tree_helpers() -> None:
    tree = _tree("(A_old:1,B_old:1,C:1);")

    renamed = tools_tree._rename_tree_leaf_labels(
        tree,
        {"A_old": "A", "B_old": "B"},
        casefold=False,
    )
    pruned = tools_tree._prune_tree_to_keep_set(tree, {"A", "B"})

    assert renamed == 2
    assert pruned == 1
    assert tools_tree._tree_leaf_labels(tree) == ["A", "B"]


def test_tree_batch_rename_row_and_output_path(tmp_path: Path) -> None:
    tree_path = tmp_path / "input.nwk"
    out_path = tools_tree._tree_batch_output_path(tree_path, tmp_path / "out", ".clean")
    row = tools_tree._tree_batch_rename_row(
        tree_path=tree_path,
        out_path=out_path,
        labels_before=["A_old", "B"],
        labels_final=["A"],
        renamed=1,
        pruned=1,
        alias_map_path="aliases.csv",
        alias_cols_used=("alias", "canonical"),
    )

    assert out_path == tmp_path / "out" / "input.clean.nwk"
    assert row == {
        "tree": str(tree_path),
        "out_tree": str(out_path),
        "n_tips_before": 2,
        "n_tips_after": 1,
        "n_renamed": 1,
        "n_pruned": 1,
        "alias_map": "aliases.csv",
        "alias_cols": "alias,canonical",
    }
