from __future__ import annotations

import argparse
from pathlib import Path

import dendropy

from orthoglmm import tools


def test_prep_tree_alias_prune_graft(tmp_path: Path) -> None:
    species_list = tmp_path / "species.txt"
    species_list.write_text("GenusA_sp1\nGenusA_sp2\nGenusB_sp1\n", encoding="utf-8")

    tree_path = tmp_path / "tree.tre"
    tree_path.write_text(
        "(GenusA_old:0.1,GenusB_sp1:0.1,GenusC_sp9:0.1);\n", encoding="utf-8"
    )

    alias_map = tmp_path / "alias.csv"
    alias_map.write_text("alias,canonical\nGenusA_old,GenusA_sp1\n", encoding="utf-8")

    out_tree = tmp_path / "out_tree.tre"
    out_species = tmp_path / "out_species.txt"
    report = tmp_path / "report.csv"

    args = argparse.Namespace(
        species_list=str(species_list),
        tree=str(tree_path),
        out_tree=str(out_tree),
        out_species_list=str(out_species),
        alias_map=str(alias_map),
        alias_cols=None,
        alias_casefold=False,
        genus_map=None,
        genus_cols=None,
        genus_casefold=False,
        genus_sep="_",
        prune_extras=True,
        graft_missing=True,
        graft_branch_length=0.2,
        donor_policy="first",
        species_order="input",
        report=str(report),
        require_complete=True,
    )

    tools.cmd_prep_tree(args)

    out_names = out_species.read_text(encoding="utf-8").strip().splitlines()
    assert out_names == ["GenusA_sp1", "GenusA_sp2", "GenusB_sp1"]

    tree = dendropy.Tree.get(
        path=str(out_tree), schema="newick", preserve_underscores=True
    )
    labels = sorted(leaf.taxon.label for leaf in tree.leaf_node_iter())
    assert labels == ["GenusA_sp1", "GenusA_sp2", "GenusB_sp1"]

    report_rows = report.read_text(encoding="utf-8")
    assert "GenusA_sp2" in report_rows
    assert "grafted" in report_rows
    assert "GenusC_sp9" in report_rows
    assert "pruned" in report_rows
