from pathlib import Path

import pytest

from orthoglmm import reconciliation


def test_reconciliation_placeholder_validates_and_returns_no_events(tmp_path: Path):
    species_tree = tmp_path / "species.nwk"
    gene_tree = tmp_path / "gene.nwk"
    species_tree.write_text("(A_a:1,B_b:1);\n", encoding="utf-8")
    gene_tree.write_text("(A_a_gene1:1,B_b_gene1:1);\n", encoding="utf-8")

    loaded = reconciliation.load_newick_tree(species_tree)
    assert len(list(loaded.leaf_node_iter())) == 2
    reconciliation.validate_reconciliation_inputs(species_tree, gene_tree)
    assert (
        reconciliation.reconcile_and_count_events(
            str(species_tree), str(gene_tree), quiet=True
        )
        == {}
    )


def test_reconciliation_reports_invalid_tree_unless_quiet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    species_tree = tmp_path / "species.nwk"
    gene_tree = tmp_path / "missing.nwk"
    species_tree.write_text("(A_a:1,B_b:1);\n", encoding="utf-8")

    assert (
        reconciliation.reconcile_and_count_events(
            str(species_tree), str(gene_tree), quiet=False
        )
        == {}
    )
    captured = capsys.readouterr()
    assert "Could not load trees" in captured.err
    assert str(gene_tree) in captured.err

    assert (
        reconciliation.reconcile_and_count_events(
            str(species_tree), str(gene_tree), quiet=True
        )
        == {}
    )
    assert capsys.readouterr().err == ""


def test_reconciliation_main_accepts_argv(tmp_path: Path):
    species_tree = tmp_path / "species.nwk"
    gene_tree = tmp_path / "gene.nwk"
    species_tree.write_text("(A_a:1,B_b:1);\n", encoding="utf-8")
    gene_tree.write_text("(A_a_gene1:1,B_b_gene1:1);\n", encoding="utf-8")

    parser = reconciliation.build_parser()
    args = parser.parse_args(
        ["--species_tree", str(species_tree), "--gene_tree", str(gene_tree)]
    )
    assert args.species_tree == str(species_tree)
    assert (
        reconciliation.main(
            ["--species_tree", str(species_tree), "--gene_tree", str(gene_tree)]
        )
        == {}
    )
