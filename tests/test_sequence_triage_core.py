from __future__ import annotations

import dendropy

from orthoglmm import sequence_triage_core as core


def _tree(data: str) -> dendropy.Tree:
    return dendropy.Tree.get(
        data=data,
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        rooting="force-rooted",
    )


def test_present_species_genes_rejects_empty_and_excess_copy_count():
    assert core._present_species_genes({"A_a": {}, "B_b": {}}, 2) is None
    assert core._present_species_genes({"A_a": {"g1": [], "g2": []}}, 1) is None
    assert core._present_species_genes({"A_a": {"g1": []}}, 1) == {"A_a": {"g1": []}}


def test_representative_gene_leaf_map_uses_reference_length_for_multicopy_species():
    tree = _tree(
        "("
        "A_a|g1.t1:1,"
        "B_b|g2.t1:1,"
        "C_c|short.t1:1,"
        "C_c|near.t1:1,"
        "C_c|long.t1:1"
        ");"
    )
    lengths = {
        "A_a|g1.t1": 100,
        "B_b|g2.t1": 120,
        "C_c|short.t1": 50,
        "C_c|near.t1": 110,
        "C_c|long.t1": 200,
    }

    representatives = core._representative_gene_leaf_map(
        tree,
        ["A_a", "B_b", "C_c"],
        lengths,
        relaxed_max_copy=3,
    )

    assert representatives is not None
    assert core._leaf_label(representatives["C_c"]) == "C_c|near.t1"


def test_representative_gene_leaf_map_rejects_multicopy_over_limit():
    tree = _tree("(A_a|g1.t1:1,A_a|g2.t1:1,B_b|g3.t1:1);")

    representatives = core._representative_gene_leaf_map(
        tree,
        ["A_a", "B_b"],
        {},
        relaxed_max_copy=1,
    )

    assert representatives is None
