import dendropy
import numpy as np
import pytest

from orthoglmm.node_scan_data import (
    build_node_candidates,
    candidate_counts,
    iter_gene_tree_paths,
    load_gene_tree_carriers,
    species_counts,
    subset_covariates,
)
from orthoglmm.node_scan_types import NodeScanConfig


def _tree(data: str) -> dendropy.Tree:
    return dendropy.Tree.get(
        data=data,
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )


def test_iter_gene_tree_paths_reads_lists_and_sorted_globs(tmp_path):
    first = tmp_path / "OG1_tree.txt"
    second = tmp_path / "OG2_tree.txt"
    first.write_text("(A:1);", encoding="utf-8")
    second.write_text("(B:1);", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{second}\n\n{first}\n", encoding="utf-8")

    assert iter_gene_tree_paths(list_file=str(tree_list)) == [second, first]
    assert iter_gene_tree_paths(glob_expr=str(tmp_path / "OG*_tree.txt")) == [
        first,
        second,
    ]
    with pytest.raises(ValueError, match="gene_tree"):
        iter_gene_tree_paths()


def test_species_counts_and_node_candidates_match_prefixed_labels():
    gene_tree = _tree(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1));"
    )
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f"]
    y = np.array([1, 1, 1, 0, 0, 0], dtype=float)

    assert species_counts(gene_tree, species) == {sp: 1 for sp in species}
    assert candidate_counts(y, np.array([1, 1, 1, 0, 0, 0], dtype=bool)) == (
        3,
        0,
        0,
        3,
    )

    candidates = build_node_candidates(
        gene_tree,
        species,
        y,
        NodeScanConfig(min_clade_size=2, min_out_size=2, min_total_positives=2),
    )

    assert any(
        candidate.species == ("A_a", "B_b", "C_c")
        and candidate.n_in == 3
        and candidate.n_out == 3
        for candidate in candidates
    )


def test_load_gene_tree_carriers_subsets_trait_covariates_and_weights(tmp_path):
    tree_path = tmp_path / "OG1_tree.txt"
    tree_path.write_text("(A:0.1,C:0.2);", encoding="utf-8")
    prep = {
        "species_list": ["A", "B", "C"],
        "phenotype": np.array([1.0, 0.0, 2.0]),
        "phylo_cov": np.arange(9, dtype=float).reshape(3, 3),
        "busco": np.array([0.9, 0.8, 0.7]),
        "covariates": np.array([[1.0], [2.0], [3.0]]),
        "bridge_weights": np.array([1.5, 1.0, 0.5]),
    }

    covariates, weights = subset_covariates(prep, np.array([0, 2]))
    np.testing.assert_allclose(covariates, [[0.9, 1.0], [0.7, 3.0]])
    np.testing.assert_allclose(weights, [1.5, 0.5])

    carriers = load_gene_tree_carriers(tree_path, prep)

    assert carriers.og_id == "OG1"
    np.testing.assert_array_equal(carriers.carrier_indices, np.array([0, 2]))
    assert carriers.carrier_species == ["A", "C"]
    np.testing.assert_allclose(carriers.y_subset, [1.0, 2.0])
    np.testing.assert_allclose(carriers.phylo_subset, [[0.0, 2.0], [6.0, 8.0]])
    np.testing.assert_allclose(carriers.covariates, [[0.9, 1.0], [0.7, 3.0]])
    np.testing.assert_allclose(carriers.weights, [1.5, 0.5])
