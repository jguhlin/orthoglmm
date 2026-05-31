import dendropy
import jax.numpy as jnp
import numpy as np

from orthoglmm import predictors
from orthoglmm.predictors import (
    generate_predictors_from_tree,
    get_species_for_node,
    normalize_species_name,
    predictors_from_species_counts,
    reconciliation_events_to_predictors,
    species_counts_from_tree,
)


def _make_tree(newick: str) -> dendropy.Tree:
    return dendropy.Tree.get(data=newick, schema="newick", preserve_underscores=True)


def test_generate_predictors_handles_label_normalization_and_counts():
    # Mixed label styles:
    # - species before '|' with extra tokens
    # - trailing _gNNN(.tM) gene IDs
    # - plain Genus_species labels
    # - labels that do not correspond to any species in species_list
    newick = "((A_a|foo_g1234.t1,B_b_extra|bar),(C_c_g7.t2,D_d));E_e_missing;"
    tree = _make_tree(newick)
    species_list = ["A_a", "B_b", "C_c", "D_d", "F_f"]

    x_presence, x_copynumber = generate_predictors_from_tree(tree, species_list)

    # Basic invariants
    assert x_presence.shape == (len(species_list),)
    assert x_copynumber.shape == (len(species_list),)

    # Expected normalization:
    # - "A_a|foo_g1234.t1" -> "A_a"
    # - "B_b_extra|bar"    -> "B_b"
    # - "C_c_g7.t2"        -> "C_c"
    # - "D_d"              -> "D_d"
    # - "E_e_missing"      -> "E_e_missing" (not in species_list)
    expected_counts = {
        "A_a": 1,
        "B_b": 1,
        "C_c": 1,
        "D_d": 1,
        "F_f": 0,
    }
    for i, sp in enumerate(species_list):
        assert int(x_copynumber[i]) == expected_counts[sp]
        assert int(x_presence[i]) == (1 if expected_counts[sp] > 0 else 0)


def test_generate_predictors_ignores_non_matching_species_without_crash():
    # All leaves normalize to names that are not in species_list; this should
    # not raise, but yield all-zero predictors.
    newick = "(X_x|foo_g1.t1,Y_y_g2.t2,Z_z);"
    tree = _make_tree(newick)
    species_list = ["A_a", "B_b"]

    x_presence, x_copynumber = generate_predictors_from_tree(tree, species_list)

    assert x_presence.shape == (len(species_list),)
    assert x_copynumber.shape == (len(species_list),)
    assert jnp.all(x_presence == 0)
    assert jnp.all(x_copynumber == 0)


def test_generate_predictors_multiple_copies_accumulate_counts():
    # Multiple leaves normalize to the same species; counts should accumulate.
    newick = "(A_a|foo_g1.t1,A_a|foo_g2.t1,A_a_g3.t1,B_b);"
    tree = _make_tree(newick)
    species_list = ["A_a", "B_b", "C_c"]

    x_presence, x_copynumber = generate_predictors_from_tree(tree, species_list)

    # A_a has three copies, B_b one, C_c none
    expected = np.array([3, 1, 0], dtype=int)
    np.testing.assert_array_equal(np.asarray(x_copynumber), expected)
    np.testing.assert_array_equal(np.asarray(x_presence), (expected > 0).astype(int))


def test_generate_predictors_matches_species_prefixed_prokaryote_leaf_labels():
    tree = _make_tree(
        "(Acetobacterium_bakii_NZ_UHJK01000001.1_2371:1,"
        "Acetobacterium_bakii_NZ_UHJK01000002.1_99:1,"
        "Propionispira_raffinosivorans_DSM_20765_NZ_KB905847.1_74:1);"
    )
    species_list = [
        "Acetobacterium_bakii",
        "Propionispira_raffinosivorans_DSM_20765",
        "Missing_species",
    ]

    counts = species_counts_from_tree(tree, species_list)
    x_presence, x_copynumber = generate_predictors_from_tree(tree, species_list)

    assert counts["Acetobacterium_bakii"] == 2
    assert counts["Propionispira_raffinosivorans_DSM_20765"] == 1
    np.testing.assert_array_equal(np.asarray(x_copynumber), [2, 1, 0])
    np.testing.assert_array_equal(np.asarray(x_presence), [1, 1, 0])


def test_predictor_helper_normalization_counts_and_reconciliation(monkeypatch):
    assert normalize_species_name(" A_a|gene_g1.t1 ") == "A_a"
    assert normalize_species_name("B_b_extra|gene") == "B_b"
    assert normalize_species_name("C_c_g12.t2") == "C_c"
    assert normalize_species_name("single") == "single"
    assert normalize_species_name("") == ""

    tree = _make_tree("(A_a|g1:1,A_a_g2.t1:1,B_b:1);")
    counts = species_counts_from_tree(tree)
    assert counts["A_a"] == 2
    assert counts["B_b"] == 1

    presence, copynumber = predictors_from_species_counts(counts, ["A_a", "B_b", "C_c"])
    np.testing.assert_array_equal(np.asarray(presence), [1, 1, 0])
    np.testing.assert_array_equal(np.asarray(copynumber), [2, 1, 0])

    events = {
        "A_a": {"duplications": 2, "losses": 1},
        "B_b": {"duplications": 0},
    }
    dup, loss = reconciliation_events_to_predictors(events, ["A_a", "B_b", "C_c"])
    np.testing.assert_array_equal(np.asarray(dup), [2, 0, 0])
    np.testing.assert_array_equal(np.asarray(loss), [1, 0, 0])

    monkeypatch.setattr(
        predictors,
        "reconcile_and_count_events",
        lambda species_tree, gene_tree, quiet: events,
    )
    dup, loss = predictors.generate_reconciliation_predictors(
        "species.nwk", "gene.nwk", ["A_a", "C_c"]
    )
    np.testing.assert_array_equal(np.asarray(dup), [2, 0])
    np.testing.assert_array_equal(np.asarray(loss), [1, 0])


def test_predictor_helpers_handle_sparse_labels_and_empty_reconciliation(monkeypatch):
    class BareLeaf:
        label = "Loose_label"

        def is_leaf(self):
            return True

    assert predictors._leaf_label(BareLeaf()) == "Loose_label"
    assert normalize_species_name("single|gene") == "single"
    assert get_species_for_node(None) == []
    tree = _make_tree("(A_a|g1:1,B_b_g2.t1:1);")
    assert get_species_for_node(tree.seed_node) == ["A_a", "B_b"]

    monkeypatch.setattr(
        predictors,
        "reconcile_and_count_events",
        lambda species_tree, gene_tree, quiet: {},
    )

    assert predictors.generate_reconciliation_predictors(
        "species.nwk", "gene.nwk", []
    ) == (
        None,
        None,
    )
