from collections import Counter
from types import SimpleNamespace

import numpy as np

from orthoglmm import predictors


class _Leaf:
    def __init__(self, label):
        self.taxon = SimpleNamespace(label=label)
        self.label = None


class _Tree:
    def __init__(self, labels):
        self._leaves = [_Leaf(label) for label in labels]

    def leaf_node_iter(self):
        return iter(self._leaves)


def _assert_predictor_pair(actual, expected):
    first, second = actual
    expected_first, expected_second = expected
    np.testing.assert_array_equal(np.asarray(first), expected_first)
    np.testing.assert_array_equal(np.asarray(second), expected_second)


def test_species_counts_match_explicit_species_list():
    tree = _Tree(["Apis_mellifera|g1", "Apis_mellifera|g2", "Bombus_impatiens|g3"])

    counts = predictors.species_counts_from_tree(
        tree, ["Apis_mellifera", "Bombus_impatiens", "Missing_species"]
    )

    assert counts == Counter({"Apis_mellifera": 2, "Bombus_impatiens": 1})


def test_predictors_from_species_counts_preserves_species_order():
    _assert_predictor_pair(
        predictors.predictors_from_species_counts(
            Counter({"B_b": 2, "C_c": 1}), ["A_a", "B_b", "C_c"]
        ),
        ([0, 1, 1], [0, 2, 1]),
    )


def test_generate_predictors_returns_zero_vectors_for_unmatched_species_list():
    tree = _Tree(["Unmatched_gene1", "Other_gene2"])

    _assert_predictor_pair(
        predictors.generate_predictors_from_tree(
            tree, ["Apis_mellifera", "Bombus_impatiens"]
        ),
        ([0, 0], [0, 0]),
    )


def test_reconciliation_predictors_map_missing_species_to_zero(monkeypatch):
    events = {
        "A_a": {"duplications": 2, "losses": 1},
        "B_b": {"duplications": 0, "losses": 3},
    }
    monkeypatch.setattr(
        predictors,
        "reconcile_and_count_events",
        lambda *_args, **_kwargs: events,
    )

    _assert_predictor_pair(
        predictors.generate_reconciliation_predictors(
            "species.nwk", "gene.nwk", ["A_a", "B_b", "C_c"]
        ),
        ([2, 0, 0], [1, 3, 0]),
    )


def test_reconciliation_predictors_skip_when_reconciliation_unavailable(monkeypatch):
    monkeypatch.setattr(
        predictors,
        "reconcile_and_count_events",
        lambda *_args, **_kwargs: {},
    )

    assert predictors.generate_reconciliation_predictors(
        "species.nwk", "gene.nwk", ["A_a"]
    ) == (None, None)
