from __future__ import annotations

import numpy as np
import pytest

from orthoglmm.phylo_precision import (
    brownian_tree_precision,
    dense_tip_covariance_from_precision,
)


def test_sparse_brownian_precision_tip_block_matches_explicit_covariance():
    tree = "((A:1,B:1):2,C:3);"

    precision = brownian_tree_precision(tree, species_order=["A", "B", "C"])
    cov = dense_tip_covariance_from_precision(precision)

    expected = np.array(
        [
            [3.0, 2.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )
    np.testing.assert_allclose(cov, expected, atol=1e-10)
    assert precision.precision.nnz < precision.precision.shape[0] ** 2
    assert precision.tip_labels == ["A", "B", "C"]


def test_sparse_brownian_precision_reports_missing_species():
    with pytest.raises(ValueError, match="missing from tree precision"):
        brownian_tree_precision("(A:1,B:1);", species_order=["A", "missing"])
