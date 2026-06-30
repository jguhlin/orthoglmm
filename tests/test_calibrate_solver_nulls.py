from __future__ import annotations

import numpy as np
import pytest

from orthoglmm.calibrate_solver_nulls import (
    clade_permutation_indices,
    generate_solver_null_batch,
    generate_solver_response_permutation_indices,
    is_response_null_scheme,
    permute_within_blocks,
    resolve_solver_null_binning,
    resolve_solver_null_scheme,
)


def test_resolve_solver_null_scheme_and_binning_modes():
    assert resolve_solver_null_scheme("phylo_matched", np.array([0.0, 1.0])) == (
        "liability"
    )
    assert resolve_solver_null_scheme("phylo_matched", np.array([0.1, 0.9])) == (
        "rank_match"
    )
    assert resolve_solver_null_scheme("IID", np.array([0.0, 1.0])) == "iid"

    assert resolve_solver_null_binning("auto", "liability") == "matched"
    assert resolve_solver_null_binning("auto", "rank_match") == "matched"
    assert resolve_solver_null_binning("auto", "fixed_trait_clade") == "hybrid"
    assert resolve_solver_null_binning("auto", "iid") == "global"
    assert resolve_solver_null_binning("custom", "iid") == "custom"

    assert is_response_null_scheme("fixed_trait_clade")
    assert not is_response_null_scheme("iid")


def test_block_permutation_helpers_preserve_block_multisets():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    blocks = [np.array([0, 1]), np.array([2, 3])]
    rng = np.random.default_rng(3)

    permuted = permute_within_blocks(values, blocks, rng)

    assert sorted(permuted[:2]) == [1.0, 2.0]
    assert sorted(permuted[2:]) == [3.0, 4.0]
    np.testing.assert_array_equal(values, [1.0, 2.0, 3.0, 4.0])

    idx = clade_permutation_indices(4, blocks, np.random.default_rng(3))
    assert sorted(idx[:2]) == [0, 1]
    assert sorted(idx[2:]) == [2, 3]


def test_generate_solver_null_batch_iid_clade_and_errors():
    prep = {
        "phenotype": np.array([0.0, 1.0, 2.0]),
        "phylo_cov": np.eye(3),
    }

    empty = generate_solver_null_batch(
        prep=prep,
        resolved_scheme="iid",
        n_null=0,
        lam_hat=0.0,
        clade_blocks=None,
        rng=np.random.default_rng(1),
    )
    assert empty.shape == (0, 3)

    iid = generate_solver_null_batch(
        prep=prep,
        resolved_scheme="iid",
        n_null=3,
        lam_hat=0.0,
        clade_blocks=None,
        rng=np.random.default_rng(2),
    )
    assert iid.shape == (3, 3)
    assert all(sorted(row) == [0.0, 1.0, 2.0] for row in iid)

    clade = generate_solver_null_batch(
        prep=prep,
        resolved_scheme="clade",
        n_null=2,
        lam_hat=0.0,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(4),
    )
    assert clade.shape == (2, 3)
    assert np.all(clade[:, 2] == 2.0)

    with pytest.raises(ValueError, match="solver-null-scheme clade"):
        generate_solver_null_batch(
            prep=prep,
            resolved_scheme="clade",
            n_null=1,
            lam_hat=0.0,
            clade_blocks=None,
            rng=np.random.default_rng(5),
        )
    with pytest.raises(ValueError, match="Unsupported solver null scheme"):
        generate_solver_null_batch(
            prep=prep,
            resolved_scheme="bad",
            n_null=1,
            lam_hat=0.0,
            clade_blocks=None,
            rng=np.random.default_rng(6),
        )


def test_generate_solver_response_permutation_indices():
    assert (
        generate_solver_response_permutation_indices(
            n_species=3,
            resolved_scheme="iid",
            n_null=2,
            clade_blocks=None,
            rng=np.random.default_rng(1),
        )
        is None
    )

    empty = generate_solver_response_permutation_indices(
        n_species=3,
        resolved_scheme="fixed_trait_clade",
        n_null=0,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(2),
    )
    assert empty.shape == (0, 3)

    idx = generate_solver_response_permutation_indices(
        n_species=3,
        resolved_scheme="fixed_trait_clade",
        n_null=2,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(3),
    )
    assert idx.shape == (2, 3)
    assert np.all(idx[:, 2] == 2)

    with pytest.raises(ValueError, match="fixed_trait_clade"):
        generate_solver_response_permutation_indices(
            n_species=3,
            resolved_scheme="fixed_trait_clade",
            n_null=1,
            clade_blocks=None,
            rng=np.random.default_rng(4),
        )
