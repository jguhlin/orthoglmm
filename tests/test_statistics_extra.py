import numpy as np
import pytest

from orthoglmm.statistics import (
    _average_ranks,
    rank_inverse_normal,
    covariance_to_correlation,
)


def test_average_ranks_handles_ties_and_empty():
    arr = np.array([1.0, 1.0, 2.0], dtype=float)
    ranks = _average_ranks(arr)
    np.testing.assert_allclose(ranks, np.array([0.5, 0.5, 2.0], dtype=float))

    empty = np.array([], dtype=float)
    ranks_empty = _average_ranks(empty)
    assert ranks_empty.dtype == float
    assert ranks_empty.size == 0


def test_rank_inverse_normal_mask_mismatch_raises():
    arr = np.array([1.0, 2.0, 3.0], dtype=float)
    mask = np.array([1, 0], dtype=int)
    with pytest.raises(ValueError, match="mask length does not match values length"):
        rank_inverse_normal(arr, mask=mask)


def test_rank_inverse_normal_all_invalid_returns_nan():
    arr = np.array([np.nan, np.nan], dtype=float)
    out = rank_inverse_normal(arr)
    assert np.all(np.isnan(out))

    arr2 = np.array([1.0, 2.0], dtype=float)
    mask = np.array([0, 0], dtype=int)
    out2 = rank_inverse_normal(arr2, mask=mask)
    assert np.all(np.isnan(out2))


def test_covariance_to_correlation_non_square_raises():
    arr = np.ones((2, 3), dtype=float)
    with pytest.raises(ValueError, match="covariance matrix must be square"):
        covariance_to_correlation(arr)


def test_covariance_to_correlation_handles_small_or_negative_diag():
    arr = np.array([[0.0, 2.0], [2.0, -1.0]], dtype=float)
    corr = covariance_to_correlation(arr, eps=1e-6)
    np.testing.assert_allclose(np.diag(corr), np.ones(2), rtol=0, atol=1e-12)
    assert np.all(np.isfinite(corr))
