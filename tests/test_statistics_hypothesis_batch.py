import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.statistics import (
    _average_ranks,
    rank_inverse_normal,
    covariance_to_correlation,
)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_average_ranks_sum_property(data):
    n = data.draw(st.integers(min_value=0, max_value=100))
    values = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6
            ),
            min_size=n,
            max_size=n,
        )
    )
    arr = np.array(values, dtype=float)
    ranks = _average_ranks(arr)
    expected = n * (n - 1) / 2.0
    assert np.isfinite(ranks).all() or n == 0
    np.testing.assert_allclose(np.sum(ranks), expected, rtol=0, atol=1e-8)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_average_ranks_permutation_invariance(data):
    n = data.draw(st.integers(min_value=1, max_value=80))
    values = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6
            ),
            min_size=n,
            max_size=n,
        )
    )
    idx = data.draw(st.permutations(list(range(n))))
    arr = np.array(values, dtype=float)
    ranks = _average_ranks(arr)
    arr_perm = arr[list(idx)]
    ranks_perm = _average_ranks(arr_perm)
    np.testing.assert_allclose(ranks_perm, ranks[list(idx)], rtol=0, atol=1e-12)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_rank_inverse_normal_affine_invariance(data):
    n = data.draw(st.integers(min_value=1, max_value=120))
    values = data.draw(
        st.lists(
            st.integers(min_value=-1000, max_value=1000),
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    scale = data.draw(st.integers(min_value=1, max_value=1000))
    shift = data.draw(st.integers(min_value=-1000, max_value=1000))

    arr = np.array(values, dtype=float)
    transformed = arr * float(scale) + float(shift)

    out1 = rank_inverse_normal(arr)
    out2 = rank_inverse_normal(transformed)
    np.testing.assert_allclose(out1, out2, rtol=0, atol=1e-12)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_rank_inverse_normal_mask_equivalence(data):
    n = data.draw(st.integers(min_value=1, max_value=120))
    values = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6
            ),
            min_size=n,
            max_size=n,
        )
    )
    mask = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))

    arr = np.array(values, dtype=float)
    mask_arr = np.array(mask, dtype=int)
    out = rank_inverse_normal(arr, mask=mask_arr)

    if not mask_arr.any():
        assert np.all(np.isnan(out))
        return

    sub = arr[mask_arr > 0]
    sub_out = rank_inverse_normal(sub)
    np.testing.assert_allclose(out[mask_arr > 0], sub_out, rtol=0, atol=1e-12)
    assert np.all(np.isnan(out[mask_arr <= 0]))


@settings(max_examples=200, deadline=None)
@given(st.integers(min_value=50, max_value=200))
def test_rank_inverse_normal_mean_std_large(n):
    values = np.arange(n, dtype=float)
    out = rank_inverse_normal(values)
    mean = float(np.mean(out))
    std = float(np.std(out))
    assert abs(mean) < 0.15
    assert 0.85 < std < 1.15


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_covariance_to_correlation_scale_invariance(data):
    n = data.draw(st.integers(min_value=2, max_value=12))
    entries = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-100, max_value=100
            ),
            min_size=n * n,
            max_size=n * n,
        )
    )
    mat = np.array(entries, dtype=float).reshape(n, n)
    mat = 0.5 * (mat + mat.T)
    diag = np.abs(np.diag(mat)) + 1e-3
    np.fill_diagonal(mat, diag)

    scale = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=1e-6, max_value=1e3)
    )
    corr1 = covariance_to_correlation(mat)
    corr2 = covariance_to_correlation(mat * scale)
    np.testing.assert_allclose(corr1, corr2, rtol=1e-10, atol=1e-10)


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=1e-6, max_value=1e6),
        min_size=1,
        max_size=50,
    )
)
def test_covariance_to_correlation_diagonal_identity(diag_vals):
    d = np.array(diag_vals, dtype=float)
    mat = np.diag(d)
    corr = covariance_to_correlation(mat)
    np.testing.assert_allclose(corr, np.eye(d.size), rtol=0, atol=1e-12)


def test_covariance_to_correlation_known_2x2():
    mat = np.array([[4.0, 2.0], [2.0, 9.0]], dtype=float)
    corr = covariance_to_correlation(mat)
    expected = np.array([[1.0, 1.0 / 3.0], [1.0 / 3.0, 1.0]], dtype=float)
    np.testing.assert_allclose(corr, expected, rtol=0, atol=1e-12)


def test_covariance_to_correlation_eps_clamps_diag():
    mat = np.array([[0.0, 2.0], [2.0, -1.0]], dtype=float)
    corr = covariance_to_correlation(mat, eps=1e-3)
    diag = np.array([1e-3, 1e-3], dtype=float)
    scale = np.sqrt(diag)
    expected = mat / np.outer(scale, scale)
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(corr, expected, rtol=1e-12, atol=1e-12)
