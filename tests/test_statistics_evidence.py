import numpy as np
from hypothesis import given, settings, strategies as st
from scipy import stats

from orthoglmm.statistics import _average_ranks, covariance_to_correlation, rank_inverse_normal


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.integers(min_value=-20, max_value=20),
        min_size=0,
        max_size=200,
    )
)
def test_average_ranks_matches_scipy_average_rankdata(values):
    arr = np.array(values, dtype=float)

    got = _average_ranks(arr)
    expected = stats.rankdata(arr, method="average") - 1.0

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_rank_inverse_normal_matches_independent_blom_formula(data):
    n = data.draw(st.integers(min_value=1, max_value=150))
    values = data.draw(
        st.lists(
            st.one_of(
                st.floats(allow_nan=False, allow_infinity=False, min_value=-100, max_value=100),
                st.just(float("nan")),
            ),
            min_size=n,
            max_size=n,
        )
    )
    mask = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))
    offset = data.draw(st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=0.49))

    arr = np.array(values, dtype=float)
    mask_arr = np.array(mask, dtype=float)
    valid = np.isfinite(arr) & (mask_arr > 0)

    got = rank_inverse_normal(arr, mask=mask_arr, offset=offset)
    expected = np.full(n, np.nan, dtype=float)
    if np.any(valid):
        ranks = stats.rankdata(arr[valid], method="average") - 1.0
        denom = max(float(np.sum(valid)) + 1.0 - 2.0 * offset, 1e-8)
        uniforms = np.clip((ranks + 1.0 - offset) / denom, 1e-6, 1.0 - 1e-6)
        expected[valid] = stats.norm.ppf(uniforms)

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12, equal_nan=True)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.integers(min_value=-10000, max_value=10000), min_size=2, max_size=150, unique=True))
def test_rank_inverse_normal_is_antisymmetric_under_order_reversal(values):
    arr = np.array(values, dtype=float)

    out = rank_inverse_normal(arr)
    reversed_out = rank_inverse_normal(-arr)

    np.testing.assert_allclose(reversed_out, -out, rtol=0, atol=1e-12)


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_covariance_to_correlation_matches_matrix_standardization_for_psd_covariances(data):
    n = data.draw(st.integers(min_value=1, max_value=12))
    k = data.draw(st.integers(min_value=1, max_value=16))
    entries = data.draw(
        st.lists(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10),
            min_size=n * k,
            max_size=n * k,
        )
    )
    design = np.array(entries, dtype=float).reshape(n, k)
    cov = design @ design.T
    cov += np.eye(n) * 1e-9

    got = covariance_to_correlation(cov)
    std = np.sqrt(np.diag(cov))
    expected = cov / np.outer(std, std)
    np.fill_diagonal(expected, 1.0)

    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_covariance_to_correlation_preserves_psd_correlation_invariants(data):
    n = data.draw(st.integers(min_value=1, max_value=12))
    k = data.draw(st.integers(min_value=1, max_value=16))
    entries = data.draw(
        st.lists(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-5, max_value=5),
            min_size=n * k,
            max_size=n * k,
        )
    )
    design = np.array(entries, dtype=float).reshape(n, k)
    cov = design @ design.T
    cov += np.eye(n) * 1e-8

    corr = covariance_to_correlation(cov)

    np.testing.assert_allclose(corr, corr.T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.diag(corr), np.ones(n), rtol=0, atol=1e-12)
    assert np.max(np.abs(corr)) <= 1.0 + 1e-10
    assert float(np.linalg.eigvalsh(corr).min()) >= -1e-8
