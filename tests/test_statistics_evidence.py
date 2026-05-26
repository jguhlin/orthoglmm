import numpy as np
from hypothesis import given, settings, strategies as st
from scipy import stats
from statsmodels.stats.multitest import multipletests

from orthoglmm.statistics import (
    _average_ranks,
    bh_fdr,
    covariance_to_correlation,
    lambda_gc_from_p,
    lambda_gc_from_z,
    lambda_tail_from_p,
    mid_p_from_abs,
    rank_inverse_normal,
    storey_qvalues,
    uniform_ks,
    valid_p_mask,
)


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


def test_bh_fdr_matches_statsmodels_and_preserves_invalid_values():
    p = np.array([0.04, np.nan, 0.01, np.inf, -0.2, 0.7, 1.2, 0.0, 1.0], dtype=float)

    out = bh_fdr(p)
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    expected = multipletests(p[valid], method="fdr_bh")[1]

    assert np.array_equal(valid_p_mask(p), valid)
    assert np.array_equal(np.isnan(out), ~valid)
    np.testing.assert_allclose(out[valid], expected, rtol=0, atol=1e-12)


def test_storey_qvalues_match_explicit_formula_and_preserve_invalid_values():
    p = np.array([0.01, 0.2, 0.8, np.nan, -1.0, 1.0, np.inf], dtype=float)
    lam = 0.5
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    valid_p = p[valid]
    pi0 = min(1.0, max(0.0, float(np.mean(valid_p > lam) / (1.0 - lam))))
    order = np.argsort(valid_p)
    ranked = valid_p[order]
    q = pi0 * ranked * valid_p.size / np.arange(1, valid_p.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    expected_valid = np.empty_like(q)
    expected_valid[order] = np.clip(q, 0.0, 1.0)

    out = storey_qvalues(p, lam=lam)

    assert np.array_equal(np.isnan(out), ~valid)
    np.testing.assert_allclose(out[valid], expected_valid, rtol=0, atol=1e-12)


def test_lambda_and_uniform_ks_match_explicit_formulas():
    z = np.array([1.0, -2.0, np.nan, np.inf], dtype=float)
    p = np.array([0.001, 0.05, 0.2, 0.5, 1.0, np.nan, -0.1, 1.1], dtype=float)

    expected_z = np.median(np.array([1.0, 4.0])) / stats.chi2.ppf(0.5, 1)
    np.testing.assert_allclose(lambda_gc_from_z(z), expected_z, rtol=0, atol=1e-12)

    valid_p_for_gc = np.array([0.001, 0.05, 0.2, 0.5, 1.0], dtype=float)
    chi = stats.chi2.isf(valid_p_for_gc, 1)
    expected_gc = np.median(chi[np.isfinite(chi)]) / stats.chi2.ppf(0.5, 1)
    np.testing.assert_allclose(lambda_gc_from_p(p), expected_gc, rtol=0, atol=1e-12)

    valid_p_for_tail = np.array([0.001, 0.05, 0.2, 0.5], dtype=float)
    chi_tail = stats.chi2.isf(valid_p_for_tail, 1)
    expected_tail = np.quantile(chi_tail, 0.9) / stats.chi2.ppf(0.9, 1)
    np.testing.assert_allclose(lambda_tail_from_p(p, 0.10), expected_tail, rtol=0, atol=1e-12)

    ks = uniform_ks(p)
    expected_ks = stats.kstest(valid_p_for_gc, "uniform")
    assert ks["ks_n"] == valid_p_for_gc.size
    np.testing.assert_allclose(ks["ks_d"], expected_ks.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ks["ks_p"], expected_ks.pvalue, rtol=0, atol=1e-12)


def test_mid_p_from_abs_matches_manual_count_and_invalid_behavior():
    pool = np.array([-2.0, -1.0, 1.0, 3.0, np.nan, np.inf], dtype=float)
    obs = -1.0
    abs_pool = np.array([2.0, 1.0, 1.0, 3.0], dtype=float)
    expected = (1.0 + np.sum(abs_pool > abs(obs)) + 0.5 * np.sum(abs_pool == abs(obs))) / (1.0 + abs_pool.size)

    np.testing.assert_allclose(mid_p_from_abs(obs, pool), expected, rtol=0, atol=1e-12)
    assert np.isnan(mid_p_from_abs(np.nan, pool))
    assert np.isnan(mid_p_from_abs(1.0, [np.nan, np.inf]))


def test_pvalue_primitives_define_edge_case_behavior():
    p = np.array([np.nan, np.inf, -0.1, 0.0, 1.0, 1.1, "0.5", "not-a-p-value"], dtype=object)

    mask = valid_p_mask(p)
    np.testing.assert_array_equal(mask, np.array([False, False, False, True, True, False, True, False]))
    out = bh_fdr(p)
    assert np.isnan(out[0]) and np.isnan(out[1]) and np.isnan(out[2]) and np.isnan(out[5]) and np.isnan(out[7])
    assert np.isfinite(out[3]) and np.isfinite(out[4]) and np.isfinite(out[6])
    assert lambda_gc_from_p([0.0, np.nan]) != lambda_gc_from_p([0.0, np.nan])
    assert lambda_gc_from_p([1.0]) == 0.0
