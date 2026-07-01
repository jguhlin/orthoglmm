import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy import stats
from statsmodels.stats.multitest import multipletests

from orthoglmm import statistics as stat_helpers
from orthoglmm.statistics import (
    _average_ranks,
    _rank_adjusted_values,
    bh_fdr,
    bh_fdr_testable_neutral,
    covariance_to_correlation,
    empirical_p_floor,
    lambda_gc_from_p,
    lambda_gc_from_z,
    lambda_tail_from_chi2,
    lambda_tail_from_p,
    mannwhitneyu_greater,
    max_stat_empirical_p,
    mid_p_from_abs,
    mid_p_from_abs_array,
    mid_p_lower,
    mid_p_lower_array,
    mid_p_upper,
    mid_p_upper_array,
    projected_empirical_q_floor,
    rank_inverse_normal,
    required_null_pool_size_for_q_floor,
    storey_qvalues,
    two_sided_p_from_z,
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
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-100, max_value=100
                ),
                st.just(float("nan")),
            ),
            min_size=n,
            max_size=n,
        )
    )
    mask = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))
    offset = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=0.49)
    )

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
@given(
    st.lists(
        st.integers(min_value=-10000, max_value=10000),
        min_size=2,
        max_size=150,
        unique=True,
    )
)
def test_rank_inverse_normal_is_antisymmetric_under_order_reversal(values):
    arr = np.array(values, dtype=float)

    out = rank_inverse_normal(arr)
    reversed_out = rank_inverse_normal(-arr)

    np.testing.assert_allclose(reversed_out, -out, rtol=0, atol=1e-12)


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_covariance_to_correlation_matches_matrix_standardization_for_psd_covariances(
    data,
):
    n = data.draw(st.integers(min_value=1, max_value=12))
    k = data.draw(st.integers(min_value=1, max_value=16))
    entries = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-10, max_value=10
            ),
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


def test_rank_adjusted_values_matches_explicit_monotone_formula():
    values = np.array([0.2, 0.01, 1.0, 0.04], dtype=float)
    scale = 0.75
    order = np.argsort(values)
    ranked = values[order]
    adjusted = scale * ranked * ranked.size / np.arange(1, ranked.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    expected = np.empty_like(adjusted)
    expected[order] = np.clip(adjusted, 0.0, 1.0)

    np.testing.assert_allclose(
        _rank_adjusted_values(values, scale=scale),
        expected,
        rtol=0,
        atol=1e-12,
    )


def test_bh_fdr_testable_neutral_excludes_untestable_rows_from_denominator():
    p = np.array([0.01, 0.5, 1.0, np.nan, 0.02, -0.1], dtype=float)
    testable = np.array([True, False, False, True, True, True])

    out = bh_fdr_testable_neutral(p, testable)
    valid_testable = np.array([True, False, False, False, True, False])
    expected = multipletests(p[valid_testable], method="fdr_bh")[1]

    np.testing.assert_allclose(out[valid_testable], expected, rtol=0, atol=1e-12)
    assert out[1] == 1.0
    assert out[2] == 1.0
    assert np.isnan(out[3])
    assert np.isnan(out[5])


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
    z = np.array([1.0, -2.0, np.nan, np.inf, "bad"], dtype=object)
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
    np.testing.assert_allclose(
        lambda_tail_from_p(p, 0.10), expected_tail, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        lambda_tail_from_chi2([0.1, 0.2, "bad", -1.0, 4.0], 0.10),
        np.quantile([0.1, 0.2, 4.0], 0.9) / stats.chi2.ppf(0.9, 1),
        rtol=0,
        atol=1e-12,
    )

    ks = uniform_ks(p)
    expected_ks = stats.kstest(valid_p_for_gc, "uniform")
    assert ks["ks_n"] == valid_p_for_gc.size
    np.testing.assert_allclose(ks["ks_d"], expected_ks.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ks["ks_p"], expected_ks.pvalue, rtol=0, atol=1e-12)


def test_mid_p_from_abs_matches_manual_count_and_invalid_behavior():
    pool = np.array([-2.0, -1.0, 1.0, 3.0, np.nan, np.inf], dtype=float)
    obs = -1.0
    abs_pool = np.array([2.0, 1.0, 1.0, 3.0], dtype=float)
    expected = (
        1.0 + np.sum(abs_pool > abs(obs)) + 0.5 * np.sum(abs_pool == abs(obs))
    ) / (1.0 + abs_pool.size)

    np.testing.assert_allclose(mid_p_from_abs(obs, pool), expected, rtol=0, atol=1e-12)
    assert np.isnan(mid_p_from_abs(np.nan, pool))
    assert np.isnan(mid_p_from_abs(1.0, [np.nan, np.inf]))
    assert np.isnan(mid_p_from_abs("bad", pool))
    assert np.isnan(mid_p_from_abs(1.0, ["bad"]))


def test_mid_p_upper_matches_manual_formula_and_vectorized_helper():
    pool = np.array([0.5, 1.0, 1.0, 2.0, np.nan, np.inf], dtype=float)
    obs = 1.0
    finite_pool = np.array([0.5, 1.0, 1.0, 2.0], dtype=float)
    expected = (1.0 + np.sum(finite_pool > obs) + 0.5 * np.sum(finite_pool == obs)) / (
        1.0 + finite_pool.size
    )

    np.testing.assert_allclose(mid_p_upper(obs, pool), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        mid_p_upper_array([obs, 2.0], pool)[0], expected, rtol=0, atol=1e-12
    )
    assert np.isnan(mid_p_upper(np.nan, pool))
    assert np.isnan(mid_p_upper("bad", pool))
    assert np.isnan(mid_p_upper(1.0, [np.nan, np.inf]))


def test_null_depth_projection_matches_explicit_empirical_floor_formula():
    current_q = 0.486
    current_n = 200
    target_q = 0.01

    expected_required = int(np.ceil(current_q * (current_n + 1.0) / target_q - 1.0))
    assert empirical_p_floor(current_n) == 1.0 / 201.0
    assert (
        required_null_pool_size_for_q_floor(current_q, current_n, target_q)
        == expected_required
    )
    expected_projected = current_q * (current_n + 1.0) / (expected_required + 1.0)
    np.testing.assert_allclose(
        projected_empirical_q_floor(current_q, current_n, expected_required),
        expected_projected,
        rtol=0,
        atol=1e-12,
    )
    assert expected_projected <= target_q
    assert np.isnan(empirical_p_floor(np.nan))
    assert required_null_pool_size_for_q_floor(np.nan, current_n, target_q) == -1
    assert np.isnan(projected_empirical_q_floor(current_q, -1, expected_required))


def test_mid_p_array_helpers_match_scalar_formulas():
    pool = np.array([-2.0, -1.0, 0.5, 0.5, 3.0, np.nan], dtype=float)
    obs = np.array([-1.0, 0.5, np.nan], dtype=float)

    np.testing.assert_allclose(
        mid_p_from_abs_array(obs, pool),
        np.array([mid_p_from_abs(obs[0], pool), mid_p_from_abs(obs[1], pool), np.nan]),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        mid_p_upper_array(obs, pool),
        np.array([mid_p_upper(obs[0], pool), mid_p_upper(obs[1], pool), np.nan]),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        mid_p_lower_array(obs, pool),
        np.array([mid_p_lower(obs[0], pool), mid_p_lower(obs[1], pool), np.nan]),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    assert np.isnan(mid_p_lower("bad", pool))


def test_max_stat_empirical_p_matches_plus_one_formula():
    pool = np.array([0.5, 2.0, 3.0, np.nan, np.inf], dtype=float)
    obs = 2.0
    expected = (1.0 + 2.0) / (1.0 + 3.0)

    np.testing.assert_allclose(
        max_stat_empirical_p(obs, pool), expected, rtol=0, atol=1e-12
    )
    assert np.isnan(max_stat_empirical_p(np.nan, pool))
    assert np.isnan(max_stat_empirical_p(1.0, [np.nan, np.inf]))
    assert np.isnan(max_stat_empirical_p("bad", pool))
    assert np.isnan(max_stat_empirical_p(1.0, ["bad"]))


def test_mannwhitneyu_greater_matches_scipy_and_drops_invalid_values():
    x = np.array([5.0, 4.0, np.nan, np.inf, "bad"], dtype=object)
    y = np.array([1.0, 2.0, -np.inf, np.nan], dtype=float)
    expected = stats.mannwhitneyu(
        np.array([5.0, 4.0]), np.array([1.0, 2.0]), alternative="greater"
    )

    got = mannwhitneyu_greater(x, y)

    np.testing.assert_allclose(got["u"], expected.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["p"], expected.pvalue, rtol=0, atol=1e-12)
    assert got["n_x"] == 2
    assert got["n_y"] == 2
    assert got["median_x"] == 4.5
    assert got["median_y"] == 1.5


def test_two_sided_p_from_z_uses_survival_tail_for_extreme_z():
    z = np.array([0.0, 2.0, 10.0, np.nan, np.inf], dtype=float)
    got = two_sided_p_from_z(z)
    expected = 2.0 * stats.norm.sf(np.abs(z[:3]))

    np.testing.assert_allclose(got[:3], expected, rtol=0, atol=0)
    assert got[2] > 0.0
    assert np.isnan(got[3])
    assert np.isnan(got[4])


def test_mannwhitneyu_greater_invalid_or_empty_groups_return_nan_with_counts():
    got = mannwhitneyu_greater([np.nan, np.inf], [1.0, 2.0])

    assert np.isnan(got["u"])
    assert np.isnan(got["p"])
    assert got["n_x"] == 0
    assert got["n_y"] == 2
    assert np.isnan(got["median_x"])
    assert np.isnan(got["median_y"])


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_max_stat_empirical_p_property_matches_explicit_count_and_monotonicity(data):
    pool_values = data.draw(
        st.lists(
            st.one_of(
                st.floats(
                    allow_nan=False,
                    allow_infinity=False,
                    min_value=-100.0,
                    max_value=100.0,
                ),
                st.just(float("nan")),
                st.just(float("inf")),
                st.just(float("-inf")),
            ),
            min_size=1,
            max_size=100,
        )
    )
    obs_low = data.draw(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-100.0, max_value=100.0
        )
    )
    delta = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=20.0)
    )
    obs_high = obs_low + delta

    pool = np.array(pool_values, dtype=float)
    valid_pool = pool[np.isfinite(pool)]
    got_low = max_stat_empirical_p(obs_low, pool)
    got_high = max_stat_empirical_p(obs_high, pool)

    if valid_pool.size == 0:
        assert np.isnan(got_low)
        assert np.isnan(got_high)
        return

    expected_low = (1.0 + np.sum(valid_pool >= obs_low)) / (1.0 + valid_pool.size)
    expected_high = (1.0 + np.sum(valid_pool >= obs_high)) / (1.0 + valid_pool.size)

    np.testing.assert_allclose(got_low, expected_low, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got_high, expected_high, rtol=0, atol=1e-12)
    assert 0.0 < got_high <= got_low <= 1.0


def test_pvalue_primitives_define_edge_case_behavior():
    p = np.array(
        [np.nan, np.inf, -0.1, 0.0, 1.0, 1.1, "0.5", "not-a-p-value"], dtype=object
    )

    mask = valid_p_mask(p)
    np.testing.assert_array_equal(
        mask, np.array([False, False, False, True, True, False, True, False])
    )
    out = bh_fdr(p)
    assert (
        np.isnan(out[0])
        and np.isnan(out[1])
        and np.isnan(out[2])
        and np.isnan(out[5])
        and np.isnan(out[7])
    )
    assert np.isfinite(out[3]) and np.isfinite(out[4]) and np.isfinite(out[6])
    assert lambda_gc_from_p([0.0, np.nan]) != lambda_gc_from_p([0.0, np.nan])
    assert lambda_gc_from_p([1.0]) == 0.0


def test_statistics_helpers_define_empty_and_invalid_edge_behavior(monkeypatch):
    with pytest.raises(ValueError, match="lam must be in"):
        storey_qvalues([0.1, 0.2], lam=1.0)

    assert np.all(np.isnan(bh_fdr([np.nan, np.inf, -0.1, 1.1])))
    assert np.all(np.isnan(storey_qvalues([np.nan, np.inf, -0.1, 1.1])))
    assert np.isnan(lambda_gc_from_z([np.nan, "bad"]))
    assert np.isnan(lambda_gc_from_p([0.0, np.nan]))
    assert np.isnan(lambda_tail_from_p([0.1, 0.2], 0.0))
    assert np.isnan(lambda_tail_from_p([0.0, 1.0, np.nan]))
    assert np.isnan(lambda_tail_from_chi2([], 0.1))
    assert np.isnan(lambda_tail_from_chi2([1.0], 0.0))

    ks = uniform_ks([np.nan, -0.1, 1.1])
    assert ks["ks_n"] == 0
    assert np.isnan(ks["ks_d"])
    assert np.isnan(ks["ks_p"])

    assert np.all(np.isnan(mid_p_from_abs_array([1.0, np.nan], [])))
    assert np.all(np.isnan(mid_p_upper_array([1.0, np.nan], [])))
    assert np.all(np.isnan(mid_p_lower_array([1.0, np.nan], [])))
    assert np.isnan(mid_p_lower(np.nan, [1.0, 2.0]))
    assert np.isnan(mid_p_lower("bad", [1.0, 2.0]))
    assert np.isnan(mid_p_lower(1.0, [np.nan, np.inf]))
    assert np.all(np.isnan(two_sided_p_from_z([np.nan, np.inf])))

    monkeypatch.setattr(
        stat_helpers.stats.chi2,
        "isf",
        lambda p, df: np.full_like(np.asarray(p, dtype=float), np.inf),
    )
    assert np.isnan(lambda_gc_from_p([0.1, 0.2]))
    assert np.isnan(lambda_tail_from_p([0.1, 0.2]))
