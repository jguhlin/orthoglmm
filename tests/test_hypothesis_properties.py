import numpy as np
from hypothesis import given, settings, strategies as st
from scipy import stats as sp_stats

from orthoglmm.statistics import (
    _average_ranks,
    rank_inverse_normal,
    covariance_to_correlation,
)
from orthoglmm.nulls import (
    isotonic_decreasing_fit,
    apply_isotonic_calibrator,
    _mid_p,
    mid_p_upper,
    lambda_null_quantile,
)
from orthoglmm.permutation import permute_within_blocks
from orthoglmm.pipeline_io import matrix_to_predictors
from orthoglmm.qq_plots import _qq_data, _lambda_gc_from_p


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
        min_size=0,
        max_size=50,
    )
)
def test_average_ranks_matches_scipy(values):
    arr = np.array(values, dtype=float)
    got = _average_ranks(arr)
    expected = sp_stats.rankdata(arr, method="average") - 1.0
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
        min_size=2,
        max_size=40,
        unique=True,
    )
)
def test_rank_inverse_normal_monotone_for_unique(values):
    arr = np.array(values, dtype=float)
    out = rank_inverse_normal(arr)
    order = np.argsort(arr)
    out_sorted = out[order]
    assert np.all(np.isfinite(out_sorted))
    assert np.all(np.diff(out_sorted) > 0)


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_rank_inverse_normal_respects_mask_and_nan(data):
    n = data.draw(st.integers(min_value=1, max_value=40))
    values = data.draw(
        st.lists(
            st.one_of(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6
                ),
                st.just(float("nan")),
            ),
            min_size=n,
            max_size=n,
        )
    )
    mask = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))

    arr = np.array(values, dtype=float)
    mask_arr = np.array(mask, dtype=int)
    out = rank_inverse_normal(arr, mask=mask_arr)

    for v, m, o in zip(arr, mask_arr, out):
        if not np.isfinite(v) or m <= 0:
            assert np.isnan(o)
        else:
            assert np.isfinite(o)


@settings(max_examples=100, deadline=None)
@given(
    st.integers(min_value=1, max_value=12),
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-100, max_value=100),
        min_size=1,
        max_size=144,
    ),
)
def test_covariance_to_correlation_basic_properties(n, entries):
    size = n * n
    vals = (entries * (size // max(len(entries), 1) + 1))[:size]
    arr = np.array(vals, dtype=float).reshape(n, n)
    arr = 0.5 * (arr + arr.T)
    diag = np.abs(np.diag(arr)) + 1e-3
    np.fill_diagonal(arr, diag)

    corr = covariance_to_correlation(arr)
    np.testing.assert_allclose(np.diag(corr), np.ones(n), rtol=0, atol=1e-12)
    np.testing.assert_allclose(corr, corr.T, rtol=1e-12, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_isotonic_decreasing_fit_is_monotone(data):
    n = data.draw(st.integers(min_value=1, max_value=40))
    x = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-1e3, max_value=1e3
            ),
            min_size=n,
            max_size=n,
        )
    )
    y = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-1e3, max_value=1e3
            ),
            min_size=n,
            max_size=n,
        )
    )

    xb, pb = isotonic_decreasing_fit(np.array(x, dtype=float), np.array(y, dtype=float))
    assert xb.shape == pb.shape
    if xb.size > 1:
        assert np.all(np.diff(xb) >= 0)
        assert np.all(np.diff(pb) <= 1e-12)


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_apply_isotonic_calibrator_bounds(data):
    n = data.draw(st.integers(min_value=1, max_value=30))
    z_grid = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-10, max_value=10
            ),
            min_size=n,
            max_size=n,
        )
    )
    p_grid = data.draw(
        st.lists(
            st.floats(allow_nan=False, allow_infinity=False, min_value=0, max_value=1),
            min_size=n,
            max_size=n,
        )
    )
    z_scores = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-20, max_value=20
            ),
            min_size=1,
            max_size=50,
        )
    )

    calib = {"z": z_grid, "p": p_grid}
    out = apply_isotonic_calibrator(np.array(z_scores, dtype=float), calib)
    assert np.all(out >= min(p_grid) - 1e-12)
    assert np.all(out <= max(p_grid) + 1e-12)


@settings(max_examples=100, deadline=None)
@given(
    st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10),
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10),
        min_size=1,
        max_size=200,
    ),
)
def test_mid_p_upper_matches_lambda_quantile(obs, pool):
    pool_arr = np.array(pool, dtype=float)
    p1 = mid_p_upper(float(obs), pool_arr)
    p2 = lambda_null_quantile(float(obs), pool_arr)
    assert np.isfinite(p1) and np.isfinite(p2)
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_mid_p_vector_matches_scalar_quantile(data):
    n = data.draw(st.integers(min_value=1, max_value=50))
    obs = data.draw(
        st.lists(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-5, max_value=5),
            min_size=n,
            max_size=n,
        )
    )
    pool = data.draw(
        st.lists(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-5, max_value=5),
            min_size=1,
            max_size=200,
        )
    )
    obs_arr = np.array(obs, dtype=float)
    pool_arr = np.array(pool, dtype=float)
    vec = _mid_p(obs_arr, pool_arr)
    for z, v in zip(obs_arr, vec):
        np.testing.assert_allclose(
            v, lambda_null_quantile(float(z), pool_arr), rtol=0, atol=1e-12
        )


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_permute_within_blocks_preserves_block_multisets(data):
    n = data.draw(st.integers(min_value=1, max_value=40))
    values = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-100, max_value=100
            ),
            min_size=n,
            max_size=n,
        )
    )
    sizes = data.draw(
        st.lists(st.integers(min_value=1, max_value=max(1, n)), min_size=1, max_size=10)
    )

    y = np.array(values, dtype=float)

    blocks = []
    idx = 0
    for sz in sizes:
        if idx >= n:
            break
        end = min(n, idx + sz)
        blocks.append(list(range(idx, end)))
        idx = end
    if idx < n:
        blocks.append(list(range(idx, n)))

    rng = np.random.default_rng(123)
    y_perm = permute_within_blocks(y, blocks, rng)

    for blk in blocks:
        blk_vals = np.sort(y[np.array(blk)])
        blk_perm = np.sort(y_perm[np.array(blk)])
        np.testing.assert_allclose(blk_vals, blk_perm, rtol=0, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10),
        min_size=1,
        max_size=60,
    )
)
def test_matrix_to_predictors_properties(values):
    row = np.array(values, dtype=float)
    presence, copynumber = matrix_to_predictors(row)
    np.testing.assert_array_equal(presence, (row > 0).astype(np.int32))
    np.testing.assert_array_equal(copynumber, row.astype(np.int32))


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-1, max_value=2),
            st.just(float("nan")),
        ),
        min_size=0,
        max_size=200,
    )
)
def test_qq_data_monotone_and_length(values):
    arr = np.array(values, dtype=float)
    valid = arr[np.isfinite(arr)]
    valid = valid[(valid > 0) & (valid <= 1)]
    x, y = _qq_data(arr)
    assert x.shape == y.shape
    assert x.size == valid.size
    if x.size > 1:
        assert np.all(np.diff(x) < 0)
        assert np.all(np.diff(y) <= 1e-12)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-1, max_value=2),
            st.just(float("nan")),
        ),
        min_size=0,
        max_size=200,
    )
)
def test_lambda_gc_from_p_handles_invalid(values):
    arr = np.array(values, dtype=float)
    p = arr[np.isfinite(arr)]
    p = p[(p > 0) & (p <= 1)]
    lam = _lambda_gc_from_p(arr)
    if p.size == 0:
        assert lam is None
    else:
        assert lam is not None
        assert np.isfinite(lam)
        assert lam >= 0
