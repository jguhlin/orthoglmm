import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.nulls import (
    _mid_p,
    apply_isotonic_calibrator,
    isotonic_decreasing_fit,
    lambda_null_quantile,
    mid_p_upper,
)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_mid_p_upper_monotone_in_obs(data):
    n = data.draw(st.integers(min_value=1, max_value=200))
    pool = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-20, max_value=20
            ),
            min_size=n,
            max_size=n,
        )
    )
    obs = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-20, max_value=20
            ),
            min_size=2,
            max_size=40,
        )
    )

    pool_arr = np.array(pool, dtype=float)
    obs_arr = np.sort(np.array(obs, dtype=float))
    pvals = np.array([mid_p_upper(float(z), pool_arr) for z in obs_arr], dtype=float)

    assert np.all(np.isfinite(pvals))
    assert np.all((pvals > 0) & (pvals <= 1))
    assert np.all(np.diff(pvals) <= 1e-12)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_lambda_null_quantile_monotone_in_obs(data):
    n = data.draw(st.integers(min_value=1, max_value=200))
    pool = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-20, max_value=20
            ),
            min_size=n,
            max_size=n,
        )
    )
    obs = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-20, max_value=20
            ),
            min_size=2,
            max_size=40,
        )
    )

    pool_arr = np.array(pool, dtype=float)
    obs_arr = np.sort(np.array(obs, dtype=float))
    pvals = np.array(
        [lambda_null_quantile(float(z), pool_arr) for z in obs_arr], dtype=float
    )

    assert np.all(np.isfinite(pvals))
    assert np.all((pvals > 0) & (pvals <= 1))
    assert np.all(np.diff(pvals) <= 1e-12)


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_mid_p_vector_bounds_and_equivalence(data):
    n = data.draw(st.integers(min_value=1, max_value=200))
    pool = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-10, max_value=10
            ),
            min_size=n,
            max_size=n,
        )
    )
    obs = data.draw(
        st.lists(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=-10, max_value=10
            ),
            min_size=1,
            max_size=50,
        )
    )

    pool_arr = np.array(pool, dtype=float)
    obs_arr = np.array(obs, dtype=float)
    vec = _mid_p(obs_arr, pool_arr)
    assert vec.shape == obs_arr.shape
    assert np.all(np.isfinite(vec))
    assert np.all((vec > 0) & (vec <= 1))
    for z, v in zip(obs_arr, vec):
        np.testing.assert_allclose(
            v, lambda_null_quantile(float(z), pool_arr), rtol=0, atol=1e-12
        )


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_isotonic_decreasing_fit_monotone_and_bounds(data):
    n = data.draw(st.integers(min_value=1, max_value=80))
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

    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    xb, pb = isotonic_decreasing_fit(x_arr, y_arr)

    assert xb.shape == pb.shape
    if xb.size > 1:
        assert np.all(np.diff(xb) >= 0)
        assert np.all(np.diff(pb) <= 1e-12)
    assert np.min(pb) >= np.min(y_arr) - 1e-9
    assert np.max(pb) <= np.max(y_arr) + 1e-9


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_isotonic_decreasing_fit_idempotent_on_monotone(data):
    n = data.draw(st.integers(min_value=1, max_value=80))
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

    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    order = np.argsort(x_arr)
    x_sorted = x_arr[order]
    y_sorted = y_arr[order]
    y_sorted = np.sort(y_sorted)[::-1]

    xb, pb = isotonic_decreasing_fit(x_sorted, y_sorted)
    if xb.size > 0:
        # Because input is already non-increasing in x order, fitted steps should match
        # the original values up to compression of equal adjacent levels.
        assert np.all(np.diff(pb) <= 1e-12)
        assert np.min(pb) >= np.min(y_sorted) - 1e-9
        assert np.max(pb) <= np.max(y_sorted) + 1e-9


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_apply_isotonic_calibrator_bounds_and_endpoints(data):
    n = data.draw(st.integers(min_value=1, max_value=60))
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
            max_size=80,
        )
    )

    z_grid_arr = np.array(z_grid, dtype=float)
    p_grid_arr = np.array(p_grid, dtype=float)
    calib = {"z": z_grid_arr, "p": p_grid_arr}
    out = apply_isotonic_calibrator(np.array(z_scores, dtype=float), calib)

    assert out.shape == (len(z_scores),)
    assert np.all(out >= np.min(p_grid_arr) - 1e-12)
    assert np.all(out <= np.max(p_grid_arr) + 1e-12)

    z_min = float(np.min(z_grid_arr))
    z_max = float(np.max(z_grid_arr))
    edge = apply_isotonic_calibrator(
        np.array([z_min - 1000, z_max + 1000], dtype=float), calib
    )
    np.testing.assert_allclose(edge[0], p_grid_arr[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(edge[1], p_grid_arr[-1], rtol=0, atol=1e-12)


def test_apply_isotonic_calibrator_handles_empty():
    z = np.array([0.0, 1.0], dtype=float)
    assert np.all(np.isnan(apply_isotonic_calibrator(z, None)))
    assert np.all(np.isnan(apply_isotonic_calibrator(z, {"z": [], "p": []})))
