import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from orthoglmm import solver


@settings(max_examples=150, deadline=None)
@given(st.integers(min_value=1, max_value=200))
def test_safe_offset_mask_weights_defaults(n):
    off = solver._safe_offset(None, n)
    mask = solver._safe_mask(None, n)
    weights = solver._safe_weights(None, n)
    np.testing.assert_allclose(off, np.zeros(n, dtype=float))
    np.testing.assert_allclose(mask, np.ones(n, dtype=float))
    np.testing.assert_allclose(weights, np.ones(n, dtype=float))


@settings(max_examples=150, deadline=None)
@given(st.integers(min_value=1, max_value=200), st.integers(min_value=0, max_value=200))
def test_safe_vector_shape_mismatch_raises(n, m):
    if m == n:
        return
    vec = np.zeros(m, dtype=float)
    with pytest.raises(ValueError):
        solver._safe_offset(vec, n)
    with pytest.raises(ValueError):
        solver._safe_mask(vec, n)
    with pytest.raises(ValueError):
        solver._safe_weights(vec, n)


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_safe_covariates_shape_and_columns(data):
    n = data.draw(st.integers(min_value=1, max_value=120))
    k = data.draw(st.integers(min_value=1, max_value=8))
    flat = data.draw(st.booleans())

    if flat:
        cov = np.arange(n, dtype=float)
        cov_out, cols = solver._safe_covariates(cov, n)
        assert cov_out.shape == (n, 1)
        assert cols == 1
    else:
        cov = np.arange(n * k, dtype=float).reshape(n, k)
        cov_out, cols = solver._safe_covariates(cov, n)
        assert cov_out.shape == (n, k)
        assert cols == k


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_zscore_masked_mean_std(data):
    n = data.draw(st.integers(min_value=2, max_value=200))
    x = data.draw(st.lists(st.floats(allow_nan=False, allow_infinity=False, min_value=-100, max_value=100), min_size=n, max_size=n))
    mask = data.draw(st.lists(st.booleans(), min_size=n, max_size=n))
    mask_arr = np.array(mask, dtype=float)
    if not mask_arr.any():
        return

    z = np.asarray(solver._zscore(np.array(x, dtype=float), mask_arr), dtype=float)
    masked = z[mask_arr > 0]
    mean = float(np.mean(masked))
    var = float(np.var(masked))
    x_masked = np.array(x, dtype=float)[mask_arr > 0]
    x_var = float(np.var(x_masked))
    assert abs(mean) < 1e-7
    if x_var < 1e-12:
        assert var < 1e-6
    else:
        assert var > 0.0


def test_zscore_all_mask_zero_returns_input():
    x = np.array([1.0, 2.0, 3.0], dtype=float)
    mask = np.zeros_like(x)
    z = np.asarray(solver._zscore(x, mask), dtype=float)
    np.testing.assert_allclose(z, x, rtol=0, atol=1e-12)


def test_zscore_near_constant_masked_values_returns_zero():
    x = np.array([0.0] * 13 + [5.960464477539063e-08], dtype=float)
    mask = np.array([False] * 12 + [True, True], dtype=float)

    z = np.asarray(solver._zscore(x, mask), dtype=float)

    np.testing.assert_allclose(z[mask > 0], np.zeros(2), rtol=0, atol=1e-12)


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_pad_to_length_preserves_and_pads(data):
    n = data.draw(st.integers(min_value=0, max_value=100))
    target = data.draw(st.integers(min_value=n, max_value=n + 50))
    fill = data.draw(st.floats(allow_nan=False, allow_infinity=False, min_value=-100, max_value=100))
    arr = np.arange(n, dtype=float)
    out = solver.pad_to_length(arr, target_len=target, fill_value=fill)
    assert out.shape[0] == target
    np.testing.assert_allclose(out[:n], arr, rtol=0, atol=1e-12)
    if target > n:
        np.testing.assert_allclose(out[n:], np.full(target - n, fill, dtype=float), rtol=0, atol=1e-12)


def test_pad_to_length_raises_when_longer():
    arr = np.arange(5, dtype=float)
    with pytest.raises(ValueError):
        solver.pad_to_length(arr, target_len=3)


@settings(max_examples=80, deadline=None)
@given(st.integers(min_value=1, max_value=50))
def test_calculate_neff_from_cov_identity(n):
    P = np.eye(n, dtype=float)
    neff = solver.calculate_neff_from_cov(P)
    assert np.isfinite(neff)
    assert abs(neff - n) < 1e-3


@settings(max_examples=80, deadline=None)
@given(st.data())
def test_find_optimal_rho_bounds(data):
    n = data.draw(st.integers(min_value=2, max_value=40))
    P = np.eye(n, dtype=float)

    target_low = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=1.0, max_value=float(n) - 1e-3)
    )
    rho_low = solver.find_optimal_rho(P, target_neff=float(target_low))
    assert rho_low == 0.0

    target_high = float(n + data.draw(st.integers(min_value=1, max_value=20)))
    rho_high = solver.find_optimal_rho(P, target_neff=target_high)
    assert rho_high == 1.0
