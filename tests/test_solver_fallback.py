from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from orthoglmm.solver_fallback import (
    RidgeFallbackRequest,
    _finite_fallback_inputs,
    _ridge_se_from_weights,
    _ridge_logistic_beta_se,
    _wald_z_and_p,
    _warm_start,
    solve_ridge_fallback,
)


def test_warm_start_gaussian_matches_independent_least_squares():
    x = np.array([-1.0, 0.0, 1.0, 2.0])
    y = 1.5 + 0.75 * x

    warm = _warm_start(x, y, "gaussian")

    expected = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), y, rcond=None)[0]
    np.testing.assert_allclose(warm, expected, rtol=0, atol=1e-12)


def test_finite_fallback_inputs_filters_nonfinite_rows_and_reports_counts():
    x = np.array([0.0, 1.0, np.nan, 2.0])
    y = np.array([1.0, 0.0, 1.0, 3.0])
    cov = np.array([[1.0], [np.nan], [2.0], [3.0]])
    weights = np.array([1.0, 2.0, 3.0, np.inf])

    x_out, y_out, cov_out, weights_out, diag = _finite_fallback_inputs(
        x, y, cov, weights
    )

    np.testing.assert_array_equal(x_out, [0.0])
    np.testing.assert_array_equal(y_out, [1.0])
    np.testing.assert_array_equal(cov_out, [[1.0]])
    np.testing.assert_array_equal(weights_out, [1.0])
    assert diag == {
        "n_input_observations": 4,
        "n_solver_observations": 1,
        "n_solver_dropped_nonfinite": 3,
    }


def test_solve_ridge_fallback_gaussian_matches_penalized_normal_equations():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    ridge = 0.5

    out = solve_ridge_fallback(x, y, family="gaussian", ridge_lambda=ridge)

    X = np.column_stack([np.ones_like(x), x])
    H = X.T @ X + np.diag([0.0, ridge])
    coef = np.linalg.solve(H, X.T @ y)
    assert out["beta"] == pytest.approx(float(coef[1]), abs=1e-12)
    assert out["method"] == "fallback_ridge"
    assert out["success"] is True


def test_solve_ridge_fallback_request_matches_keyword_api():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    by_keyword = solve_ridge_fallback(x, y, family="gaussian", ridge_lambda=0.5)
    by_request = solve_ridge_fallback(
        RidgeFallbackRequest(x_pheno=x, y=y, family="gaussian", ridge_lambda=0.5)
    )

    assert by_request["beta"] == pytest.approx(by_keyword["beta"])
    assert by_request["se_beta"] == pytest.approx(by_keyword["se_beta"])


def test_ridge_se_from_weights_matches_explicit_penalized_inverse():
    x_feat = np.array([[0.0, 1.0], [1.0, -1.0], [2.0, 0.5], [3.0, 1.5]])
    weights = np.array([0.5, 1.0, 1.5, 2.0])
    ridge = 0.25

    se = _ridge_se_from_weights(x_feat, weights, ridge)

    X = np.column_stack([np.ones(x_feat.shape[0]), x_feat])
    penalty = np.diag([0.0, ridge, ridge])
    cov = np.linalg.inv(X.T @ (weights[:, None] * X) + penalty)
    expected = np.sqrt(cov[1, 1])
    assert se == pytest.approx(expected, rel=0, abs=1e-12)


def test_wald_z_and_p_matches_normal_tail_formula():
    z, p = _wald_z_and_p(beta=1.5, se=0.5)

    assert z == 3.0
    assert p == pytest.approx(math.erfc(abs(z) / math.sqrt(2.0)))


def test_wald_z_and_p_reports_nan_for_invalid_standard_error():
    z, p = _wald_z_and_p(beta=1.5, se=0.0)

    assert np.isnan(z)
    assert np.isnan(p)


def test_ridge_logistic_beta_se_returns_positive_standard_error():
    x = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float64)
    y = jnp.array([0.0, 1.0, 0.0, 1.0], dtype=jnp.float64)

    beta, se = _ridge_logistic_beta_se(x, y, ridge_lambda=0.25)

    assert np.isfinite(float(beta))
    assert float(se) > 0.0
