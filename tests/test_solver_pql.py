from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from orthoglmm.solver_pql import (
    LinearPredictorInput,
    _linear_predictor,
    _log_likelihood,
    _pql_loss,
    _pql_loss_dynamic,
)


def test_log_likelihood_matches_manual_gaussian_formula():
    y = jnp.array([1.0, 2.0, 4.0])
    eta = jnp.array([1.5, 1.0, 3.5])
    mask = jnp.array([1.0, 0.0, 1.0])
    weights = jnp.array([2.0, 1.0, 0.5])

    got = _log_likelihood(y, eta, "gaussian", mask, weights)
    expected = jnp.sum(-0.5 * (y - eta) ** 2 * weights * mask)

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_pql_dynamic_loss_matches_core_loss():
    x = jnp.array([0.0, 1.0, 0.5])
    y = jnp.array([0.0, 1.0, 1.0])
    L = jnp.eye(3)
    offset = jnp.zeros(3)
    mask = jnp.ones(3)
    covariates = jnp.array([[1.0], [0.0], [0.5]])
    weights = jnp.ones(3)
    params = jnp.array([0.1, 0.3, -0.2, -1.0, 0.0, 0.1, -0.1])
    kwargs = dict(
        x_pheno=x,
        y=y,
        L_phylo=L,
        offset=offset,
        mask=mask,
        covariates=covariates,
        weights=weights,
        ridge_lambda=0.05,
        ridge_lambda_cov=0.1,
        focal_ridge_lambda=0.2,
        family="bernoulli",
        clamp_small_sigma=False,
    )

    direct = _pql_loss(params, **kwargs)
    dynamic = _pql_loss_dynamic(params, *kwargs.values())

    np.testing.assert_allclose(dynamic, direct, rtol=0, atol=1e-12)


def test_linear_predictor_includes_covariates_and_phylo_effect():
    x = jnp.array([0.0, 1.0])
    offset = jnp.array([0.5, -0.5])
    covariates = jnp.array([[2.0], [3.0]])
    L = jnp.eye(2)
    mask = jnp.ones(2)
    params = jnp.array([1.0, 0.25, 0.5, 0.0, 0.1, -0.2])

    got = _linear_predictor(
        params,
        LinearPredictorInput(
            x_pheno=x,
            offset=offset,
            covariates=covariates,
            L_phylo=L,
            mask=mask,
        ),
    )
    expected = jnp.array([1.0, 1.0]) + 0.25 * x + offset + 0.5 * covariates[:, 0]
    expected = expected + jnp.array([0.1, -0.2])

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
