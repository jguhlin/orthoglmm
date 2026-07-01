from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from orthoglmm.solver_firth import (
    _build_firth_design,
    _build_firth_design_padded,
    _firth_loss,
    _firth_loss_dynamic,
)


def test_build_firth_design_compacts_masked_rows_and_covariates():
    x = jnp.array([0.0, 1.0, 2.0, 3.0])
    covariates = jnp.array([[10.0], [11.0], [12.0], [13.0]])
    mask = jnp.array([1.0, 0.0, 1.0, 1.0])

    X, n_cov = _build_firth_design(x, covariates, mask)

    assert n_cov == 1
    np.testing.assert_allclose(
        X,
        np.array(
            [
                [1.0, 0.0, 10.0],
                [1.0, 2.0, 12.0],
                [1.0, 3.0, 13.0],
            ]
        ),
        rtol=0,
        atol=1e-12,
    )


def test_build_firth_design_padded_keeps_all_rows():
    X, n_cov = _build_firth_design_padded(jnp.array([0.0, 1.0]), jnp.array([2.0, 3.0]))

    assert n_cov == 1
    np.testing.assert_allclose(X, np.array([[1.0, 0.0, 2.0], [1.0, 1.0, 3.0]]))


def test_build_firth_design_handles_missing_covariates():
    X, n_cov = _build_firth_design(
        jnp.array([0.0, 1.0, 2.0]),
        None,
        jnp.array([1.0, 1.0, 1.0]),
    )

    assert n_cov == 0
    np.testing.assert_allclose(X, np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]))


def test_firth_dynamic_loss_matches_core_loss():
    X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = jnp.array([0.0, 1.0, 1.0])
    offset = jnp.array([0.1, 0.0, -0.1])
    weights = jnp.array([1.0, 0.5, 2.0])
    response = jnp.column_stack([y, offset, weights])
    beta = jnp.array([-0.25, 0.75])

    direct = _firth_loss(beta, X, response, ridge_lambda=0.05)
    dynamic = _firth_loss_dynamic(beta, X, response, 0.05)

    np.testing.assert_allclose(dynamic, direct, rtol=0, atol=1e-12)
