from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_inference import (
    beta_variance_from_hessian,
    fixed_effect_stats,
    needs_firth_refit,
    wald_stats,
)
from orthoglmm.solver_types import SolverOptions


def test_wald_stats_matches_independent_normal_tail_formula():
    z, p = wald_stats(beta_hat=2.0, se_beta=0.5)

    assert z == 4.0
    assert p == pytest.approx(math.erfc(abs(z) / math.sqrt(2.0)), abs=1e-18)


def test_fixed_effect_stats_uses_beta_variance_formula():
    alpha, beta, se, z, p = fixed_effect_stats(np.array([1.5, -2.0]), 0.25)

    assert alpha == 1.5
    assert beta == -2.0
    assert se == 0.5
    assert z == -4.0
    assert p == pytest.approx(math.erfc(abs(z) / math.sqrt(2.0)), abs=1e-18)

    _alpha, _beta, bad_se, bad_z, bad_p = fixed_effect_stats(
        np.array([1.5, -2.0]), -1.0
    )
    assert np.isnan(bad_se)
    assert np.isnan(bad_z)
    assert np.isnan(bad_p)


def test_beta_variance_from_hessian_uses_direct_inverse_column():
    hessian = jnp.diag(jnp.array([2.0, 4.0, 8.0], dtype=jnp.float64))
    best = jnp.zeros(3, dtype=jnp.float64)
    opts = SolverOptions(hessian_jitter=0.0)

    var_beta, hessian_ok = beta_variance_from_hessian(
        best=best,
        hessian=hessian,
        opts=opts,
        n_fixed=2,
        dynamic_args=(),
    )

    assert hessian_ok is True
    assert var_beta == 0.25


def test_needs_firth_refit_detects_binary_separation_cell():
    separated = needs_firth_refit(
        x=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        mask=np.ones(6),
        beta_hat=1.0,
        se_beta=0.5,
        z_beta=2.0,
        hessian_ok=True,
        max_grad=0.0,
        grad_tol=1e-3,
    )
    balanced = needs_firth_refit(
        x=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        y=np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
        mask=np.ones(6),
        beta_hat=1.0,
        se_beta=0.5,
        z_beta=2.0,
        hessian_ok=True,
        max_grad=0.0,
        grad_tol=1e-3,
    )

    assert separated is True
    assert balanced is False


def test_fit_glmm_laplace_direct_core_smoke_path():
    x = np.array([0.0, 0.2, 0.8, 1.0, 0.1, 0.9])
    y = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    L = np.eye(len(x))
    opts = SolverOptions(
        maxiter=8,
        grad_tol=0.3,
        tol=5e-3,
        use_newton=True,
        use_firth=False,
    )

    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)

    assert np.isfinite(res.beta)
    assert np.isfinite(res.z_beta)
    assert 0.0 <= res.wald_p <= 1.0
