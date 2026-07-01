from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from orthoglmm.solver_firth import FirthRefitDecision, needs_firth_refit
from orthoglmm.solver_inference import (
    HessianVarianceRequest,
    beta_variance_from_hessian,
    fixed_effect_stats,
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


def _hessian_request(best, hessian, opts) -> HessianVarianceRequest:
    return HessianVarianceRequest(
        best=best,
        hessian=hessian,
        opts=opts,
        n_fixed=2,
        dynamic_args=(),
    )


def test_beta_variance_from_hessian_uses_direct_inverse_column():
    hessian = jnp.diag(jnp.array([2.0, 4.0, 8.0], dtype=jnp.float64))
    best = jnp.zeros(3, dtype=jnp.float64)
    opts = SolverOptions(hessian_jitter=0.0)

    var_beta, hessian_ok = beta_variance_from_hessian(
        _hessian_request(best, hessian, opts)
    )

    assert hessian_ok is True
    assert var_beta == 0.25


def test_beta_variance_from_hessian_uses_schur_fallback(monkeypatch):
    hessian = jnp.array(
        [
            [4.0, 1.0, 1.0],
            [1.0, 9.0, 2.0],
            [1.0, 2.0, 5.0],
        ],
        dtype=jnp.float64,
    )
    best = jnp.zeros(3, dtype=jnp.float64)
    opts = SolverOptions(hessian_jitter=0.0)
    monkeypatch.setattr(
        "orthoglmm.solver_inference._direct_beta_variance",
        lambda _hessian: float("nan"),
    )

    var_beta, hessian_ok = beta_variance_from_hessian(
        _hessian_request(best, hessian, opts)
    )

    h_ff = np.asarray(hessian[:2, :2])
    h_fr = np.asarray(hessian[:2, 2:])
    h_rr = np.asarray(hessian[2:, 2:])
    expected = np.linalg.inv(h_ff - h_fr @ np.linalg.solve(h_rr, h_fr.T))[1, 1]
    assert hessian_ok is True
    assert var_beta == pytest.approx(float(expected), rel=0, abs=1e-12)


def test_beta_variance_from_hessian_uses_finite_difference_fallback(monkeypatch):
    hessian = jnp.eye(3, dtype=jnp.float64)
    best = jnp.zeros(3, dtype=jnp.float64)
    opts = SolverOptions(hessian_jitter=0.0)
    monkeypatch.setattr(
        "orthoglmm.solver_inference._direct_beta_variance",
        lambda _hessian: float("nan"),
    )
    monkeypatch.setattr(
        "orthoglmm.solver_inference._schur_beta_variance",
        lambda *_args: float("nan"),
    )
    monkeypatch.setattr(
        "orthoglmm.solver_inference._pql_loss_dynamic",
        lambda params, *_args: 2.0 * float(params[1] - 0.5) ** 2,
    )

    var_beta, hessian_ok = beta_variance_from_hessian(
        _hessian_request(best, hessian, opts)
    )

    assert hessian_ok is True
    assert var_beta == pytest.approx(1.0 / (4.0 + 1e-8), rel=1e-5)


def test_needs_firth_refit_detects_binary_separation_cell():
    separated = needs_firth_refit(
        FirthRefitDecision(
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
    )
    balanced = needs_firth_refit(
        FirthRefitDecision(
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
    )

    assert separated is True
    assert balanced is False
