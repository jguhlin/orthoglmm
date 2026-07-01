"""Inference and bias-correction helpers for deterministic GLMM fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402

from orthoglmm.solver_pql import _pql_loss_dynamic  # noqa: E402
from orthoglmm.solver_utils import NUMERICAL_LINEAR_ALGEBRA_ERRORS  # noqa: E402
from orthoglmm.statistics import two_sided_p_from_z  # noqa: E402


@dataclass(frozen=True)
class HessianVarianceRequest:
    best: jax.Array
    hessian: jax.Array
    opts: object
    n_fixed: int
    dynamic_args: tuple


def beta_variance_from_hessian(request: HessianVarianceRequest) -> tuple[float, bool]:
    """Estimate focal-beta variance from Hessian with Schur/finite-diff fallback."""

    h_reg = request.hessian + request.opts.hessian_jitter * jnp.eye(
        request.hessian.shape[0]
    )
    hessian_ok = True
    for estimator in (
        lambda: _direct_beta_variance(h_reg),
        lambda: _schur_beta_variance(
            h_reg, request.n_fixed, request.opts.hessian_jitter
        ),
        lambda: _finite_diff_beta_variance(request.best, request.dynamic_args),
    ):
        var_beta, estimator_ok = _try_beta_variance_estimator(estimator)
        if not estimator_ok:
            hessian_ok = False
            continue
        if np.isfinite(var_beta) and var_beta > 0:
            return var_beta, hessian_ok
    return float("nan"), hessian_ok


def _try_beta_variance_estimator(estimator) -> tuple[float, bool]:
    try:
        return float(estimator()), True
    except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        return float("nan"), False


def _direct_beta_variance(h_reg) -> float:
    chol = jnp.linalg.cholesky(h_reg)
    e_beta = jnp.zeros((h_reg.shape[0],), dtype=h_reg.dtype).at[1].set(1.0)
    beta_col = jsp.linalg.cho_solve((chol, True), e_beta)
    return float(beta_col[1])


def _schur_beta_variance(h_reg, n_fixed: int, hessian_jitter: float) -> float:
    h_ff = h_reg[:n_fixed, :n_fixed]
    h_fr = h_reg[:n_fixed, n_fixed:]
    h_rr = h_reg[n_fixed:, n_fixed:]
    schur = h_ff - h_fr @ jnp.linalg.solve(h_rr, h_fr.T)
    schur_reg = schur + hessian_jitter * jnp.eye(schur.shape[0])
    return float(jnp.linalg.inv(schur_reg)[1, 1])


def _finite_diff_beta_variance(best, dynamic_args) -> float:
    eps = 1e-4
    b0 = float(best[1])
    f_plus = _pql_loss_dynamic(best.at[1].set(b0 + eps), *dynamic_args)
    f_minus = _pql_loss_dynamic(best.at[1].set(b0 - eps), *dynamic_args)
    f0 = _pql_loss_dynamic(best.at[1].set(b0), *dynamic_args)
    second = (f_plus - 2 * f0 + f_minus) / (eps**2)
    return float(1.0 / (second + 1e-8)) if np.isfinite(second) and second > 0 else float("nan")


def wald_stats(beta_hat: float, se_beta: float) -> tuple[float, float]:
    z_beta = (
        float(beta_hat / se_beta)
        if np.isfinite(se_beta) and se_beta > 0
        else float("nan")
    )
    p_val = float(two_sided_p_from_z([z_beta])[0])
    return z_beta, p_val


def fixed_effect_stats(
    best: np.ndarray,
    var_beta: float,
) -> tuple[float, float, float, float, float]:
    alpha_hat = float(best[0])
    beta_hat = float(best[1])
    se_beta = (
        float(np.sqrt(var_beta))
        if np.isfinite(var_beta) and var_beta > 0
        else float("nan")
    )
    z_beta, wald_p = wald_stats(beta_hat, se_beta)
    return alpha_hat, beta_hat, se_beta, z_beta, wald_p
