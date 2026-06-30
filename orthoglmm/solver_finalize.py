"""Final inference assembly for deterministic GLMM fits."""

from __future__ import annotations

from typing import Literal

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from orthoglmm.solver_fit import InitialFitState, PqlFitState, PreparedFitInputs
from orthoglmm.solver_inference import (
    apply_firth_refit,
    beta_variance_from_hessian,
    wald_stats,
)
from orthoglmm.solver_pql import _pql_grad_hess_dynamic
from orthoglmm.solver_types import SolverOptions, SolverResult, _ci_from_beta
from orthoglmm.solver_utils import _calculate_neff_from_cholesky

Family = Literal["bernoulli", "poisson"]


def finalize_solver_result(
    *,
    prepared: PreparedFitInputs,
    initial: InitialFitState,
    pql_fit: PqlFitState,
    family: Family,
    opts: SolverOptions,
) -> SolverResult:
    """Compute uncertainty, optional Firth correction, and public result fields."""

    best = pql_fit.params
    res = pql_fit.optimizer_result
    success = bool(getattr(res, "success", False))
    best_np = np.asarray(best, dtype=np.float64)

    _, grad_best, hessian = _pql_grad_hess_dynamic(best, *pql_fit.dynamic_args)
    log_sigma_idx = 2 + prepared.n_covariates
    max_grad = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))
    converged = bool(success or (max_grad < opts.grad_tol))

    var_beta, hessian_ok = beta_variance_from_hessian(
        best=best,
        hessian=hessian,
        opts=opts,
        n_fixed=2 + prepared.n_covariates,
        dynamic_args=pql_fit.dynamic_args,
    )

    alpha_hat, beta_hat, se_beta, z_beta, wald_p = _fixed_effect_stats(
        best_np, var_beta
    )
    sigma_phylo = float(jnp.exp(best[log_sigma_idx]))
    alpha_hat, beta_hat, se_beta, z_beta, wald_p, max_grad, firth_status = (
        _apply_optional_firth(
            family=family,
            opts=opts,
            prepared=prepared,
            initial=initial,
            best_np=best_np,
            alpha_hat=alpha_hat,
            beta_hat=beta_hat,
            se_beta=se_beta,
            z_beta=z_beta,
            wald_p=wald_p,
            hessian_ok=hessian_ok,
            max_grad=max_grad,
        )
    )

    beta_ci_low, beta_ci_high, odds_ratio, odds_ratio_ci_low, odds_ratio_ci_high = (
        _ci_from_beta(beta_hat, se_beta)
    )

    return SolverResult(
        alpha=alpha_hat,
        beta=beta_hat,
        sigma_phylo=sigma_phylo,
        se_beta=se_beta,
        z_beta=z_beta,
        wald_p=wald_p,
        beta_ci_low=beta_ci_low,
        beta_ci_high=beta_ci_high,
        odds_ratio=odds_ratio,
        odds_ratio_ci_low=odds_ratio_ci_low,
        odds_ratio_ci_high=odds_ratio_ci_high,
        neff=_safe_neff(prepared),
        success=bool(res.success),
        converged=converged,
        max_grad=max_grad,
        n_iter=int(getattr(res, "nit", 0)),
        fun=float(res.fun),
        hessian_ok=hessian_ok,
        message=_solver_message(res, firth_status),
    )


def _fixed_effect_stats(
    best_np: np.ndarray, var_beta: float
) -> tuple[float, float, float, float, float]:
    alpha_hat = float(best_np[0])
    beta_hat = float(best_np[1])
    se_beta = (
        float(np.sqrt(var_beta))
        if np.isfinite(var_beta) and var_beta > 0
        else float("nan")
    )
    z_beta, wald_p = wald_stats(beta_hat, se_beta)
    return alpha_hat, beta_hat, se_beta, z_beta, wald_p


def _apply_optional_firth(
    *,
    family: Family,
    opts: SolverOptions,
    prepared: PreparedFitInputs,
    initial: InitialFitState,
    best_np: np.ndarray,
    alpha_hat: float,
    beta_hat: float,
    se_beta: float,
    z_beta: float,
    wald_p: float,
    hessian_ok: bool,
    max_grad: float,
) -> tuple[float, float, float, float, float, float, str | None]:
    firth = apply_firth_refit(
        family=family,
        opts=opts,
        alpha_hat=alpha_hat,
        beta_hat=beta_hat,
        se_beta=se_beta,
        z_beta=z_beta,
        wald_p=wald_p,
        hessian_ok=hessian_ok,
        max_grad=max_grad,
        x=prepared.x,
        y=prepared.y,
        mask=prepared.mask,
        warm=initial.warm_start,
        best_np=best_np,
        n_cov=prepared.n_covariates,
        covariates=prepared.covariates,
        offset=prepared.offset,
        weights=prepared.weights,
    )
    return (
        firth.alpha,
        firth.beta,
        firth.se,
        firth.z,
        firth.wald_p,
        firth.max_grad,
        firth.status,
    )


def _safe_neff(prepared: PreparedFitInputs) -> float | None:
    try:
        return _calculate_neff_from_cholesky(prepared.L)
    except Exception:
        return None


def _solver_message(res, firth_status: str | None) -> str:
    message_out = str(getattr(res, "message", ""))
    if firth_status:
        return f"{message_out}|{firth_status}" if message_out else firth_status
    return message_out
