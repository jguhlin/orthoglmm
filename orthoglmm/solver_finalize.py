"""Final inference assembly for deterministic GLMM fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from orthoglmm.solver_fit import (  # noqa: E402
    InitialFitState,
    PqlFitState,
    PreparedFitInputs,
)
from orthoglmm.solver_firth import (  # noqa: E402
    FirthRefitData,
    FirthRefitRequest,
    FirthRefitStats,
    apply_firth_refit,
)
from orthoglmm.solver_inference import (  # noqa: E402
    HessianVarianceRequest,
    beta_variance_from_hessian,
    fixed_effect_stats,
)
from orthoglmm.solver_pql import _pql_grad_hess_dynamic  # noqa: E402
from orthoglmm.solver_types import SolverOptions, SolverResult, solver_effect_fields  # noqa: E402
from orthoglmm.solver_utils import (  # noqa: E402
    NUMERICAL_LINEAR_ALGEBRA_ERRORS,
    _calculate_neff_from_cholesky,
)

Family = Literal["bernoulli", "poisson"]


@dataclass(frozen=True)
class _FinalEffects:
    alpha: float
    beta: float
    se_beta: float
    z_beta: float
    wald_p: float
    max_grad: float
    firth_status: str | None = None


@dataclass(frozen=True)
class _FirthEffectRequest:
    family: Family
    opts: SolverOptions
    prepared: PreparedFitInputs
    initial: InitialFitState
    best_np: np.ndarray
    hessian_ok: bool
    effects: _FinalEffects


@dataclass(frozen=True)
class SolverFinalizationRequest:
    prepared: PreparedFitInputs
    initial: InitialFitState
    pql_fit: PqlFitState
    family: Family
    opts: SolverOptions


def finalize_solver_result(request: SolverFinalizationRequest) -> SolverResult:
    """Compute uncertainty, optional Firth correction, and public result fields."""

    prepared = request.prepared
    pql_fit = request.pql_fit
    opts = request.opts
    best = pql_fit.params
    res = pql_fit.optimizer_result
    success = bool(getattr(res, "success", False))
    best_np = np.asarray(best, dtype=np.float64)

    _, grad_best, hessian = _pql_grad_hess_dynamic(best, *pql_fit.dynamic_args)
    log_sigma_idx = 2 + prepared.n_covariates
    max_grad = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))
    converged = bool(success or (max_grad < opts.grad_tol))

    var_beta, hessian_ok = beta_variance_from_hessian(
        HessianVarianceRequest(
            best=best,
            hessian=hessian,
            opts=opts,
            n_fixed=2 + prepared.n_covariates,
            dynamic_args=pql_fit.dynamic_args,
        )
    )

    alpha_hat, beta_hat, se_beta, z_beta, wald_p = fixed_effect_stats(best_np, var_beta)
    sigma_phylo = float(jnp.exp(best[log_sigma_idx]))
    effects = _apply_firth_to_effects(
        _FirthEffectRequest(
            family=request.family,
            opts=opts,
            prepared=prepared,
            initial=request.initial,
            best_np=best_np,
            hessian_ok=hessian_ok,
            effects=_FinalEffects(
                alpha=alpha_hat,
                beta=beta_hat,
                se_beta=se_beta,
                z_beta=z_beta,
                wald_p=wald_p,
                max_grad=max_grad,
            ),
        )
    )

    return SolverResult(
        **solver_effect_fields(
            alpha=effects.alpha,
            beta=effects.beta,
            sigma_phylo=sigma_phylo,
            se_beta=effects.se_beta,
            z_beta=effects.z_beta,
            wald_p=effects.wald_p,
        ),
        neff=_safe_neff(prepared),
        success=bool(res.success),
        converged=converged,
        max_grad=effects.max_grad,
        n_iter=int(getattr(res, "nit", 0)),
        fun=float(res.fun),
        hessian_ok=hessian_ok,
        message=_solver_message(res, effects.firth_status),
    )


def _apply_firth_to_effects(request: _FirthEffectRequest) -> _FinalEffects:
    effects = request.effects
    firth = apply_firth_refit(
        FirthRefitRequest(
            family=request.family,
            opts=request.opts,
            stats=FirthRefitStats(
                alpha_hat=effects.alpha,
                beta_hat=effects.beta,
                se_beta=effects.se_beta,
                z_beta=effects.z_beta,
                wald_p=effects.wald_p,
                hessian_ok=request.hessian_ok,
                max_grad=effects.max_grad,
            ),
            data=FirthRefitData(
                x=request.prepared.x,
                y=request.prepared.y,
                mask=request.prepared.mask,
                warm=request.initial.warm_start,
                best_np=request.best_np,
                n_cov=request.prepared.n_covariates,
                covariates=request.prepared.covariates,
                offset=request.prepared.offset,
                weights=request.prepared.weights,
            ),
        )
    )
    return _FinalEffects(
        alpha=firth.alpha,
        beta=firth.beta,
        se_beta=firth.se,
        z_beta=firth.z,
        wald_p=firth.wald_p,
        max_grad=firth.max_grad,
        firth_status=firth.status,
    )


def _safe_neff(prepared: PreparedFitInputs) -> float | None:
    try:
        return _calculate_neff_from_cholesky(prepared.L)
    except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        return None


def _solver_message(res, firth_status: str | None) -> str:
    message_out = str(getattr(res, "message", ""))
    if firth_status:
        return f"{message_out}|{firth_status}" if message_out else firth_status
    return message_out
