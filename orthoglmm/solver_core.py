"""Core fixed-covariance PQL/Laplace GLMM fit orchestration."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from orthoglmm.solver_fit import (
    initialize_fit_state,
    prepare_fit_inputs,
    run_pql_outer_loop,
)
from orthoglmm.solver_inference import (
    apply_firth_refit,
    beta_variance_from_hessian,
    wald_stats,
)
from orthoglmm.solver_pql import _pql_grad_hess_dynamic
from orthoglmm.solver_types import SolverOptions, SolverResult, _ci_from_beta
from orthoglmm.solver_utils import _calculate_neff_from_cholesky

Array = jax.Array
Family = Literal["bernoulli", "poisson"]


def fit_glmm_laplace(
    x_pheno: Array | np.ndarray,
    y: Array | np.ndarray,
    L_phylo: Array | np.ndarray,
    *,
    offset: Optional[Array | np.ndarray] = None,
    covariates: Optional[Array | np.ndarray] = None,
    weights: Optional[Array | np.ndarray] = None,
    mask: Optional[Array | np.ndarray] = None,
    family: Family = "bernoulli",
    options: SolverOptions | None = None,
) -> SolverResult:
    """Fit the deterministic GLMM (Laplace/PQL) for a single orthogroup."""

    opts = options or SolverOptions()
    prepared = prepare_fit_inputs(
        x_pheno,
        y,
        L_phylo,
        offset=offset,
        covariates=covariates,
        weights=weights,
        mask=mask,
        opts=opts,
    )
    initial = initialize_fit_state(prepared, family, opts)
    pql_fit = run_pql_outer_loop(prepared, initial, family, opts)
    best = pql_fit.params
    res = pql_fit.optimizer_result
    success = bool(getattr(res, "success", False))
    best_np = np.asarray(best, dtype=np.float64)

    _, grad_best, H = _pql_grad_hess_dynamic(best, *pql_fit.dynamic_args)
    log_sigma_idx = 2 + prepared.n_covariates
    max_grad_fixed = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))
    max_grad = max_grad_fixed
    converged = bool(success or (max_grad_fixed < opts.grad_tol))

    n_fixed = 2 + prepared.n_covariates
    var_beta, hessian_ok = beta_variance_from_hessian(
        best=best,
        hessian=H,
        opts=opts,
        n_fixed=n_fixed,
        dynamic_args=pql_fit.dynamic_args,
    )

    alpha_hat = float(best_np[0])
    beta_hat = float(best_np[1])
    se_beta = (
        float(np.sqrt(var_beta))
        if np.isfinite(var_beta) and var_beta > 0
        else float("nan")
    )
    z_beta, wald_p = wald_stats(beta_hat, se_beta)

    sigma_phylo = float(jnp.exp(best[log_sigma_idx]))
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
    alpha_hat = firth.alpha
    beta_hat = firth.beta
    se_beta = firth.se
    z_beta = firth.z
    wald_p = firth.wald_p
    max_grad = firth.max_grad
    firth_status = firth.status
    neff = None
    try:
        neff = _calculate_neff_from_cholesky(prepared.L)
    except Exception:
        neff = None

    beta_ci_low, beta_ci_high, odds_ratio, odds_ratio_ci_low, odds_ratio_ci_high = (
        _ci_from_beta(beta_hat, se_beta)
    )

    message_out = str(getattr(res, "message", ""))
    if firth_status:
        message_out = f"{message_out}|{firth_status}" if message_out else firth_status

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
        neff=neff,
        success=bool(res.success),
        converged=converged,
        max_grad=max_grad,
        n_iter=int(getattr(res, "nit", 0)),
        fun=float(res.fun),
        hessian_ok=hessian_ok,
        message=message_out,
    )
