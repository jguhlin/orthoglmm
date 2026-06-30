"""Core fixed-covariance PQL/Laplace GLMM fit orchestration."""

from __future__ import annotations

import functools
from typing import Literal, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from orthoglmm.solver_fallback import _warm_start
from orthoglmm.solver_inference import (
    apply_firth_refit,
    beta_variance_from_hessian,
    wald_stats,
)
from orthoglmm.solver_optim import run_pql_optimizer
from orthoglmm.solver_pql import (
    _linear_predictor,
    _pql_grad_hess_dynamic,
    _pql_loss,
)
from orthoglmm.solver_types import SolverOptions, SolverResult, _ci_from_beta
from orthoglmm.solver_utils import (
    _calculate_neff_from_cholesky,
    _safe_covariates,
    _safe_mask,
    _safe_offset,
    _safe_weights,
    _zscore,
)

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

    x_raw = jnp.asarray(x_pheno, dtype=jnp.float64)
    y_raw = jnp.asarray(y, dtype=jnp.float64)
    L_raw = jnp.asarray(L_phylo, dtype=jnp.float64)
    n_raw = x_raw.shape[0]

    offset_arr = _safe_offset(offset, n_raw)
    mask_arr = _safe_mask(mask, n_raw)
    cov_arr, n_cov = _safe_covariates(covariates, n_raw)
    weights_arr = _safe_weights(weights, n_raw)

    # Optional compacting for tiny neff (mask pruning)
    x = x_raw
    y_arr = y_raw
    L = L_raw
    cov_used = cov_arr
    weights_used = weights_arr
    if opts.compact_if_neff_lt and float(opts.compact_if_neff_lt) > 0:
        idx = jnp.where(mask_arr > 0)[0]
        # if using neff threshold, compute coarse neff on raw L
        try:
            neff_est = _calculate_neff_from_cholesky(
                jnp.linalg.cholesky(L_raw + 1e-4 * jnp.eye(n_raw))
            )
        except Exception:
            neff_est = float(n_raw)
        if neff_est < opts.compact_if_neff_lt and idx.size > 0:
            x = x_raw[idx]
            y_arr = y_raw[idx]
            L = L_raw[jnp.ix_(idx, idx)]
            offset_arr = offset_arr[idx]
            mask_arr = jnp.ones_like(x)
            weights_used = weights_arr[idx]
            if cov_arr is not None:
                cov_used = cov_arr[idx]

    n = x.shape[0]
    if L.shape != (n, n):
        raise ValueError(f"L_phylo shape {L.shape} does not match n={n}")

    if opts.standardize:
        x = _zscore(x, mask_arr)
        if cov_used is not None:
            cov_cols = []
            for j in range(cov_used.shape[1]):
                cov_cols.append(_zscore(cov_used[:, j], mask_arr))
            cov_used = jnp.stack(cov_cols, axis=1)

    n_cov_used = int(cov_used.shape[1]) if cov_used is not None else 0
    cov_dynamic = (
        cov_used if cov_used is not None else jnp.zeros((n, 0), dtype=jnp.float64)
    )

    mask_np = np.asarray(mask_arr)
    warm = _warm_start(
        np.asarray(x)[mask_np > 0], np.asarray(y_arr)[mask_np > 0], family
    )
    eta_fixed = warm[0] + warm[1] * np.asarray(x)
    if family == "bernoulli":
        mu = 1.0 / (1.0 + np.exp(-eta_fixed))
        residuals = np.asarray(y_arr) - mu
    elif family == "poisson":
        mu = np.exp(eta_fixed)
        residuals = np.asarray(y_arr) - mu
    else:
        residuals = np.zeros_like(x)
    u_init = 0.1 * (np.asarray(L).T @ residuals)
    gamma_init = (
        jnp.zeros((n_cov,), dtype=jnp.float64)
        if cov_used is not None
        else jnp.array([], dtype=jnp.float64)
    )
    init_params = jnp.concatenate(
        [
            jnp.asarray(warm[0:1]),
            jnp.asarray(warm[1:2]),
            gamma_init,
            jnp.array([-1.0]),
            jnp.asarray(u_init, dtype=jnp.float64),
        ]
    )

    ridge_lambda_cov = float(opts.ridge_lambda)

    if family == "bernoulli":
        focal_lambda_base = float(opts.focal_ridge_lambda)
    else:
        lam = opts.focal_ridge_lambda_poisson
        if lam is None:
            lam = opts.ridge_lambda
        focal_lambda_base = float(lam)

    def _build_loss(y_target, w_target, fam):
        return functools.partial(
            _pql_loss,
            x_pheno=x,
            y=jnp.asarray(y_target, dtype=jnp.float64),
            L_phylo=L,
            offset=offset_arr,
            mask=mask_arr,
            covariates=cov_dynamic,
            weights=jnp.asarray(w_target, dtype=jnp.float64),
            ridge_lambda=opts.ridge_lambda,
            ridge_lambda_cov=ridge_lambda_cov,
            focal_ridge_lambda=focal_lambda_base,
            family=fam,
            clamp_small_sigma=opts.clamp_small_sigma,
        )

    def _dynamic_loss_args(y_target, w_target, fam):
        return (
            x,
            jnp.asarray(y_target, dtype=jnp.float64),
            L,
            offset_arr,
            mask_arr,
            cov_dynamic,
            jnp.asarray(w_target, dtype=jnp.float64),
            float(opts.ridge_lambda),
            float(ridge_lambda_cov),
            float(focal_lambda_base),
            fam,
            bool(opts.clamp_small_sigma),
        )

    total_iters = max(1, int(opts.pql_iterations))
    current_family = family
    current_y = y_arr
    current_weights = weights_used
    params = init_params
    res = None
    dynamic_args_final = None
    prev_working_y = None
    for iter_idx in range(total_iters):
        loss_fn = _build_loss(current_y, current_weights, current_family)
        dynamic_args = _dynamic_loss_args(current_y, current_weights, current_family)
        params, res, _loss_fn_final = run_pql_optimizer(
            opts, params, loss_fn, dynamic_args
        )
        dynamic_args_final = dynamic_args
        if family == "bernoulli" and (iter_idx + 1) < total_iters:
            eta = _linear_predictor(
                params,
                x,
                offset_arr,
                cov_used,
                L,
                mask_arr,
            )
            mu = jax.nn.sigmoid(jnp.clip(eta, -20.0, 20.0))
            mu = jnp.clip(mu, 1e-5, 1.0 - 1e-5)
            w_pql = jnp.clip(mu * (1.0 - mu), 1e-3, 0.25)
            z = eta + (jnp.asarray(y_arr) - mu) / w_pql
            z_np = np.asarray(z, dtype=float)
            if prev_working_y is not None:
                delta = float(
                    np.nanmax(np.abs(z_np - np.asarray(prev_working_y, dtype=float)))
                )
                if np.isfinite(delta) and delta < float(opts.pql_outer_tol):
                    break
            prev_working_y = z_np
            current_y = z_np
            current_weights = np.asarray(weights_used * w_pql, dtype=float)
            current_family = "gaussian"
            continue
        break
    best = params
    success = bool(getattr(res, "success", False))
    best_np = np.asarray(best, dtype=np.float64)

    if dynamic_args_final is None:
        raise RuntimeError(
            "Internal error: PQL solver finished without dynamic loss arguments"
        )
    _, grad_best, H = _pql_grad_hess_dynamic(best, *dynamic_args_final)
    log_sigma_idx = 2 + n_cov_used
    max_grad_fixed = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))
    max_grad = max_grad_fixed
    converged = bool(success or (max_grad_fixed < opts.grad_tol))

    n_fixed = 2 + n_cov_used
    var_beta, hessian_ok = beta_variance_from_hessian(
        best=best,
        hessian=H,
        opts=opts,
        n_fixed=n_fixed,
        dynamic_args=dynamic_args_final,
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
        x=x,
        y=y_arr,
        mask=mask_arr,
        warm=warm,
        best_np=best_np,
        n_cov=n_cov_used,
        covariates=cov_used,
        offset=offset_arr,
        weights=weights_used,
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
        neff = _calculate_neff_from_cholesky(L)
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
