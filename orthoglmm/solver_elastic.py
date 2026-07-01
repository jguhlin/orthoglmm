"""Experimental elastic branch-length GLMM solver."""

from __future__ import annotations

import functools
from dataclasses import dataclass
import types
from typing import Literal

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402
from jax import jit  # noqa: E402
from jax.scipy import optimize, stats as jstats  # noqa: E402

from orthoglmm.solver_fallback import _warm_start  # noqa: E402
from orthoglmm.solver_pql import _log_likelihood  # noqa: E402
from orthoglmm.solver_types import (  # noqa: E402
    ElasticSolverResult,
    SolverOptions,
    _ci_from_beta,
)
from orthoglmm.solver_utils import (  # noqa: E402
    _safe_covariates,
    _safe_mask,
    _safe_offset,
    _safe_weights,
    _zscore,
)

try:
    from orthoglmm.elastic_phylo import ElasticPhyloKernel
except Exception:
    ElasticPhyloKernel = None  # Optional elastic support

Array = jax.Array
Family = Literal["bernoulli", "poisson"]


@dataclass(frozen=True)
class ElasticSolverCall:
    x_pheno: Array | np.ndarray
    y: Array | np.ndarray
    elastic_kernel: object
    init_branch_scalars: Array | np.ndarray | None = None
    branch_penalty_weight: float = 0.1
    offset: Array | np.ndarray | None = None
    covariates: Array | np.ndarray | None = None
    weights: Array | np.ndarray | None = None
    mask: Array | np.ndarray | None = None
    family: Family = "bernoulli"
    options: SolverOptions | None = None


@dataclass(frozen=True)
class ElasticPreparedInputs:
    opts: SolverOptions
    elastic_kernel: object
    branch_penalty_weight: float
    family: Family
    x: Array
    y: Array
    offset: Array | None
    mask: Array
    covariates: Array | None
    weights: Array
    n_covariates: int
    n_branches: int
    init_params: Array
    ridge_lambda_cov: float
    focal_lambda_base: float


def _required_elastic_arg(name: str, value):
    if value is None:
        raise TypeError(f"missing required argument: {name}")
    return value


def _elastic_call_from_options(
    x_pheno: Array | np.ndarray,
    y: Array | np.ndarray | None,
    elastic_kernel,
    kwargs: dict,
) -> ElasticSolverCall:
    opts = dict(kwargs)
    call = ElasticSolverCall(
        x_pheno=x_pheno,
        y=_required_elastic_arg("y", y),
        elastic_kernel=_required_elastic_arg("elastic_kernel", elastic_kernel),
        init_branch_scalars=opts.pop("init_branch_scalars", None),
        branch_penalty_weight=opts.pop("branch_penalty_weight", 0.1),
        offset=opts.pop("offset", None),
        covariates=opts.pop("covariates", None),
        weights=opts.pop("weights", None),
        mask=opts.pop("mask", None),
        family=opts.pop("family", "bernoulli"),
        options=opts.pop("options", None),
    )
    if opts:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(sorted(opts))}")
    return call


def _initial_branch_scalars(call: ElasticSolverCall) -> Array:
    elastic_kernel = call.elastic_kernel
    if call.init_branch_scalars is None:
        return jnp.asarray(elastic_kernel.init_scalars(), dtype=jnp.float64)
    log_branch_scalars_init = jnp.asarray(
        call.init_branch_scalars, dtype=jnp.float64
    )
    if log_branch_scalars_init.shape[0] != elastic_kernel.n_branches:
        raise ValueError(
            f"Expected {elastic_kernel.n_branches} branch scalars, "
            f"got {log_branch_scalars_init.shape[0]}"
        )
    return log_branch_scalars_init


def _standardized_elastic_predictors(
    x: Array,
    covariates: Array | None,
    mask: Array,
    opts: SolverOptions,
) -> tuple[Array, Array | None]:
    if not opts.standardize:
        return x, covariates
    x_out = _zscore(x, mask)
    if covariates is None:
        return x_out, None
    cov_cols = [_zscore(covariates[:, j], mask) for j in range(covariates.shape[1])]
    return x_out, jnp.stack(cov_cols, axis=1)


def _initial_elastic_residuals(warm: np.ndarray, x: Array, y: Array, family: Family):
    eta_fixed = warm[0] + warm[1] * np.asarray(x)
    if family == "bernoulli":
        mu = 1.0 / (1.0 + np.exp(-eta_fixed))
        return np.asarray(y) - mu
    if family == "poisson":
        mu = np.exp(eta_fixed)
        return np.asarray(y) - mu
    return jnp.zeros_like(x)


def _elastic_initial_params(
    *,
    warm: np.ndarray,
    covariates: Array | None,
    residuals: Array | np.ndarray,
    log_branch_scalars_init: Array,
) -> Array:
    gamma_init = (
        jnp.zeros((covariates.shape[1],), dtype=jnp.float64)
        if covariates is not None
        else jnp.array([], dtype=jnp.float64)
    )
    return jnp.concatenate(
        [
            jnp.asarray(warm[0:1]),
            jnp.asarray(warm[1:2]),
            gamma_init,
            jnp.array([-1.0]),
            log_branch_scalars_init,
            jnp.asarray(0.1 * residuals, dtype=jnp.float64),
        ]
    )


def _validate_elastic_dimension(init_params: Array, opts: SolverOptions) -> None:
    elastic_dim = int(init_params.shape[0])
    if opts.max_pql_dim <= 0 or elastic_dim <= int(opts.max_pql_dim):
        return
    raise ValueError(
        "Elastic solver parameter dimension "
        f"{elastic_dim} exceeds max_pql_dim={int(opts.max_pql_dim)}. "
        "The elastic path forms dense Hessians over fixed effects, branch "
        "scalars, and random effects; raise max_pql_dim explicitly for "
        "small pilot runs."
    )


def _prepare_elastic_inputs(call: ElasticSolverCall) -> ElasticPreparedInputs:
    opts = call.options or SolverOptions()
    elastic_kernel = call.elastic_kernel
    family = call.family

    x_raw = jnp.asarray(call.x_pheno, dtype=jnp.float64)
    y_raw = jnp.asarray(call.y, dtype=jnp.float64)
    n_raw = x_raw.shape[0]

    if elastic_kernel.n_nodes != n_raw:
        raise ValueError(
            f"Elastic kernel has {elastic_kernel.n_nodes} nodes "
            f"but data has {n_raw} observations. "
            f"These should match for tip-only data."
        )

    offset_arr = _safe_offset(call.offset, n_raw)
    mask_arr = _safe_mask(call.mask, n_raw)
    cov_arr, _ = _safe_covariates(call.covariates, n_raw)
    weights_arr = _safe_weights(call.weights, n_raw)
    log_branch_scalars_init = _initial_branch_scalars(call)
    x, cov_used = _standardized_elastic_predictors(
        x_raw, cov_arr, mask_arr, opts
    )
    n_cov_used = int(cov_used.shape[1]) if cov_used is not None else 0

    mask_np = np.asarray(mask_arr)
    warm = _warm_start(
        np.asarray(x)[mask_np > 0], np.asarray(y_raw)[mask_np > 0], family
    )
    residuals = _initial_elastic_residuals(warm, x, y_raw, family)
    init_params = _elastic_initial_params(
        warm=warm,
        covariates=cov_used,
        residuals=residuals,
        log_branch_scalars_init=log_branch_scalars_init,
    )
    _validate_elastic_dimension(init_params, opts)

    return ElasticPreparedInputs(
        opts=opts,
        elastic_kernel=elastic_kernel,
        branch_penalty_weight=call.branch_penalty_weight,
        family=family,
        x=x,
        y=y_raw,
        offset=offset_arr,
        mask=mask_arr,
        covariates=cov_used,
        weights=weights_arr,
        n_covariates=n_cov_used,
        n_branches=elastic_kernel.n_branches,
        init_params=init_params,
        ridge_lambda_cov=float(opts.ridge_lambda),
        focal_lambda_base=float(
            opts.focal_ridge_lambda
            if family == "bernoulli"
            else (opts.focal_ridge_lambda_poisson or opts.ridge_lambda)
        ),
    )


def fit_glmm_laplace_elastic(
    x_pheno: Array | np.ndarray | ElasticSolverCall,
    y: Array | np.ndarray | None = None,
    elastic_kernel=None,
    **kwargs,
) -> ElasticSolverResult:
    """Fit a GLMM with elastic (learnable) branch lengths."""

    if isinstance(x_pheno, ElasticSolverCall):
        if y is not None or elastic_kernel is not None or kwargs:
            raise TypeError("ElasticSolverCall cannot be combined with other arguments")
        return _fit_glmm_laplace_elastic_call(x_pheno)
    call = _elastic_call_from_options(x_pheno, y, elastic_kernel, kwargs)
    return _fit_glmm_laplace_elastic_call(call)


def _fit_glmm_laplace_elastic_call(call: ElasticSolverCall) -> ElasticSolverResult:
    if ElasticPhyloKernel is None:
        raise ImportError(
            "ElasticPhyloKernel not available. "
            "Ensure orthoglmm.elastic_phylo can be imported."
        )

    prepared = _prepare_elastic_inputs(call)
    opts = prepared.opts
    elastic_kernel = prepared.elastic_kernel
    branch_penalty_weight = prepared.branch_penalty_weight
    family = prepared.family
    x = prepared.x
    y_arr = prepared.y
    offset_arr = prepared.offset
    mask_arr = prepared.mask
    cov_used = prepared.covariates
    weights_used = prepared.weights
    n_cov_used = prepared.n_covariates
    n_branches = prepared.n_branches
    init_params = prepared.init_params
    ridge_lambda_cov = prepared.ridge_lambda_cov
    focal_lambda_base = prepared.focal_lambda_base

    def _pql_loss_elastic(
        params,
        x_pheno_local,
        y_local,
        L_phylo,
        offset_local,
        mask_local,
        covariates_local,
        weights_local,
        ridge_lambda_local,
        ridge_lambda_cov_local,
        focal_ridge_lambda_local,
        family_local,
        clamp_small_sigma_local,
        elastic_kernel_local,
        branch_penalty_weight_local,
    ):
        """PQL loss with elastic phylogenetic covariance."""
        n_cov_l = int(covariates_local.shape[1]) if covariates_local is not None else 0
        n_branch_l = elastic_kernel_local.n_branches

        alpha = params[0]
        beta = params[1]
        gamma = params[2 : 2 + n_cov_l] if n_cov_l > 0 else jnp.array([])
        log_sigma = params[2 + n_cov_l]
        log_branch_scalars = params[2 + n_cov_l + 1 : 2 + n_cov_l + 1 + n_branch_l]
        u_raw = params[2 + n_cov_l + 1 + n_branch_l :]

        P_elastic = elastic_kernel_local.compute_covariance(log_branch_scalars)
        L_elastic = jnp.linalg.cholesky(P_elastic + 1e-6 * jnp.eye(P_elastic.shape[0]))

        sigma = jnp.exp(log_sigma)
        if clamp_small_sigma_local:
            sigma = jnp.maximum(sigma, 0.01)

        u = sigma * (L_elastic @ u_raw)

        alpha_local = params[0]
        beta_local = params[1]
        cov_term_local = 0.0
        if n_cov_l > 0:
            gamma_local = params[2 : 2 + n_cov_l]
            cov_term_local = jnp.dot(covariates_local, gamma_local)
        eta_fixed = alpha_local + beta_local * x_pheno_local + cov_term_local
        if offset_local is not None:
            eta_fixed = eta_fixed + offset_local

        eta = eta_fixed + u

        ll = _log_likelihood(y_local, eta, family_local, mask_local, weights_local)
        prior_u = -0.5 * jnp.sum(u_raw**2)
        prior_branch = -elastic_kernel_local.branch_penalty(
            log_branch_scalars, weight=branch_penalty_weight_local
        )
        prior_alpha = -0.0 * alpha**2
        prior_beta = -0.5 * focal_ridge_lambda_local * beta**2
        prior_gamma = (
            -0.5 * ridge_lambda_cov_local * jnp.sum(gamma**2) if n_cov_l > 0 else 0.0
        )
        prior_sigma = -((log_sigma + 2.0) ** 2)
        log_prior = (
            prior_u
            + prior_branch
            + prior_alpha
            + prior_beta
            + prior_gamma
            + prior_sigma
        )
        return -(ll + log_prior)

    def _build_loss_elastic(y_target, w_target, fam):
        return functools.partial(
            _pql_loss_elastic,
            x_pheno_local=x,
            y_local=jnp.asarray(y_target, dtype=jnp.float64),
            L_phylo=None,
            offset_local=offset_arr,
            mask_local=mask_arr,
            covariates_local=cov_used,
            weights_local=jnp.asarray(w_target, dtype=jnp.float64),
            ridge_lambda_local=opts.ridge_lambda,
            ridge_lambda_cov_local=ridge_lambda_cov,
            focal_ridge_lambda_local=focal_lambda_base,
            family_local=fam,
            clamp_small_sigma_local=opts.clamp_small_sigma,
            elastic_kernel_local=elastic_kernel,
            branch_penalty_weight_local=branch_penalty_weight,
        )

    def _run_solver_elastic(init_params_local, loss_fn_local):
        loss_fn_jit = jit(loss_fn_local)

        use_newton = bool(opts.use_newton)
        if use_newton:

            @jit
            def newton_step(params, damping):
                g = jax.grad(loss_fn_jit)(params)
                H = jax.hessian(loss_fn_jit)(params)
                H_damp = H + damping * jnp.eye(H.shape[0])
                L_H = jnp.linalg.cholesky(H_damp)
                step = jsp.linalg.cho_solve((L_H, True), -g)
                return params + step, jnp.max(jnp.abs(g))

            params_local = init_params_local
            damping = 1.0
            nit = 0
            success = False
            for i in range(max(1, opts.maxiter)):
                nit = i + 1
                try:
                    new_params, max_g = newton_step(params_local, damping)
                    loss_prev = loss_fn_jit(params_local)
                    loss_new = loss_fn_jit(new_params)
                    if loss_new < loss_prev:
                        params_local = new_params
                        damping = jnp.maximum(1e-4, damping * 0.5)
                        if float(max_g) < opts.grad_tol:
                            success = True
                            break
                    else:
                        damping = damping * 5.0
                except Exception:
                    damping = damping * 10.0
                    continue
            best_local = params_local
            res_local = types.SimpleNamespace(
                success=success,
                nit=nit,
                fun=float(loss_fn_local(best_local)),
                message="newton",
            )
        else:
            res_local = optimize.minimize(
                loss_fn_jit,
                init_params_local,
                method="BFGS",
                tol=opts.tol,
                options={"maxiter": opts.maxiter},
            )
            best_local = res_local.x
        return best_local, res_local, loss_fn_local, loss_fn_jit

    loss_fn = _build_loss_elastic(y_arr, weights_used, family)
    params, res, loss_fn_final, loss_fn_final_jit = _run_solver_elastic(
        init_params, loss_fn
    )

    best = params
    success = bool(getattr(res, "success", False))
    best_np = np.asarray(best, dtype=np.float64)

    log_branch_scalars_final = best_np[
        2 + n_cov_used + 1 : 2 + n_cov_used + 1 + n_branches
    ]
    branch_stretch_factors = np.exp(log_branch_scalars_final)
    branch_penalty_val = float(
        elastic_kernel.branch_penalty(log_branch_scalars_final, branch_penalty_weight)
    )
    branch_summary = elastic_kernel.summarize_stretching(log_branch_scalars_final)

    grad_best = jax.grad(loss_fn_final)(best)
    log_sigma_idx = 2 + n_cov_used
    max_grad_fixed = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))
    max_grad = max_grad_fixed
    converged = bool(success or (max_grad_fixed < opts.grad_tol))

    hessian_ok = True
    try:
        H = jax.hessian(loss_fn_final)(best)
        H_reg = H + opts.hessian_jitter * jnp.eye(H.shape[0])
        L_H = jnp.linalg.cholesky(H_reg)
        e_beta = jnp.zeros((H.shape[0],), dtype=H.dtype).at[1].set(1.0)
        beta_col = jsp.linalg.cho_solve((L_H, True), e_beta)
        var_beta = float(beta_col[1])
    except Exception:
        hessian_ok = False
        var_beta = float("nan")

    alpha_hat = float(best_np[0])
    beta_hat = float(best_np[1])
    se_beta = (
        float(np.sqrt(var_beta))
        if np.isfinite(var_beta) and var_beta > 0
        else float("nan")
    )
    z_beta = (
        float(beta_hat / se_beta)
        if np.isfinite(se_beta) and se_beta > 0
        else float("nan")
    )
    wald_p = (
        float(2.0 * jstats.norm.sf(abs(z_beta)))
        if np.isfinite(z_beta)
        else float("nan")
    )

    sigma_phylo = float(jnp.exp(best[log_sigma_idx]))
    beta_ci_low, beta_ci_high, odds_ratio, odds_ratio_ci_low, odds_ratio_ci_high = (
        _ci_from_beta(beta_hat, se_beta)
    )

    return ElasticSolverResult(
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
        neff=None,
        success=success,
        converged=converged,
        max_grad=max_grad,
        n_iter=int(getattr(res, "nit", 0)),
        hessian_ok=hessian_ok,
        fun=float(res.fun),
        message=res.message if hasattr(res, "message") else "",
        branch_scalars=log_branch_scalars_final.tolist(),
        branch_stretch_factors=branch_stretch_factors.tolist(),
        branch_penalty=branch_penalty_val,
        branch_summary=branch_summary,
    )
