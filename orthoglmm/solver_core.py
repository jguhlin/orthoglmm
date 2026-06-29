"""Core fixed-covariance PQL/Laplace GLMM fit orchestration."""

from __future__ import annotations

import functools
import types
from typing import Literal, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy as jsp
from jax import jit
from jax.scipy import optimize, stats as jstats

from orthoglmm.solver_fallback import _warm_start
from orthoglmm.solver_firth import _run_firth_refit
from orthoglmm.solver_pql import (
    _pql_grad_hess_loss_dynamic,
    _linear_predictor,
    _pql_grad_hess_dynamic,
    _pql_loss,
    _pql_loss_dynamic,
    _pql_newton_step_from_hess_dynamic,
    _pql_newton_step_dynamic,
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


def _binary_like(values: np.ndarray) -> bool:
    vals = np.unique(np.asarray(values, dtype=float)[np.isfinite(values)])
    return bool(vals.size <= 2 and np.all(np.isin(vals, [0.0, 1.0])))


def _needs_firth_refit(
    *,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    beta_hat: float,
    se_beta: float,
    z_beta: float,
    hessian_ok: bool,
    max_grad: float,
    grad_tol: float,
) -> bool:
    mask_bool = np.asarray(mask) > 0
    y_valid = np.asarray(y, dtype=float)[mask_bool]
    x_valid = np.asarray(x, dtype=float)[mask_bool]
    finite = np.isfinite(y_valid) & np.isfinite(x_valid)
    y_valid = y_valid[finite]
    x_valid = x_valid[finite]
    if y_valid.size < 3:
        return False
    class_counts = [int(np.sum(y_valid == cls)) for cls in (0.0, 1.0)]
    if min(class_counts) <= 2:
        return True
    if not (np.isfinite(beta_hat) and np.isfinite(se_beta) and np.isfinite(z_beta)):
        return True
    if not hessian_ok or se_beta <= 0 or abs(beta_hat) >= 5.0:
        return True
    if np.isfinite(max_grad) and max_grad > 10.0 * float(grad_tol):
        return True
    if _binary_like(x_valid):
        xv = (x_valid > 0.5).astype(int)
        yv = (y_valid > 0.5).astype(int)
        cells = np.array(
            [
                np.sum((xv == 0) & (yv == 0)),
                np.sum((xv == 0) & (yv == 1)),
                np.sum((xv == 1) & (yv == 0)),
                np.sum((xv == 1) & (yv == 1)),
            ],
            dtype=int,
        )
        if np.any(cells == 0):
            return True
    return False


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

    def _run_solver(init_params_local, loss_fn_local, dynamic_args_local):
        use_newton = bool(opts.use_newton)
        if use_newton:
            params_local = init_params_local
            damping = 1.0
            nit = 0
            success = False
            for i in range(max(1, opts.maxiter)):
                nit = i + 1
                try:
                    if bool(getattr(opts, "pql_reuse_newton_hessian", True)):
                        loss_prev, grad_val, hess_val, max_g = (
                            _pql_grad_hess_loss_dynamic(
                                params_local, *dynamic_args_local
                            )
                        )
                        accepted = False
                        for _damp_try in range(8):
                            new_params, loss_new = _pql_newton_step_from_hess_dynamic(
                                params_local,
                                grad_val,
                                hess_val,
                                damping,
                                *dynamic_args_local,
                            )
                            if loss_new < loss_prev:
                                params_local = new_params
                                damping = jnp.maximum(1e-4, damping * 0.5)
                                accepted = True
                                break
                            damping = damping * 5.0
                        if not accepted:
                            damping = damping * 10.0
                        elif float(max_g) < opts.grad_tol:
                            success = True
                            break
                    else:
                        new_params, max_g, loss_prev, loss_new = (
                            _pql_newton_step_dynamic(
                                params_local,
                                damping,
                                *dynamic_args_local,
                            )
                        )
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
                fun=float(_pql_loss_dynamic(best_local, *dynamic_args_local)),
                message="newton",
            )
        else:
            loss_fn_jit = jit(loss_fn_local)
            res_local = optimize.minimize(
                loss_fn_jit,
                init_params_local,
                method="BFGS",
                tol=opts.tol,
                options={"maxiter": opts.maxiter},
            )
            best_local = res_local.x
        return best_local, res_local, loss_fn_local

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
        params, res, _loss_fn_final = _run_solver(params, loss_fn, dynamic_args)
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

    hessian_ok = True
    n_fixed = 2 + n_cov_used
    try:
        H_reg = H + opts.hessian_jitter * jnp.eye(H.shape[0])
        L_H = jnp.linalg.cholesky(H_reg)
        e_beta = jnp.zeros((H.shape[0],), dtype=H.dtype).at[1].set(1.0)
        beta_col = jsp.linalg.cho_solve((L_H, True), e_beta)
        var_beta = float(beta_col[1])
    except Exception:
        hessian_ok = False
        var_beta = float("nan")

    if (not np.isfinite(var_beta)) or var_beta <= 0:
        # Schur complement fallback: marginal variance of fixed effects
        # after profiling out random effects (log_sigma, u_raw).
        try:
            H_ff = H_reg[:n_fixed, :n_fixed]
            H_fr = H_reg[:n_fixed, n_fixed:]
            H_rr = H_reg[n_fixed:, n_fixed:]
            S = H_ff - H_fr @ jnp.linalg.solve(H_rr, H_fr.T)
            S_reg = S + opts.hessian_jitter * jnp.eye(S.shape[0])
            var_beta = float(jnp.linalg.inv(S_reg)[1, 1])
        except Exception:
            pass

    if (not np.isfinite(var_beta)) or var_beta <= 0:
        # Last resort: finite-difference second derivative on beta only.
        try:
            eps = 1e-4
            b0 = float(best[1])

            def _beta_slice(bv):
                params = best.at[1].set(bv)
                return _pql_loss_dynamic(params, *dynamic_args_final)

            f_plus = _beta_slice(b0 + eps)
            f_minus = _beta_slice(b0 - eps)
            f0 = _beta_slice(b0)
            second = (f_plus - 2 * f0 + f_minus) / (eps**2)
            if np.isfinite(second) and second > 0:
                var_beta = float(1.0 / (second + 1e-8))
        except Exception:
            pass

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
    firth_status = None
    firth_policy = str(getattr(opts, "firth_policy", "always") or "always").lower()
    if not bool(getattr(opts, "use_firth", True)):
        firth_policy = "never"
    if family == "bernoulli" and firth_policy not in {"always", "auto", "never"}:
        raise ValueError(f"Unsupported firth_policy: {firth_policy}")
    should_firth = bool(firth_policy == "always")
    if firth_policy == "auto" and family == "bernoulli":
        should_firth = _needs_firth_refit(
            x=np.asarray(x, dtype=float),
            y=np.asarray(y_arr, dtype=float),
            mask=np.asarray(mask_arr, dtype=float),
            beta_hat=beta_hat,
            se_beta=se_beta,
            z_beta=z_beta,
            hessian_ok=hessian_ok,
            max_grad=max_grad,
            grad_tol=float(opts.grad_tol),
        )
        if not should_firth:
            firth_status = "firth_skipped_auto"
    if should_firth and family == "bernoulli":
        try:
            offset_total = np.asarray(offset_arr, dtype=np.float64)
            cov_zero = np.zeros(n_cov_used, dtype=np.float64)
            warm_seed = np.concatenate(
                [np.asarray(warm[0:2], dtype=np.float64), cov_zero]
            )
            best_seed = np.asarray(best_np[: 2 + n_cov_used], dtype=np.float64)
            best_seed = np.clip(np.nan_to_num(best_seed, nan=0.0), -10.0, 10.0)
            zero_seed = np.zeros_like(best_seed)
            firth_inits = [best_seed, warm_seed, zero_seed]
            firth_res = None
            for beta_seed in firth_inits:
                firth_try = _run_firth_refit(
                    x,
                    y_arr,
                    cov_used,
                    offset_total,
                    weights_used,
                    mask_arr,
                    beta_seed,
                    opts,
                )
                firth_res = firth_try
                if (
                    firth_try
                    and firth_try.get("success")
                    and firth_try.get("cov") is not None
                ):
                    break
            if (
                firth_res
                and firth_res.get("success")
                and firth_res.get("cov") is not None
            ):
                firth_beta = firth_res["beta"]
                firth_cov = firth_res["cov"]
                firth_beta_abs = (
                    abs(float(firth_beta[1]))
                    if firth_beta.shape[0] > 1
                    else float("inf")
                )
                if (
                    np.isfinite(firth_beta_abs)
                    and firth_beta_abs <= abs(beta_hat) + 1e-9
                ):
                    alpha_hat = float(firth_beta[0])
                    beta_hat = float(firth_beta[1])
                    cov_beta = (
                        float(firth_cov[1, 1])
                        if firth_cov.shape[0] > 1
                        else float("nan")
                    )
                    if np.isfinite(cov_beta) and cov_beta > 0:
                        se_beta = float(np.sqrt(cov_beta))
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
                    firth_status = "firth_refit"
                else:
                    firth_status = "firth_refit_guarded"
                max_grad = max(max_grad, float(firth_res.get("grad_norm", 0.0)))
            elif firth_res is not None:
                firth_status = "firth_failed"
        except Exception:
            firth_status = "firth_error"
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
