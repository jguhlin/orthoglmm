"""Deterministic GLMM solver for OrthoGLMM (Laplace/PQL).

This module provides the deterministic production solver using
Penalized Quasi-Likelihood (PQL) with a Laplace-style Hessian for Wald
statistics. The implementation follows the design in
"Deterministic GLMM Solver (OrthoGLMM-Laplace)".
"""

from __future__ import annotations

import functools
import types
from typing import Literal, Optional

import numpy as np

import jax
import jax.random as jr

# Float64 is required for the ill-conditioned phylogenetic covariance.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy as jsp
from jax import jit
from jax.scipy import optimize, stats as jstats

from orthoglmm.solver_elastic import ElasticPhyloKernel, fit_glmm_laplace_elastic
from orthoglmm.solver_fallback import (
    _ridge_logistic_beta_se,
    _warm_start,
    solve_ridge_fallback,
)
from orthoglmm.solver_firth import (
    _build_firth_design,
    _firth_cov_dynamic,
    _firth_loss,
    _firth_loss_dynamic,
    _firth_newton_step_dynamic,
    _run_firth_refit,
    _solve_firth,
    _solve_firth_dynamic,
)
from orthoglmm.solver_pql import (
    _grad_hess_metrics,
    _linear_predictor,
    _log_likelihood,
    _pql_grad_hess_dynamic,
    _pql_loss,
    _pql_loss_dynamic,
    _pql_newton_step_dynamic,
)
from orthoglmm.solver_types import (
    ElasticSolverResult,
    SolverOptions,
    SolverResult,
    _ci_from_beta,
)
from orthoglmm.solver_utils import (
    _BRIDGE_INVERSE_CACHE,
    _array_content_cache_key,
    _calculate_neff_from_cholesky,
    _pad_inputs_for_solver,
    _safe_covariates,
    _safe_mask,
    _safe_offset,
    _safe_weights,
    _zscore,
    assemble_design_matrix,
    calculate_neff_from_cov,
    find_optimal_rho,
    get_bridge_weights,
)
from orthoglmm.statistics import rank_inverse_normal, covariance_to_correlation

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
    """Fit the deterministic GLMM (Laplace/PQL) for a single orthogroup.

    Parameters
    ----------
    x_pheno : array
        Phenotype indicator/continuous predictor of shape (N,).
    y : array
        Response vector of shape (N,).
    L_phylo : array
        Cholesky factor of the phylogenetic covariance, shape (N, N).
    offset : array, optional
        Offset term (e.g., log total genes).
    mask : array, optional
        Binary mask (1=observed, 0=missing/padded) of shape (N,).
    family : "bernoulli" | "poisson"
        Likelihood family.
    options : SolverOptions
        Hyperparameters controlling optimization and penalties.
    """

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
                    new_params, max_g, loss_prev, loss_new = _pql_newton_step_dynamic(
                        params_local,
                        damping,
                        *dynamic_args_local,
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
    loss_fn_final = None
    dynamic_args_final = None
    for iter_idx in range(total_iters):
        loss_fn = _build_loss(current_y, current_weights, current_family)
        dynamic_args = _dynamic_loss_args(current_y, current_weights, current_family)
        params, res, loss_fn_final = _run_solver(params, loss_fn, dynamic_args)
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
            current_y = np.asarray(z, dtype=float)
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
    max_grad_fixed = float(
        jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1]))
    )  # alpha, beta, gamma..., log_sigma
    max_grad = max_grad_fixed
    converged = bool(success or (max_grad_fixed < opts.grad_tol))

    hessian_ok = True
    n_fixed = 2 + n_cov_used  # alpha, beta, gamma_0..gamma_{n_cov-1}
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
    if opts.use_firth and family == "bernoulli":
        try:
            offset_total = np.asarray(offset_arr, dtype=np.float64)
            cov_zero = np.zeros(n_cov_used, dtype=np.float64)
            warm_seed = np.concatenate(
                [np.asarray(warm[0:2], dtype=np.float64), cov_zero]
            )
            best_seed = np.asarray(best_np[: 2 + n_cov_used], dtype=np.float64)
            best_seed = np.clip(np.nan_to_num(best_seed, nan=0.0), -10.0, 10.0)
            zero_seed = np.zeros_like(best_seed)
            firth_inits = [warm_seed, best_seed, zero_seed]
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


def pad_to_length(
    arr: np.ndarray, target_len: int, fill_value: float = 0.0
) -> np.ndarray:
    """Pad a 1-D array to a fixed length (helper for masking workflows)."""

    arr = np.asarray(arr)
    if arr.shape[0] > target_len:
        raise ValueError("Cannot pad: array longer than target_len")
    if arr.shape[0] == target_len:
        return arr
    pad_width = target_len - arr.shape[0]
    return np.concatenate([arr, np.full(pad_width, fill_value, dtype=arr.dtype)])


def simple_smoke_test(rng: np.random.Generator | None = None) -> dict:
    """Run a tiny deterministic smoke test for both Bernoulli and Poisson modes."""

    rng = rng or np.random.default_rng(0)
    out: dict[str, SolverResult] = {}
    for family in ("bernoulli", "poisson"):
        n = 50
        x = rng.standard_normal(n)
        true_beta = 2.0 if family == "bernoulli" else 0.8
        u = rng.normal(scale=0.2, size=n)
        eta = 0.1 + true_beta * x + u
        if family == "bernoulli":
            p = 1.0 / (1.0 + np.exp(-eta))
            y = rng.binomial(1, p)
        else:
            rate = np.exp(eta)
            y = rng.poisson(rate)
        # Identity covariance => L = I
        L = np.eye(n)
        res = fit_glmm_laplace(
            x,
            y,
            L,
            family=family,
            options=SolverOptions(maxiter=5, grad_tol=0.1, tol=1e-3, use_newton=False),
        )
        out[family] = res
    return out


# ---------------------------------------------------------------------------
# Robust wrapper: adaptive tiered solver
# ---------------------------------------------------------------------------

_PHYLO_FACTOR_CACHE: dict[tuple, tuple[np.ndarray, float, np.ndarray | None]] = {}


def _cached_blended_covariance(
    P_cov: np.ndarray,
    rho_blend: float,
    family_used: Family,
) -> tuple[np.ndarray, float, tuple]:
    """Return blended covariance and n_eff, caching repeated null-solver work."""

    P_base, P_key = _array_content_cache_key(P_cov)
    key = (
        "blend",
        P_key,
        round(float(rho_blend), 12),
        str(family_used),
    )
    cached = _PHYLO_FACTOR_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], key

    if rho_blend > 0.0:
        P_blend = (1.0 - rho_blend) * P_base + rho_blend * np.eye(P_base.shape[0])
    else:
        P_blend = P_base
    if family_used == "gaussian":
        P_blend = covariance_to_correlation(P_blend)
    n_eff = calculate_neff_from_cov(P_blend)
    _PHYLO_FACTOR_CACHE[key] = (P_blend, n_eff, None)
    return P_blend, n_eff, key


def _cached_cholesky_for_solver(P_pad: np.ndarray, blend_key: tuple) -> np.ndarray:
    """Return Cholesky factor for a padded covariance matrix."""

    key = ("chol", blend_key, P_pad.shape)
    cached = _PHYLO_FACTOR_CACHE.get(key)
    if cached is not None and cached[2] is not None:
        return cached[2]
    L = np.linalg.cholesky(np.asarray(P_pad, float) + 1e-6 * np.eye(P_pad.shape[0]))
    _PHYLO_FACTOR_CACHE[key] = (P_pad, float("nan"), L)
    return L


def solve_glmm_robust(
    x_pheno: np.ndarray,
    y: np.ndarray,
    P_cov: np.ndarray,
    *,
    offset: Optional[np.ndarray] = None,
    covariates: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    family: Family = "bernoulli",
    ridge_lambda: float = 0.25,
    neff_threshold: float = 15.0,
    max_iter: int | None = None,
    options: SolverOptions | None = None,
    rho_blend: float = 0.0,
    pad_to_n: Optional[int] = None,
) -> dict:
    """Tiered solver: try full phylogenetic PQL, fall back to ridge GLM.

    Returns a plain dict so callers (e.g., sims) can inspect fallback usage.

    The optional ``pad_to_n`` argument pads ``(x, y, covariates, weights)`` and the
    covariance matrix to a fixed length with mask-weighted zeros so that JAX can
    reuse a single compiled executable across orthogroups with different numbers
    of observed species.
    """

    opts = options or SolverOptions(ridge_lambda=ridge_lambda)
    ridge_lambda = opts.ridge_lambda
    if max_iter is not None:
        opts.maxiter = int(max_iter)

    x_vec = np.asarray(x_pheno, dtype=np.float64)
    y_vec = np.asarray(y, dtype=np.float64)
    response_transform = None
    if family == "poisson" and bool(getattr(opts, "use_rint_poisson", True)):
        y_vec = rank_inverse_normal(y_vec)
        response_transform = "rank_inverse_normal"

    family_used = family
    if response_transform and family == "poisson":
        family_used = "gaussian"

    # 0) Blend covariance (Pagel's lambda style): P' = (1 - rho) P + rho I
    rho_blend = float(max(0.0, min(1.0, rho_blend)))
    P_blend, n_eff, blend_cache_key = _cached_blended_covariance(
        P_cov, rho_blend, family_used
    )

    # 1) Short-circuit for near-independence: if rho is very high, use ridge GLM
    if rho_blend >= 0.85:
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        # For consistency, n_eff under pure independence is just N (not phylo-based)
        res.update(
            {
                "n_eff": float(len(y_vec)),
                "method": "fallback_ridge_high_rho",
                "note": f"rho_blend={rho_blend:.2f} >= 0.85; using ridge GLM (no random effect).",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "high_rho",
                "family_fit": family_used,
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return res

    # 2) Effective sample size check on blended matrix
    if np.isfinite(n_eff) and n_eff < neff_threshold:
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update(
            {
                "n_eff": n_eff,
                "method": "fallback_ridge_low_neff",
                "note": f"Low n_eff={n_eff:.2f} < {neff_threshold}; rho_blend={rho_blend}",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "low_neff",
                "family_fit": family_used,
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return res

    # 3) Attempt phylogenetic Newton/PQL on blended covariance
    failure_reason = "unknown"
    x_pad, y_pad, P_pad, offset_pad, cov_pad, weights_pad, mask_pad = (
        _pad_inputs_for_solver(
            x_vec,
            y_vec,
            P_blend,
            offset,
            covariates,
            weights,
            pad_to_n,
        )
    )
    pql_dim = int(
        P_pad.shape[0] + 3 + (0 if cov_pad is None else np.asarray(cov_pad).shape[1])
    )
    if int(getattr(opts, "max_pql_dim", 0) or 0) > 0 and pql_dim > int(
        opts.max_pql_dim
    ):
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update(
            {
                "n_eff": n_eff,
                "method": "fallback_ridge_pql_dim_guard",
                "note": f"PQL parameter dimension {pql_dim} exceeds max_pql_dim={opts.max_pql_dim}; using ridge GLM.",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "pql_dim_guard",
                "family_fit": family_used,
                "pql_dim": pql_dim,
                "max_pql_dim": int(opts.max_pql_dim),
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return res
    try:
        L = _cached_cholesky_for_solver(P_pad, blend_cache_key)
        res_pql = fit_glmm_laplace(
            x_pad,
            y_pad,
            L,
            offset=offset_pad,
            covariates=cov_pad,
            weights=weights_pad,
            mask=mask_pad,
            family=family_used,
            options=opts,
        )

        if res_pql.converged and np.isfinite(res_pql.z_beta):
            firth_used = "firth_refit" in (res_pql.message or "")
            solver_method = (
                "firth"
                if firth_used
                else ("pql_newton" if opts.use_newton else "pql_bfgs")
            )
            out = {
                "beta": res_pql.beta,
                "se_beta": res_pql.se_beta,
                "z_beta": res_pql.z_beta,
                "wald_p": res_pql.wald_p,
                "p_value": res_pql.wald_p,
                "sigma_phylo": res_pql.sigma_phylo,
                "converged": True,
                "success": True,
                "max_grad": res_pql.max_grad,
                "n_iter": res_pql.n_iter,
                "fun": res_pql.fun,
                "hessian_ok": res_pql.hessian_ok,
                "method": "jax_newton" if opts.use_newton else "jax_bfgs",
                "n_eff": n_eff,
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "note": None,
                "solver_method": solver_method,
                "solver_iterations": int(res_pql.n_iter),
                "solver_condition": "converged",
                "family_fit": family_used,
            }
            if response_transform:
                out["transform"] = response_transform
            return out
        else:
            failure_reason = (
                f"PQL convergence failed: success={res_pql.converged}, max_grad={res_pql.max_grad:.4f}, "
                f"hessian_ok={res_pql.hessian_ok}"
            )
    except Exception as exc:
        failure_reason = f"JAX exception: {exc}"

    # 3) Fallback
    res_fb = solve_ridge_fallback(
        x_vec,
        y_vec,
        family=family_used,
        ridge_lambda=ridge_lambda,
        covariates=covariates,
        sample_weight=weights,
    )
    res_fb.update(
        {
            "n_eff": n_eff,
            "note": f"PQL failed or did not converge; {failure_reason}",
            "rho_blend": rho_blend,
            "rho_used": rho_blend,
            "solver_method": "ridge",
            "solver_iterations": int(res_fb.get("n_iter", 0)),
            "solver_condition": "pql_failure",
            "family_fit": family_used,
        }
    )
    if response_transform:
        res_fb["transform"] = response_transform
    return res_fb


def run_null_permutations(
    x_pheno: np.ndarray,
    y: np.ndarray,
    P_cov: np.ndarray,
    *,
    family: Family = "bernoulli",
    ridge_lambda: float = 0.10,
    rho_blend: float = 0.0,
    neff_threshold: float = 15.0,
    n_perms: int = 1000,
    chunk: int = 128,
    seed: int = 0,
    max_iter: int | None = None,
) -> np.ndarray:
    """Compute null permutation z-scores quickly.

    - If rho_blend >= 0.85 or n_eff < neff_threshold: vectorized ridge GLM via JAX vmap
      (very fast, ~hundreds of perms per second).
    - Otherwise (true phylo PQL regime): falls back to serial solve_glmm_robust to
      preserve correctness; still benefits from lower max_iter if provided.
    """

    x = jnp.asarray(x_pheno, dtype=jnp.float64)
    y_arr = jnp.asarray(y, dtype=jnp.float64)

    rho = float(max(0.0, min(1.0, rho_blend)))
    P_blend = (1.0 - rho) * np.asarray(P_cov, float) + rho * np.eye(P_cov.shape[0])
    n_eff = calculate_neff_from_cov(P_blend)
    force_ridge = (rho >= 0.85) or (np.isfinite(n_eff) and n_eff < neff_threshold)

    rng = jr.PRNGKey(seed)
    z_all: list[np.ndarray] = []

    if force_ridge:
        # Pure JAX, vmapped ridge IRLS
        remaining = n_perms
        while remaining > 0:
            batch = min(chunk, remaining)
            rng, sub = jr.split(rng)
            keys = jr.split(sub, batch)
            y_batch = jax.vmap(lambda k: jr.permutation(k, y_arr))(keys)
            beta_b, se_b = jax.vmap(
                lambda yy: _ridge_logistic_beta_se(x, yy, ridge_lambda)
            )(y_batch)
            z_batch = (beta_b / jnp.sqrt(se_b * se_b)).astype(np.float64)
            z_all.append(np.asarray(z_batch))
            remaining -= batch
        return np.concatenate(z_all, axis=0)[:n_perms]

    # PQL regime: fall back to per-permutation solve_glmm_robust (serial)
    z_scores = []
    for i in range(n_perms):
        rng, sub = jr.split(rng)
        y_perm = np.asarray(jr.permutation(sub, y_arr))
        res = solve_glmm_robust(
            np.asarray(x),
            np.asarray(y_perm),
            P_cov,
            family=family,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            max_iter=max_iter,
            rho_blend=rho_blend,
        )
        z_scores.append(float(res.get("z_beta", float("nan"))))
    return np.asarray(z_scores, dtype=float)
