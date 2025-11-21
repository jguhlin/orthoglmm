"""Deterministic GLMM solver for OrthoGLMM (Laplace/PQL).

This module provides a deterministic alternative to the SVI pipeline using
Penalized Quasi-Likelihood (PQL) with a Laplace-style Hessian for Wald
statistics. The implementation follows the design in
"Deterministic GLMM Solver (OrthoGLMM-Laplace)".
"""

from __future__ import annotations

import functools
import types
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

import jax
import jax.random as jr

# Float64 is required for the ill-conditioned phylogenetic covariance.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy as jsp
from jax import jit
from jax.scipy import optimize, stats as jstats

try:
    from sklearn.linear_model import LogisticRegression, PoissonRegressor
except Exception:
    LogisticRegression = None
    PoissonRegressor = None

Array = jax.Array
Family = Literal["bernoulli", "poisson"]


# ---------------------------------------------------------------------------
# Small helpers for design matrices and weighting
# ---------------------------------------------------------------------------


def assemble_design_matrix(
    x_pheno: np.ndarray | Array,
    busco_completeness: Optional[np.ndarray | Array] = None,
    extra_covariates: Optional[np.ndarray | Array] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Create the (x, covariates) pair consumed by ``fit_glmm_laplace``.

    The solver remains *univariate* on the primary phenotype predictor ``x_pheno``
    while permitting nuisance covariates such as BUSCO completeness.

    Parameters
    ----------
    x_pheno : array
        Primary predictor (one trait per call), shape (n,).
    busco_completeness : array, optional
        Optional BUSCO % completeness per species (0-100 or 0-1), shape (n,).
    extra_covariates : array, optional
        Optional matrix of additional covariates, shape (n, k) or (n,).

    Returns
    -------
    (x, covariates)
        ``x`` is the primary predictor as float64; ``covariates`` is either
        ``None`` or a 2-D float64 array with columns [busco, extra...].
    """

    x = np.asarray(x_pheno, dtype=np.float64).reshape(-1)
    n = x.shape[0]
    cov_columns: list[np.ndarray] = []

    if busco_completeness is not None:
        bc = np.asarray(busco_completeness, dtype=np.float64).reshape(-1)
        if bc.shape[0] != n:
            raise ValueError(f"busco_completeness length {bc.shape[0]} != n={n}")
        cov_columns.append(bc)

    if extra_covariates is not None:
        cov = np.asarray(extra_covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov.reshape(-1, 1)
        if cov.shape[0] != n:
            raise ValueError(f"covariates shape {cov.shape} incompatible with n={n}")
        cov_columns.append(cov)

    if not cov_columns:
        return x, None

    cov_mat = np.column_stack(cov_columns)
    return x, cov_mat


def get_bridge_weights(y: np.ndarray | Array, phylo_cov: np.ndarray | Array, scale: float = 5.0, r2_disable: float = 0.95) -> np.ndarray:
    """Up-weight species that deviate from phylogenetic expectation.

    Implements the Kriging-like residual weighting proposed in the handoff doc.
    If the trait is almost perfectly explained by the phylogeny (R^2 above
    ``r2_disable``), weights are set to 1.0 to avoid degenerate scaling.
    """

    y_arr = jnp.asarray(y, dtype=jnp.float64).reshape(-1)
    cov = jnp.asarray(phylo_cov, dtype=jnp.float64)
    n = y_arr.shape[0]
    if jnp.isnan(y_arr).any():
        # replace NaN with mean to avoid propagation; these positions will get minimal residuals
        mean = jnp.nanmean(y_arr)
        y_arr = jnp.where(jnp.isnan(y_arr), mean, y_arr)
    inv_cov = jnp.linalg.inv(cov + 0.01 * jnp.eye(n))
    y_expect = jnp.dot(cov, jnp.dot(inv_cov, y_arr))
    resid = y_arr - y_expect

    # Coefficient of determination relative to mean-centered y
    ss_res = jnp.sum(resid**2)
    ss_tot = jnp.sum((y_arr - jnp.mean(y_arr)) ** 2) + 1e-12
    r2 = 1.0 - (ss_res / ss_tot)
    if np.isfinite(r2) and (float(r2) >= float(r2_disable)):
        return np.ones_like(y_arr, dtype=np.float64)

    resid_abs = jnp.abs(resid)
    res_norm = (resid_abs - jnp.min(resid_abs)) / (jnp.max(resid_abs) - jnp.min(resid_abs) + 1e-9)
    weights = 1.0 + (float(scale) * res_norm)
    return np.asarray(weights, dtype=np.float64)


@dataclass
class SolverOptions:
    """Configurable knobs for the deterministic solver."""

    ridge_lambda: float = 0.10  # weak Normal prior on beta
    maxiter: int = 1000
    tol: float = 1e-3
    grad_tol: float = 1e-2
    hessian_jitter: float = 1e-4
    standardize: bool = False  # z-score continuous predictors
    compact_if_neff_lt: float = 0.0  # if >0, slice arrays to observed mask when neff below threshold
    clamp_small_sigma: bool = True  # clamp sigma_phylo toward 0 for tiny neff
    use_newton: bool = True  # toggle newton vs. scipy BFGS


@dataclass
class SolverResult:
    alpha: float
    beta: float
    sigma_phylo: float
    se_beta: float
    z_beta: float
    wald_p: float
    neff: float | None
    success: bool
    converged: bool
    max_grad: float
    n_iter: int
    fun: float
    hessian_ok: bool
    message: str


def _safe_offset(offset: Optional[Array], n: int) -> Array:
    if offset is None:
        return jnp.zeros((n,), dtype=jnp.float64)
    off = jnp.asarray(offset, dtype=jnp.float64)
    if off.shape[0] != n:
        raise ValueError(f"offset shape {off.shape} does not match n={n}")
    return off


def _safe_mask(mask: Optional[Array], n: int) -> Array:
    if mask is None:
        return jnp.ones((n,), dtype=jnp.float64)
    m = jnp.asarray(mask, dtype=jnp.float64)
    if m.shape[0] != n:
        raise ValueError(f"mask shape {m.shape} does not match n={n}")
    return m


def _safe_weights(weights: Optional[Array], n: int) -> Array:
    if weights is None:
        return jnp.ones((n,), dtype=jnp.float64)
    w = jnp.asarray(weights, dtype=jnp.float64)
    if w.shape[0] != n:
        raise ValueError(f"weights shape {w.shape} does not match n={n}")
    return w


def _safe_covariates(covariates: Optional[Array], n: int) -> Tuple[Optional[Array], int]:
    if covariates is None:
        return None, 0
    cov = jnp.asarray(covariates, dtype=jnp.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.shape[0] != n:
        raise ValueError(f"covariates shape {cov.shape} does not match n={n}")
    return cov, int(cov.shape[1])


def _zscore(x: Array, mask: Array) -> Array:
    valid = mask > 0
    if not bool(jnp.any(valid)):
        return x
    mean = jnp.sum(x * mask) / jnp.sum(mask)
    var = jnp.sum(((x - mean) ** 2) * mask) / jnp.sum(mask)
    std = jnp.sqrt(var + 1e-12)
    return (x - mean) / std


def _calculate_neff_from_cholesky(L: Array) -> float:
    """Effective sample size given a Cholesky factor of the covariance."""

    P = L @ L.T
    eye_jitter = 1e-6 * jnp.eye(P.shape[0])
    Lc = jnp.linalg.cholesky(P + eye_jitter)
    ones = jnp.ones(P.shape[0])
    y = jsp.linalg.solve_triangular(Lc, ones, lower=True)
    x = jsp.linalg.solve_triangular(Lc.T, y, lower=False)
    return float(jnp.sum(x))


def calculate_neff_from_cov(P_cov: np.ndarray) -> float:
    try:
        P = jnp.asarray(P_cov, dtype=jnp.float64)
        L = jnp.linalg.cholesky(P + 1e-6 * jnp.eye(P.shape[0]))
        return _calculate_neff_from_cholesky(L)
    except Exception:
        return float("nan")


def find_optimal_rho(P_cov: np.ndarray, target_neff: float = 15.0, iters: int = 12) -> float:
    """Small helper: minimal rho in [0,1] such that blended N_eff >= target_neff.

    Uses binary search on rho for speed and stability.
    """

    n = P_cov.shape[0]
    neff0 = calculate_neff_from_cov(P_cov)
    if np.isfinite(neff0) and neff0 >= target_neff:
        return 0.0
    if n < target_neff:
        return 1.0

    low, high = 0.0, 1.0
    best = 1.0
    for _ in range(iters):
        mid = 0.5 * (low + high)
        P_blend = (1.0 - mid) * np.asarray(P_cov, float) + mid * np.eye(n)
        neff_mid = calculate_neff_from_cov(P_blend)
        if np.isfinite(neff_mid) and neff_mid >= target_neff:
            best = mid
            high = mid
        else:
            low = mid
    return best


def _warm_start(x_np: np.ndarray, y_np: np.ndarray, family: Family) -> np.ndarray:
    """Warm-start (intercept, beta) using sklearn regressors when possible."""

    try:
        if family == "bernoulli":
            from sklearn.linear_model import LogisticRegression

            model = LogisticRegression(fit_intercept=True, C=4.0, solver="lbfgs")
            model.fit(x_np.reshape(-1, 1), y_np)
            intercept = float(model.intercept_[0])
            beta = float(model.coef_[0][0])
            return np.array([intercept, beta], dtype=np.float64)
        elif family == "poisson":
            from sklearn.linear_model import PoissonRegressor

            model = PoissonRegressor(alpha=0.25, fit_intercept=True, max_iter=200)
            model.fit(x_np.reshape(-1, 1), y_np)
            return np.array([float(model.intercept_), float(model.coef_[0])], dtype=np.float64)
    except Exception:
        pass
    return np.zeros(2, dtype=np.float64)


def solve_ridge_fallback(
    x_pheno: np.ndarray,
    y: np.ndarray,
    *,
    family: Family = "bernoulli",
    ridge_lambda: float = 0.25,
    covariates: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> dict:
    """Simple ridge GLM fallback (no phylogeny).

    Uses sklearn if available; returns a small dict to keep the contract simple.
    """

    if LogisticRegression is None:
        return {"error": "sklearn not installed", "method": "fallback_ridge"}

    X_cols = [np.ones(len(x_pheno)), x_pheno]
    if covariates is not None:
        cov_np = np.asarray(covariates, dtype=float)
        if cov_np.ndim == 1:
            cov_np = cov_np.reshape(-1, 1)
        if cov_np.shape[0] != len(x_pheno):
            raise ValueError(f"covariates shape {cov_np.shape} does not match n={len(x_pheno)}")
        X_cols.append(cov_np)
    X = np.column_stack(X_cols)

    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if family == "bernoulli":
        C_val = 1.0 / max(ridge_lambda, 1e-4)
        model = LogisticRegression(fit_intercept=False, C=C_val, solver="lbfgs", max_iter=500)
        model.fit(X, y, sample_weight=sw)
        beta = float(model.coef_[0][1])
        probs = model.predict_proba(X)[:, 1]
        W = np.diag(probs * (1 - probs) + 1e-8)
        H = X.T @ W @ X + ridge_lambda * np.eye(X.shape[1])
        try:
            cov = np.linalg.inv(H)
            se = float(np.sqrt(cov[1, 1]))
        except Exception:
            se = float("nan")
    elif family == "poisson":
        model = PoissonRegressor(alpha=ridge_lambda, fit_intercept=False, max_iter=500)
        model.fit(X, y, sample_weight=sw)
        beta = float(model.coef_[1])
        mu = model.predict(X)
        W = np.diag(mu + 1e-8)
        H = X.T @ W @ X + ridge_lambda * np.eye(X.shape[1])
        try:
            cov = np.linalg.inv(H)
            se = float(np.sqrt(cov[1, 1]))
        except Exception:
            se = float("nan")
    else:
        return {"error": f"Unsupported family {family}", "method": "fallback_ridge"}

    if np.isfinite(se) and se > 0:
        z = beta / se
        p = float(2.0 * jstats.norm.sf(abs(z)))
    else:
        z = float("nan")
        p = float("nan")

    return {
        "beta": beta,
        "se_beta": se,
        "z_beta": z,
        "wald_p": p,
        "p_value": p,
        "sigma_phylo": 0.0,
        "converged": True,
        "success": True,
        "max_grad": 0.0,
        "n_iter": 0,
        "fun": 0.0,
        "hessian_ok": True,
        "method": "fallback_ridge",
    }


def _pql_loss(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Optional[Array],
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    family: Family,
    clamp_small_sigma: bool,
) -> Array:
    alpha = params[0]
    beta = params[1]

    idx = 2
    cov_term = 0.0
    if covariates is not None:
        n_cov = covariates.shape[1]
        gamma = params[idx : idx + n_cov]
        cov_term = jnp.dot(covariates, gamma)
        idx += n_cov
    log_sigma = params[idx]
    u_raw = params[idx + 1 :]

    sigma_phylo = jnp.exp(log_sigma)
    n = x_pheno.shape[0]
    if clamp_small_sigma and n <= 15:
        sigma_phylo = jnp.minimum(sigma_phylo, 0.5)
    u = sigma_phylo * (L_phylo @ (u_raw * mask))
    eta = alpha + beta * x_pheno + offset + u + cov_term

    if family == "bernoulli":
        ll_point = y * -jax.nn.softplus(-eta) + (1.0 - y) * -jax.nn.softplus(eta)
    elif family == "poisson":
        rate = jnp.exp(jnp.clip(eta, -30.0, 30.0))
        ll_point = y * jnp.log(rate + 1e-12) - rate - jax.lax.lgamma(y + 1.0)
    else:
        raise ValueError(f"Unsupported family: {family}")

    w = weights * mask
    log_lik = jnp.sum(ll_point * w)
    log_prior_u = -0.5 * jnp.sum((u_raw * mask) ** 2)
    log_prior_beta = -0.5 * ridge_lambda * (beta**2)
    log_prior_gamma = 0.0
    if covariates is not None:
        log_prior_gamma = -0.5 * ridge_lambda_cov * jnp.sum(gamma**2)
    log_prior_sigma = -0.5 * (log_sigma**2)

    return -(log_lik + log_prior_u + log_prior_beta + log_prior_gamma + log_prior_sigma)


def _grad_hess_metrics(loss_fn, params, jitter: float) -> tuple[float, float, float, bool]:
    """Return (var_beta, grad_fixed_max, grad_random_max, hess_ok).

    Uses full Hessian when stable; otherwise falls back to fixed-effects (2x2)
    block inversion as a profile approximation to avoid huge SE inflation.
    """

    grads = jax.grad(loss_fn)(params)
    grad_fixed_max = float(jnp.max(jnp.abs(grads[:3])))  # alpha, beta, log_sigma
    grad_random_max = float(jnp.max(jnp.abs(grads[3:]))) if grads.shape[0] > 3 else 0.0

    H = jax.hessian(loss_fn)(params)
    H_reg = H + jitter * jnp.eye(H.shape[0])
    var_beta_full = float("nan")
    hess_ok = True
    try:
        L_H = jnp.linalg.cholesky(H_reg)
        H_inv = jsp.linalg.cho_solve((L_H, True), jnp.eye(H.shape[0]))
        var_beta_full = float(H_inv[1, 1])
    except Exception:
        hess_ok = False

    # Profile (fixed-effects block) fallback if full inversion is bad
    var_beta_profile = float("nan")
    try:
        H_fixed = H[:2, :2]
        H_fixed_reg = H_fixed + jitter * jnp.eye(2)
        H_fixed_inv = jnp.linalg.inv(H_fixed_reg)
        var_beta_profile = float(H_fixed_inv[1, 1])
    except Exception:
        pass

    # Choose variance: prefer full if finite and not absurdly large
    if not np.isfinite(var_beta_full) or var_beta_full > 50.0:
        var_beta = var_beta_profile
    else:
        var_beta = var_beta_full
    hess_ok = hess_ok and np.isfinite(var_beta) and (var_beta > 0)
    return var_beta, grad_fixed_max, grad_random_max, hess_ok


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
            neff_est = _calculate_neff_from_cholesky(jnp.linalg.cholesky(L_raw + 1e-4 * jnp.eye(n_raw)))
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

    mask_np = np.asarray(mask_arr)
    warm = _warm_start(np.asarray(x)[mask_np > 0], np.asarray(y_arr)[mask_np > 0], family)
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
    gamma_init = jnp.zeros((n_cov,), dtype=jnp.float64) if cov_used is not None else jnp.array([], dtype=jnp.float64)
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

    loss_fn = functools.partial(
        _pql_loss,
        x_pheno=x,
        y=y_arr,
        L_phylo=L,
        offset=offset_arr,
        mask=mask_arr,
        covariates=cov_used,
        weights=weights_used,
        ridge_lambda=opts.ridge_lambda,
        ridge_lambda_cov=ridge_lambda_cov,
        family=family,
        clamp_small_sigma=opts.clamp_small_sigma,
    )
    loss_fn_jit = jit(loss_fn)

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

        params = init_params
        damping = 1.0
        nit = 0
        success = False
        for i in range(max(1, opts.maxiter)):
            nit = i + 1
            try:
                new_params, max_g = newton_step(params, damping)
                loss_prev = loss_fn_jit(params)
                loss_new = loss_fn_jit(new_params)
                if loss_new < loss_prev:
                    params = new_params
                    damping = jnp.maximum(1e-4, damping * 0.5)
                    if float(max_g) < opts.grad_tol:
                        success = True
                        break
                else:
                    damping = damping * 5.0
            except Exception:
                damping = damping * 10.0
                continue
        best = params
    else:
        res = optimize.minimize(
            loss_fn_jit,
            init_params,
            method="BFGS",
            tol=opts.tol,
            options={"maxiter": opts.maxiter},
        )
        best = res.x
        success = bool(res.success)
        nit = getattr(res, "nit", opts.maxiter)

    # Ensure we always have a placeholder result object for downstream logging
    if use_newton:
        newton_fun = float(loss_fn(best))
        res = types.SimpleNamespace(
            success=success,
            nit=nit,
            fun=newton_fun,
            message="newton",
        )

    grad_best = jax.grad(loss_fn)(best)
    log_sigma_idx = 2 + n_cov_used
    max_grad_fixed = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))  # alpha, beta, gamma..., log_sigma
    max_grad = max_grad_fixed
    converged = bool(success or (max_grad_fixed < opts.grad_tol))

    hessian_ok = True
    try:
        H = jax.hessian(loss_fn)(best)
        H_reg = H + opts.hessian_jitter * jnp.eye(H.shape[0])
        L_H = jnp.linalg.cholesky(H_reg)
        H_inv = jsp.linalg.cho_solve((L_H, True), jnp.eye(H.shape[0]))
        var_beta = float(H_inv[1, 1])
    except Exception:
        hessian_ok = False
        var_beta = float("nan")

    if (not np.isfinite(var_beta)) or var_beta <= 0:
        # Fallback: numerical Hessian on beta-only line search (profiled u) is complex; use finite diff on beta.
        try:
            eps = 1e-4
            b0 = float(best[1])
            def _beta_slice(bv):
                params = best.at[1].set(bv)
                return loss_fn(params)
            f_plus = _beta_slice(b0 + eps)
            f_minus = _beta_slice(b0 - eps)
            f0 = _beta_slice(b0)
            second = (f_plus - 2 * f0 + f_minus) / (eps ** 2)
            if np.isfinite(second) and second > 0:
                var_beta = float(1.0 / (second + 1e-8))
        except Exception:
            pass

    beta_hat = float(best[1])
    se_beta = float(np.sqrt(var_beta)) if np.isfinite(var_beta) and var_beta > 0 else float("nan")
    z_beta = float(beta_hat / se_beta) if np.isfinite(se_beta) and se_beta > 0 else float("nan")
    wald_p = float(2.0 * jstats.norm.sf(abs(z_beta))) if np.isfinite(z_beta) else float("nan")

    sigma_phylo = float(jnp.exp(best[log_sigma_idx]))
    neff = None
    try:
        neff = _calculate_neff_from_cholesky(L)
    except Exception:
        neff = None

    return SolverResult(
        alpha=float(best[0]),
        beta=beta_hat,
        sigma_phylo=sigma_phylo,
        se_beta=se_beta,
        z_beta=z_beta,
        wald_p=wald_p,
        neff=neff,
        success=bool(res.success),
        converged=converged,
        max_grad=max_grad,
        n_iter=int(getattr(res, "nit", 0)),
        fun=float(res.fun),
        hessian_ok=hessian_ok,
        message=str(getattr(res, "message", "")),
    )


def pad_to_length(arr: np.ndarray, target_len: int, fill_value: float = 0.0) -> np.ndarray:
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
) -> dict:
    """Tiered solver: try full phylogenetic PQL, fall back to ridge GLM.

    Returns a plain dict so callers (e.g., sims) can inspect fallback usage.
    """

    opts = options or SolverOptions(ridge_lambda=ridge_lambda)
    ridge_lambda = opts.ridge_lambda
    if max_iter is not None:
        opts.maxiter = int(max_iter)

    # 0) Blend covariance (Pagel's lambda style): P' = (1 - rho) P + rho I
    rho_blend = float(max(0.0, min(1.0, rho_blend)))
    if rho_blend > 0.0:
        P_blend = (1.0 - rho_blend) * np.asarray(P_cov, float) + rho_blend * np.eye(P_cov.shape[0])
    else:
        P_blend = np.asarray(P_cov, float)

    # 1) Short-circuit for near-independence: if rho is very high, use ridge GLM
    if rho_blend >= 0.85:
        res = solve_ridge_fallback(
            x_pheno,
            y,
            family=family,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        # For consistency, n_eff under pure independence is just N (not phylo-based)
        res.update({
            "n_eff": float(len(y)),
            "method": "fallback_ridge_high_rho",
            "note": f"rho_blend={rho_blend:.2f} >= 0.85; using ridge GLM (no random effect).",
            "rho_blend": rho_blend,
            "rho_used": rho_blend,
        })
        return res

    # 2) Effective sample size check on blended matrix
    n_eff = calculate_neff_from_cov(P_blend)
    if np.isfinite(n_eff) and n_eff < neff_threshold:
        res = solve_ridge_fallback(
            x_pheno,
            y,
            family=family,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update({
            "n_eff": n_eff,
            "method": "fallback_ridge_low_neff",
            "note": f"Low n_eff={n_eff:.2f} < {neff_threshold}; rho_blend={rho_blend}",
            "rho_blend": rho_blend,
            "rho_used": rho_blend,
        })
        return res

    # 3) Attempt phylogenetic Newton/PQL on blended covariance
    failure_reason = "unknown"
    try:
        L = np.linalg.cholesky(np.asarray(P_blend, float) + 1e-6 * np.eye(P_blend.shape[0]))
        mask = np.ones_like(x_pheno, dtype=float)
        res_pql = fit_glmm_laplace(
            x_pheno,
            y,
            L,
            offset=offset,
            covariates=covariates,
            weights=weights,
            mask=mask,
            family=family,
            options=opts,
        )

        if res_pql.converged and np.isfinite(res_pql.z_beta):
            return {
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
            }
        else:
            failure_reason = (
                f"PQL convergence failed: success={res_pql.converged}, max_grad={res_pql.max_grad:.4f}, "
                f"hessian_ok={res_pql.hessian_ok}"
            )
    except Exception as exc:
        failure_reason = f"JAX exception: {exc}"

    # 3) Fallback
    res_fb = solve_ridge_fallback(
        x_pheno,
        y,
        family=family,
        ridge_lambda=ridge_lambda,
        covariates=covariates,
        sample_weight=weights,
    )
    res_fb.update({
        "n_eff": n_eff,
        "note": f"PQL failed or did not converge; {failure_reason}",
        "rho_blend": rho_blend,
        "rho_used": rho_blend,
    })
    return res_fb


# ---------------------------------------------------------------------------
# Batched null permutations (fast ridge path; PQL falls back to serial loop)
# ---------------------------------------------------------------------------


def _ridge_logistic_beta_se(x: Array, y: Array, ridge_lambda: float) -> tuple[Array, Array]:
    """IRLS for ridge logistic regression (intercept + single covariate).

    Written in pure JAX so it can be vmapped over permutations.
    """

    X = jnp.stack([jnp.ones_like(x), x], axis=1)

    def irls_step(beta):
        eta = X @ beta
        p = jax.nn.sigmoid(eta)
        W = p * (1.0 - p)
        # Working response
        z = eta + (y - p) / jnp.clip(W, 1e-6, None)
        XtW = X.T * W
        H = XtW @ X + ridge_lambda * jnp.eye(2)
        b = XtW @ z
        beta_new = jsp.linalg.solve(H, b)
        return beta_new

    beta = jnp.zeros((2,), dtype=jnp.float64)
    for _ in range(6):
        beta = irls_step(beta)

    eta = X @ beta
    p = jax.nn.sigmoid(eta)
    W = p * (1.0 - p)
    XtW = X.T * W
    H = XtW @ X + ridge_lambda * jnp.eye(2)
    cov = jnp.linalg.inv(H)
    se_beta = jnp.sqrt(jnp.maximum(cov[1, 1], 1e-12))
    return beta[1], se_beta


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
            beta_b, se_b = jax.vmap(lambda yy: _ridge_logistic_beta_se(x, yy, ridge_lambda))(y_batch)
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
