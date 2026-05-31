"""Deterministic GLMM solver for OrthoGLMM (Laplace/PQL).

This module provides the deterministic production solver using
Penalized Quasi-Likelihood (PQL) with a Laplace-style Hessian for Wald
statistics. The implementation follows the design in
"Deterministic GLMM Solver (OrthoGLMM-Laplace)".
"""

from __future__ import annotations

import functools
import hashlib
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

from orthoglmm.statistics import rank_inverse_normal, covariance_to_correlation

try:
    from orthoglmm.elastic_phylo import ElasticPhyloKernel
except Exception:
    ElasticPhyloKernel = None  # Optional elastic support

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


_BRIDGE_INVERSE_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _array_content_cache_key(arr: np.ndarray | Array) -> tuple[np.ndarray, tuple]:
    """Return a contiguous float64 array and a content-based cache key."""

    arr64 = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    digest = hashlib.blake2b(arr64.view(np.uint8), digest_size=16).hexdigest()
    return arr64, (arr64.shape, arr64.dtype.str, digest)


def _cached_bridge_inverse(
    phylo_cov: np.ndarray | Array,
) -> tuple[np.ndarray, np.ndarray]:
    cov, cov_key = _array_content_cache_key(phylo_cov)
    key = ("bridge_inverse", cov_key)
    cached = _BRIDGE_INVERSE_CACHE.get(key)
    if cached is not None:
        return cached
    n = cov.shape[0]
    inv_cov = np.linalg.inv(cov + 0.01 * np.eye(n, dtype=np.float64))
    cached = (cov, inv_cov)
    _BRIDGE_INVERSE_CACHE[key] = cached
    return cached


def get_bridge_weights(
    y: np.ndarray | Array,
    phylo_cov: np.ndarray | Array,
    scale: float = 5.0,
    r2_disable: float = 0.95,
) -> np.ndarray:
    """Up-weight species that deviate from phylogenetic expectation.

    Implements the Kriging-like residual weighting proposed in the handoff doc.
    If the trait is almost perfectly explained by the phylogeny (R^2 above
    ``r2_disable``), weights are set to 1.0 to avoid degenerate scaling.
    """

    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    cov, inv_cov = _cached_bridge_inverse(phylo_cov)
    if np.isnan(y_arr).any():
        # Replace NaN with mean to avoid propagation; these positions get minimal residuals.
        mean = np.nanmean(y_arr)
        y_arr = np.where(np.isnan(y_arr), mean, y_arr)
    y_expect = cov @ (inv_cov @ y_arr)
    resid = y_arr - y_expect

    # Coefficient of determination relative to mean-centered y
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y_arr - np.mean(y_arr)) ** 2) + 1e-12
    r2 = 1.0 - (ss_res / ss_tot)
    if np.isfinite(r2) and (float(r2) >= float(r2_disable)):
        return np.ones_like(y_arr, dtype=np.float64)

    resid_abs = np.abs(resid)
    res_norm = (resid_abs - np.min(resid_abs)) / (
        np.max(resid_abs) - np.min(resid_abs) + 1e-9
    )
    weights = 1.0 + (float(scale) * res_norm)
    return np.asarray(weights, dtype=np.float64)


# ---------------------------------------------------------------------------
# Firth-style penalized logistic helpers
# ---------------------------------------------------------------------------


def _build_firth_design(
    x: Array, covariates: Optional[Array], mask: Array
) -> tuple[np.ndarray, int]:
    mask_np = np.asarray(mask) > 0
    n_valid = int(mask_np.sum())
    if n_valid < 3:
        return np.empty((0, 0), dtype=np.float64), 0

    cols: list[np.ndarray] = [
        np.ones(n_valid, dtype=np.float64),
        np.asarray(x, dtype=np.float64)[mask_np],
    ]
    n_cov = 0
    if covariates is not None:
        cov_np = np.asarray(covariates, dtype=np.float64)
        if cov_np.ndim == 1:
            cov_np = cov_np.reshape(-1, 1)
        n_cov = int(cov_np.shape[1])
        for j in range(n_cov):
            cols.append(cov_np[:, j][mask_np])
    X = np.column_stack(cols)
    return X, n_cov


def _firth_loss(
    beta: Array, X: Array, y: Array, offset: Array, weights: Array, ridge_lambda: float
) -> Array:
    logits = X @ beta
    if offset is not None:
        logits = logits + offset
    log_lik_terms = y * -jax.nn.softplus(-logits) + (1.0 - y) * -jax.nn.softplus(logits)
    ll = jnp.sum(weights * log_lik_terms)
    probs = jax.nn.sigmoid(logits)
    var = jnp.clip(probs * (1.0 - probs), 1e-9, 0.25)
    var = var * weights
    fisher = (X.T * var) @ X
    fisher = fisher + 1e-6 * jnp.eye(fisher.shape[0])
    _, logdet = jnp.linalg.slogdet(fisher)
    l2_pen = 0.5 * ridge_lambda * jnp.sum(beta[1:] ** 2)
    return -(ll + 0.5 * logdet - l2_pen)


@jit
def _firth_loss_dynamic(
    beta: Array, X: Array, y: Array, offset: Array, weights: Array, ridge_lambda: float
) -> Array:
    return _firth_loss(beta, X, y, offset, weights, ridge_lambda)


@jit
def _firth_newton_step_dynamic(
    beta: Array,
    X: Array,
    y: Array,
    offset: Array,
    weights: Array,
    ridge_lambda: float,
    jitter: float,
) -> tuple[Array, Array, Array, Array]:
    loss_args = (X, y, offset, weights, ridge_lambda)
    g = jax.grad(_firth_loss_dynamic)(beta, *loss_args)
    H = jax.hessian(_firth_loss_dynamic)(beta, *loss_args)
    H_reg = H + (jitter + 1e-9) * jnp.eye(H.shape[0])
    step = jsp.linalg.solve(H_reg, g)
    beta_new = beta - step
    loss_new = _firth_loss_dynamic(beta_new, *loss_args)
    return beta_new, jnp.linalg.norm(step), jnp.max(jnp.abs(g)), loss_new


@jit
def _firth_cov_dynamic(
    beta: Array,
    X: Array,
    y: Array,
    offset: Array,
    weights: Array,
    ridge_lambda: float,
    jitter: float,
) -> Array:
    H = jax.hessian(_firth_loss_dynamic)(beta, X, y, offset, weights, ridge_lambda)
    H_reg = H + jitter * jnp.eye(H.shape[0])
    return jsp.linalg.inv(H_reg)


def _solve_firth(
    loss_fn, beta_init: Array, max_iter: int, tol: float, jitter: float
) -> tuple[np.ndarray, Optional[np.ndarray], bool, float, float, int]:
    grad_fn = jax.grad(loss_fn)
    hess_fn = jax.hessian(loss_fn)
    beta = jnp.asarray(beta_init, dtype=jnp.float64)
    success = False
    grad_norm = float("inf")
    loss_val = float(loss_fn(beta))
    for it in range(max_iter):
        g = grad_fn(beta)
        grad_norm = float(jnp.max(jnp.abs(g)))
        H = hess_fn(beta)
        H_reg = H + (jitter + 1e-9) * jnp.eye(H.shape[0])
        try:
            step = jsp.linalg.solve(H_reg, g)
        except Exception:
            jitter *= 10.0
            continue
        beta_new = beta - step
        loss_val = float(loss_fn(beta_new))
        if float(jnp.linalg.norm(step)) < tol:
            beta = beta_new
            success = True
            break
        beta = beta_new
    cov = None
    cov_ok = False
    try:
        H = hess_fn(beta)
        H_reg = H + jitter * jnp.eye(H.shape[0])
        cov = jsp.linalg.inv(H_reg)
        cov_ok = True
    except Exception:
        cov = None
    return (
        np.asarray(beta),
        np.asarray(cov) if cov_ok else None,
        success,
        grad_norm,
        loss_val,
        it + 1,
    )


def _solve_firth_dynamic(
    X: Array,
    y: Array,
    offset: Array,
    weights: Array,
    ridge_lambda: float,
    beta_init: Array,
    max_iter: int,
    tol: float,
    jitter: float,
) -> tuple[np.ndarray, Optional[np.ndarray], bool, float, float, int]:
    beta = jnp.asarray(beta_init, dtype=jnp.float64)
    success = False
    grad_norm = float("inf")
    loss_val = float(_firth_loss_dynamic(beta, X, y, offset, weights, ridge_lambda))
    it = 0
    for it in range(max_iter):
        try:
            beta_new, step_norm, grad_abs_max, loss_new = _firth_newton_step_dynamic(
                beta,
                X,
                y,
                offset,
                weights,
                float(ridge_lambda),
                float(jitter),
            )
        except Exception:
            jitter *= 10.0
            continue
        step_norm_f = float(step_norm)
        grad_norm = float(grad_abs_max)
        loss_val = float(loss_new)
        if not (
            np.isfinite(step_norm_f)
            and np.isfinite(grad_norm)
            and np.isfinite(loss_val)
        ):
            jitter *= 10.0
            continue
        beta = beta_new
        if step_norm_f < tol:
            success = True
            break
    cov = None
    cov_ok = False
    try:
        cov = _firth_cov_dynamic(
            beta, X, y, offset, weights, float(ridge_lambda), float(jitter)
        )
        cov_np = np.asarray(cov)
        cov_ok = bool(np.all(np.isfinite(cov_np)))
    except Exception:
        cov = None
    return (
        np.asarray(beta),
        np.asarray(cov) if cov_ok else None,
        success,
        grad_norm,
        loss_val,
        it + 1,
    )


def _run_firth_refit(
    x: Array,
    y: Array,
    covariates: Optional[Array],
    offset: Array,
    weights: Array,
    mask: Array,
    beta_init: np.ndarray,
    opts: "SolverOptions",
) -> Optional[dict]:
    if bool(np.all(mask <= 0)):
        return None

    X, _ = _build_firth_design(x, covariates, mask)
    if X.size == 0:
        return None

    mask_np = np.asarray(mask) > 0
    y_vec = np.asarray(y, dtype=np.float64)[mask_np]
    offset_vec = np.asarray(offset, dtype=np.float64)[mask_np]
    weights_vec = np.asarray(weights, dtype=np.float64)[mask_np]
    weights_vec = np.clip(weights_vec, 1e-6, None)

    X_j = jnp.asarray(X, dtype=jnp.float64)
    y_j = jnp.asarray(y_vec, dtype=jnp.float64)
    offset_j = jnp.asarray(offset_vec, dtype=jnp.float64)
    weights_j = jnp.asarray(weights_vec, dtype=jnp.float64)
    firth_ridge = float(max(opts.firth_ridge_lambda, opts.ridge_lambda))

    beta0 = jnp.asarray(beta_init, dtype=jnp.float64)
    beta, cov, success, grad_norm, loss_val, n_iter = _solve_firth_dynamic(
        X_j,
        y_j,
        offset_j,
        weights_j,
        firth_ridge,
        beta0,
        max_iter=int(opts.firth_max_iter),
        tol=float(opts.firth_tol),
        jitter=float(opts.hessian_jitter),
    )
    return {
        "beta": beta,
        "cov": cov,
        "success": success,
        "grad_norm": grad_norm,
        "loss": loss_val,
        "n_iter": n_iter,
    }


@dataclass
class SolverOptions:
    """Configurable knobs for the deterministic solver."""

    ridge_lambda: float = 0.10  # weak Normal prior on covariates/random effects
    maxiter: int = 1000
    tol: float = 1e-3
    grad_tol: float = 1e-2
    hessian_jitter: float = 1e-4
    standardize: bool = False  # z-score continuous predictors
    compact_if_neff_lt: float = (
        0.0  # if >0, slice arrays to observed mask when neff below threshold
    )
    clamp_small_sigma: bool = True  # clamp sigma_phylo toward 0 for tiny neff
    use_newton: bool = True  # toggle newton vs. scipy BFGS
    pql_iterations: int = 3  # >1 enables iterative PQL working-response updates
    focal_ridge_lambda: float = 1e-4  # soft prior on focal beta (bernoulli)
    focal_ridge_lambda_poisson: Optional[float] = (
        1e-5  # minimal prior for RINT/gaussian copy-mode
    )
    use_firth: bool = True  # apply Firth bias correction to Bernoulli fixed effects
    firth_max_iter: int = 25
    firth_tol: float = 1e-5
    firth_ridge_lambda: float = 1e-4
    use_rint_poisson: bool = True  # variance-stabilize copy-number responses
    max_pql_dim: int = (
        512  # dense Hessian guard: params are roughly n_species + fixed effects + sigma
    )


@dataclass
class SolverResult:
    alpha: float
    beta: float
    sigma_phylo: float
    se_beta: float
    z_beta: float
    wald_p: float
    beta_ci_low: float
    beta_ci_high: float
    odds_ratio: float
    odds_ratio_ci_low: float
    odds_ratio_ci_high: float
    neff: float | None
    success: bool
    converged: bool
    max_grad: float
    n_iter: int
    fun: float
    hessian_ok: bool
    message: str


def _ci_from_beta(
    beta_val: float, se_val: float
) -> tuple[float, float, float, float, float]:
    if not (np.isfinite(beta_val) and np.isfinite(se_val) and se_val > 0):
        return (float("nan"),) * 5
    crit_local = float(jstats.norm.ppf(0.975))
    beta_low = float(beta_val - crit_local * se_val)
    beta_high = float(beta_val + crit_local * se_val)
    or_mid = float(np.exp(beta_val))
    or_low = float(np.exp(beta_low))
    or_high = float(np.exp(beta_high))
    return beta_low, beta_high, or_mid, or_low, or_high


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


def _safe_covariates(
    covariates: Optional[Array], n: int
) -> Tuple[Optional[Array], int]:
    if covariates is None:
        return None, 0
    cov = jnp.asarray(covariates, dtype=jnp.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.shape[0] != n:
        raise ValueError(f"covariates shape {cov.shape} does not match n={n}")
    return cov, int(cov.shape[1])


def _pad_inputs_for_solver(
    x: np.ndarray,
    y: np.ndarray,
    P_cov: np.ndarray,
    offset: Optional[np.ndarray],
    covariates: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    pad_to_n: Optional[int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("x_pheno and y must have the same length")
    n = x_arr.shape[0]

    def _prep_vec(vec: Optional[np.ndarray], fill: float) -> np.ndarray:
        if vec is None:
            base = np.full(n, fill, dtype=np.float64)
        else:
            arr = np.asarray(vec, dtype=np.float64).reshape(-1)
            if arr.shape[0] != n:
                raise ValueError(f"Vector length {arr.shape[0]} does not match n={n}")
            base = arr
        return base

    offset_arr = _prep_vec(offset, 0.0)
    weights_arr = _prep_vec(weights, 1.0)
    cov_arr = None
    if covariates is not None:
        cov_np = np.asarray(covariates, dtype=np.float64)
        if cov_np.ndim == 1:
            cov_np = cov_np.reshape(-1, 1)
        if cov_np.shape[0] != n:
            raise ValueError(f"covariates shape {cov_np.shape} does not match n={n}")
        cov_arr = cov_np

    P_arr = np.asarray(P_cov, dtype=np.float64)
    if P_arr.shape[0] != n or P_arr.shape[1] != n:
        raise ValueError(f"Covariance shape {P_arr.shape} does not match n={n}")

    if pad_to_n is None or int(pad_to_n) == n:
        mask = np.ones(n, dtype=np.float64)
        return x_arr, y_arr, P_arr, offset_arr, cov_arr, weights_arr, mask

    pad_target = int(pad_to_n)
    if pad_target < n:
        raise ValueError(f"pad_to_n={pad_target} smaller than current n={n}")

    def _pad_vec(vec: np.ndarray, fill: float) -> np.ndarray:
        if vec.shape[0] == pad_target:
            return vec
        pad_len = pad_target - vec.shape[0]
        pad_block = np.full(pad_len, fill, dtype=vec.dtype)
        return np.concatenate([vec, pad_block], axis=0)

    x_pad = _pad_vec(x_arr, 0.0)
    y_pad = _pad_vec(y_arr, 0.0)
    offset_pad = _pad_vec(offset_arr, 0.0)
    weights_pad = _pad_vec(weights_arr, 0.0)
    cov_pad = cov_arr
    if cov_pad is not None:
        pad_rows = pad_target - cov_pad.shape[0]
        if pad_rows > 0:
            cov_pad = np.vstack(
                [cov_pad, np.zeros((pad_rows, cov_pad.shape[1]), dtype=cov_pad.dtype)]
            )
    mask = np.zeros(pad_target, dtype=np.float64)
    mask[:n] = 1.0
    P_pad = np.eye(pad_target, dtype=np.float64)
    P_pad[:n, :n] = P_arr
    return x_pad, y_pad, P_pad, offset_pad, cov_pad, weights_pad, mask


def _zscore(x: Array, mask: Array) -> Array:
    valid = mask > 0
    if not bool(jnp.any(valid)):
        return x
    mean = jnp.sum(x * mask) / jnp.sum(mask)
    var = jnp.sum(((x - mean) ** 2) * mask) / jnp.sum(mask)
    std = jnp.sqrt(jnp.maximum(var, 1e-12))
    z = (x - mean) / std
    return jnp.where(var <= 1e-12, jnp.zeros_like(x), z)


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


def find_optimal_rho(
    P_cov: np.ndarray, target_neff: float = 15.0, iters: int = 12
) -> float:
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
    """Cheap GLM warm-start for the focal intercept/slope.

    This is only an optimizer seed; the downstream PQL solve is unchanged.  A
    small in-module IRLS/OLS warm start avoids importing and fitting sklearn
    models for every null solve, which dominates low-rho calibration overhead.
    """

    x = np.asarray(x_np, dtype=np.float64).reshape(-1)
    y = np.asarray(y_np, dtype=np.float64).reshape(-1)
    if x.size == 0 or x.shape[0] != y.shape[0]:
        return np.zeros(2, dtype=np.float64)
    X = np.column_stack([np.ones_like(x), x])

    if family == "bernoulli":
        vals = np.unique(y[np.isfinite(y)])
        if vals.size < 2:
            p = float(np.clip(np.nanmean(y) if y.size else 0.5, 1e-4, 1.0 - 1e-4))
            return np.array([np.log(p / (1.0 - p)), 0.0], dtype=np.float64)
        beta = np.zeros(2, dtype=np.float64)
        ridge = np.diag([0.0, 0.25])
        for _ in range(8):
            eta = np.clip(X @ beta, -20.0, 20.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(mu * (1.0 - mu), 1e-4, 0.25)
            z = eta + (y - mu) / w
            H = X.T @ (w[:, None] * X) + ridge
            b = X.T @ (w * z)
            try:
                beta_new = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
            if np.max(np.abs(beta_new - beta)) < 1e-5:
                beta = beta_new
                break
            beta = beta_new
        return np.clip(beta, -10.0, 10.0).astype(np.float64)

    if family == "poisson":
        y_clip = np.clip(y, 0.0, None)
        beta = np.array([np.log(np.mean(y_clip) + 1e-3), 0.0], dtype=np.float64)
        ridge = np.diag([0.0, 0.25])
        for _ in range(8):
            eta = np.clip(X @ beta, -20.0, 20.0)
            mu = np.exp(eta)
            w = np.clip(mu, 1e-4, 1e6)
            z = eta + (y_clip - mu) / w
            H = X.T @ (w[:, None] * X) + ridge
            b = X.T @ (w * z)
            try:
                beta_new = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
            if np.max(np.abs(beta_new - beta)) < 1e-5:
                beta = beta_new
                break
            beta = beta_new
        return np.clip(beta, -10.0, 10.0).astype(np.float64)

    if family == "gaussian":
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            return np.asarray(beta, dtype=np.float64)
        except np.linalg.LinAlgError:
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

    x_arr = np.asarray(x_pheno, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"x_pheno length {x_arr.shape[0]} != y length {y_arr.shape[0]}"
        )

    x_vec = x_arr.reshape(-1, 1)
    feature_cols = [x_vec]
    if covariates is not None:
        cov_np = np.asarray(covariates, dtype=float)
        if cov_np.ndim == 1:
            cov_np = cov_np.reshape(-1, 1)
        if cov_np.shape[0] != x_arr.shape[0]:
            raise ValueError(
                f"covariates shape {cov_np.shape} does not match n={x_arr.shape[0]}"
            )
        feature_cols.append(cov_np)
    X_feat = np.hstack(feature_cols)

    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if sw is not None and sw.shape[0] != x_arr.shape[0]:
        raise ValueError(
            f"sample_weight length {sw.shape[0]} does not match n={x_arr.shape[0]}"
        )
    if family == "bernoulli":
        if LogisticRegression is None:
            return {"error": "sklearn not installed", "method": "fallback_ridge"}
        C_val = 1.0 / max(ridge_lambda, 1e-4)
        model = LogisticRegression(
            fit_intercept=True, C=C_val, solver="lbfgs", max_iter=500
        )
        model.fit(X_feat, y_arr, sample_weight=sw)
        beta = float(model.coef_[0][0])
        probs = model.predict_proba(X_feat)[:, 1]
        work_w = probs * (1 - probs) + 1e-8
        if sw is not None:
            work_w = work_w * sw
        X_design = np.column_stack([np.ones(x_arr.shape[0]), X_feat])
        penalty_diag = np.concatenate([[0.0], np.full(X_feat.shape[1], ridge_lambda)])
        H = X_design.T @ (work_w[:, None] * X_design) + np.diag(penalty_diag)
        try:
            cov = np.linalg.inv(H)
            se = float(np.sqrt(cov[1, 1]))
        except Exception:
            se = float("nan")
        n_iter = int(np.atleast_1d(getattr(model, "n_iter_", [0]))[0])
    elif family == "poisson":
        if PoissonRegressor is None:
            return {"error": "sklearn not installed", "method": "fallback_ridge"}
        model = PoissonRegressor(alpha=ridge_lambda, fit_intercept=True, max_iter=500)
        model.fit(X_feat, y_arr, sample_weight=sw)
        beta = float(model.coef_[0])
        mu = model.predict(X_feat)
        work_w = mu + 1e-8
        if sw is not None:
            work_w = work_w * sw
        X_design = np.column_stack([np.ones(x_arr.shape[0]), X_feat])
        penalty_diag = np.concatenate([[0.0], np.full(X_feat.shape[1], ridge_lambda)])
        H = X_design.T @ (work_w[:, None] * X_design) + np.diag(penalty_diag)
        try:
            cov = np.linalg.inv(H)
            se = float(np.sqrt(cov[1, 1]))
        except Exception:
            se = float("nan")
        n_iter = int(getattr(model, "n_iter_", 0))
    elif family == "gaussian":
        X_design = np.column_stack([np.ones(x_arr.shape[0]), X_feat])
        weights = (
            np.ones(x_arr.shape[0], dtype=float)
            if sw is None
            else np.asarray(sw, dtype=float)
        )
        penalty_diag = np.concatenate([[0.0], np.full(X_feat.shape[1], ridge_lambda)])
        W = weights[:, None]
        H = X_design.T @ (W * X_design) + np.diag(penalty_diag)
        b = X_design.T @ (weights * y_arr)
        coef = np.linalg.solve(H, b)
        beta = float(coef[1])
        resid = y_arr - X_design @ coef
        dof = max(len(y_arr) - X_design.shape[1], 1)
        sigma2 = float(np.sum(weights * resid**2) / dof)
        cov = np.linalg.inv(H)
        se = float(np.sqrt(max(sigma2 * cov[1, 1], 1e-12)))
        n_iter = 0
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
        "n_iter": int(n_iter),
        "fun": 0.0,
        "hessian_ok": True,
        "method": "fallback_ridge",
    }


def _log_likelihood(
    y: Array, eta: Array, family: Family, mask: Array, weights: Array
) -> Array:
    if family == "bernoulli":
        ll_point = y * -jax.nn.softplus(-eta) + (1.0 - y) * -jax.nn.softplus(eta)
    elif family == "poisson":
        rate = jnp.exp(jnp.clip(eta, -30.0, 30.0))
        ll_point = y * jnp.log(rate + 1e-12) - rate - jax.lax.lgamma(y + 1.0)
    elif family == "gaussian":
        ll_point = -0.5 * (y - eta) ** 2
    else:
        raise ValueError(f"Unsupported family: {family}")

    return jnp.sum(ll_point * weights * mask)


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
    focal_ridge_lambda: float,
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

    log_lik = _log_likelihood(y, eta, family, mask, weights)
    log_prior_u = -0.5 * jnp.sum((u_raw * mask) ** 2)
    log_prior_beta = -0.5 * focal_ridge_lambda * (beta**2)
    log_prior_gamma = 0.0
    if covariates is not None:
        log_prior_gamma = -0.5 * ridge_lambda_cov * jnp.sum(gamma**2)
    log_prior_sigma = -0.5 * (log_sigma**2)

    penalty = 0.0
    if family == "gaussian":
        total_var = 1.0 + sigma_phylo**2
        penalty = 50.0 * (total_var - 1.0) ** 2

    return (
        -(log_lik + log_prior_u + log_prior_beta + log_prior_gamma + log_prior_sigma)
        + penalty
    )


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_loss_dynamic(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> Array:
    """PQL loss with all data as dynamic JAX args.

    Keeping this function object stable lets XLA reuse compiled executables
    across null solves with the same padded shapes. The closure-based fallback
    below is retained for scipy/BFGS, but the production Newton path should use
    this dynamic form to avoid one compilation per null task.
    """

    return _pql_loss(
        params,
        x_pheno=x_pheno,
        y=y,
        L_phylo=L_phylo,
        offset=offset,
        mask=mask,
        covariates=covariates,
        weights=weights,
        ridge_lambda=ridge_lambda,
        ridge_lambda_cov=ridge_lambda_cov,
        focal_ridge_lambda=focal_ridge_lambda,
        family=family,
        clamp_small_sigma=clamp_small_sigma,
    )


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_newton_step_dynamic(
    params: Array,
    damping: float,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> tuple[Array, Array, Array, Array]:
    loss_args = (
        x_pheno,
        y,
        L_phylo,
        offset,
        mask,
        covariates,
        weights,
        ridge_lambda,
        ridge_lambda_cov,
        focal_ridge_lambda,
        family,
        clamp_small_sigma,
    )
    g = jax.grad(_pql_loss_dynamic)(params, *loss_args)
    H = jax.hessian(_pql_loss_dynamic)(params, *loss_args)
    H_damp = H + damping * jnp.eye(H.shape[0])
    L_H = jnp.linalg.cholesky(H_damp)
    step = jsp.linalg.cho_solve((L_H, True), -g)
    new_params = params + step
    loss_prev = _pql_loss_dynamic(params, *loss_args)
    loss_new = _pql_loss_dynamic(new_params, *loss_args)
    return new_params, jnp.max(jnp.abs(g)), loss_prev, loss_new


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_grad_hess_dynamic(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> tuple[Array, Array, Array]:
    loss_args = (
        x_pheno,
        y,
        L_phylo,
        offset,
        mask,
        covariates,
        weights,
        ridge_lambda,
        ridge_lambda_cov,
        focal_ridge_lambda,
        family,
        clamp_small_sigma,
    )
    loss_val = _pql_loss_dynamic(params, *loss_args)
    grad_val = jax.grad(_pql_loss_dynamic)(params, *loss_args)
    hess_val = jax.hessian(_pql_loss_dynamic)(params, *loss_args)
    return loss_val, grad_val, hess_val


def _linear_predictor(params, x_pheno, offset, covariates, L_phylo, mask):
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
    u = sigma_phylo * (L_phylo @ (u_raw * mask))
    return alpha + beta * x_pheno + offset + cov_term + u


def _grad_hess_metrics(
    loss_fn, params, jitter: float, n_fixed: int = 2
) -> tuple[float, float, float, bool]:
    """Return (var_beta, grad_fixed_max, grad_random_max, hess_ok).

    Uses full Hessian when stable; otherwise falls back to Schur complement
    profile variance (marginalizing over random effects).

    ``n_fixed`` is the number of fixed-effect parameters at the start of
    ``params`` (alpha, beta, and any covariates).  The remaining entries
    are treated as random-effect / variance parameters for the Schur
    complement.
    """

    grads = jax.grad(loss_fn)(params)
    grad_fixed_max = float(
        jnp.max(jnp.abs(grads[: n_fixed + 1]))
    )  # fixed effects + log_sigma
    grad_random_max = (
        float(jnp.max(jnp.abs(grads[n_fixed + 1 :])))
        if grads.shape[0] > n_fixed + 1
        else 0.0
    )

    H = jax.hessian(loss_fn)(params)
    H_reg = H + jitter * jnp.eye(H.shape[0])
    var_beta_full = float("nan")
    hess_ok = True
    try:
        L_H = jnp.linalg.cholesky(H_reg)
        e_beta = jnp.zeros((H.shape[0],), dtype=H.dtype).at[1].set(1.0)
        beta_col = jsp.linalg.cho_solve((L_H, True), e_beta)
        var_beta_full = float(beta_col[1])
    except Exception:
        hess_ok = False

    # Profile fallback via Schur complement if full inversion is bad.
    # S = H_ff - H_fr @ inv(H_rr) @ H_rf gives the marginal variance of
    # fixed effects after integrating out random effects.
    var_beta_profile = float("nan")
    try:
        H_ff = H_reg[:n_fixed, :n_fixed]
        H_fr = H_reg[:n_fixed, n_fixed:]
        H_rr = H_reg[n_fixed:, n_fixed:]
        S = H_ff - H_fr @ jnp.linalg.solve(H_rr, H_fr.T)
        S_reg = S + jitter * jnp.eye(S.shape[0])
        var_beta_profile = float(jnp.linalg.inv(S_reg)[1, 1])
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


# ---------------------------------------------------------------------------
# Batched null permutations (fast ridge path; PQL falls back to serial loop)
# ---------------------------------------------------------------------------


def _ridge_logistic_beta_se(
    x: Array, y: Array, ridge_lambda: float
) -> tuple[Array, Array]:
    """IRLS for ridge logistic regression (intercept + single covariate).

    Written in pure JAX so it can be vmapped over permutations.
    """

    X = jnp.stack([jnp.ones_like(x), x], axis=1)
    penalty = jnp.diag(jnp.array([0.0, float(ridge_lambda)], dtype=jnp.float64))

    def irls_step(beta):
        eta = X @ beta
        p = jax.nn.sigmoid(eta)
        W = p * (1.0 - p)
        # Working response
        z = eta + (y - p) / jnp.clip(W, 1e-6, None)
        XtW = X.T * W
        H = XtW @ X + penalty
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
    H = XtW @ X + penalty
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


# -----------------------------------------------------------------------------
# Elastic phylogenetic solver (learnable branch lengths)
# -----------------------------------------------------------------------------


def fit_glmm_laplace_elastic(
    x_pheno: Array | np.ndarray,
    y: Array | np.ndarray,
    elastic_kernel: ElasticPhyloKernel,
    *,
    init_branch_scalars: Optional[Array | np.ndarray] = None,
    branch_penalty_weight: float = 0.1,
    offset: Optional[Array | np.ndarray] = None,
    covariates: Optional[Array | np.ndarray] = None,
    weights: Optional[Array | np.ndarray] = None,
    mask: Optional[Array | np.ndarray] = None,
    family: Family = "bernoulli",
    options: SolverOptions | None = None,
) -> ElasticSolverResult:
    """Fit a GLMM with elastic (learnable) branch lengths.

    This is an experimental extension of `fit_glmm_laplace` where the phylogenetic
    covariance is not fixed but can be stretched or shrunk via learnable branch
    scalars. This allows the phylogeny to adapt to trait data.

    Parameters
    ----------
    x_pheno : array
        Phenotype indicator/continuous predictor of shape (N,).
    y : array
        Response vector of shape (N,).
    elastic_kernel : ElasticPhyloKernel
        Elastic phylogenetic kernel with tree structure.
    init_branch_scalars : array, optional
        Initial branch scalars (log scale). If None, initialized to zeros.
    branch_penalty_weight : float, default=0.1
        L2 regularization on branch scalars to prevent overfitting.
    offset : array, optional
        Offset term (e.g., log total genes).
    covariates : array, optional
        Additional covariates of shape (N, n_cov).
    weights : array, optional
        Observation weights.
    mask : array, optional
        Binary mask (1=observed, 0=missing) of shape (N,).
    family : "bernoulli" | "poisson"
        Likelihood family.
    options : SolverOptions
        Hyperparameters controlling optimization.

    Returns
    -------
    ElasticSolverResult
        Result object containing:
        - All fields from SolverResult (alpha, beta, se, z, p, etc.)
        - branch_scalars: learned branch scalars (log scale)
        - branch_stretch_factors: multiplicative stretch factors
        - branch_penalty: value of branch penalty term
        - branch_summary: summary of stretching statistics

    Notes
    -----
    This is EXPERIMENTAL. The elastic solver adds ~1000 parameters (one per branch)
    to the optimization, which can:
    - Increase computational cost
    - Risk overfitting if branch_penalty_weight is too small
    - Fail to converge if the tree is poorly identified from the data

    Recommended usage:
    - Use strong branch_penalty_weight (0.1-1.0) initially
    - Validate on held-out genes or via cross-validation
    - Compare with fixed-covariance solver to verify improvement

    See Also
    --------
    fit_glmm_laplace : Fixed-covariance solver
    orthoglmm.elastic_phylo.ElasticPhyloKernel : Elastic kernel class
    """

    if ElasticPhyloKernel is None:
        raise ImportError(
            "ElasticPhyloKernel not available. "
            "Ensure orthoglmm.elastic_phylo can be imported."
        )

    opts = options or SolverOptions()

    x_raw = jnp.asarray(x_pheno, dtype=jnp.float64)
    y_raw = jnp.asarray(y, dtype=jnp.float64)
    n_raw = x_raw.shape[0]

    offset_arr = _safe_offset(offset, n_raw)
    mask_arr = _safe_mask(mask, n_raw)
    cov_arr, n_cov = _safe_covariates(covariates, n_raw)
    weights_arr = _safe_weights(weights, n_raw)

    # Validate elastic kernel
    if elastic_kernel.n_nodes != n_raw:
        # Kernel includes internal nodes, we only observe tips
        # For now, require exact match
        raise ValueError(
            f"Elastic kernel has {elastic_kernel.n_nodes} nodes "
            f"but data has {n_raw} observations. "
            f"These should match for tip-only data."
        )

    # Initialize branch scalars
    if init_branch_scalars is None:
        log_branch_scalars_init = jnp.asarray(
            elastic_kernel.init_scalars(), dtype=jnp.float64
        )
    else:
        log_branch_scalars_init = jnp.asarray(init_branch_scalars, dtype=jnp.float64)
        if log_branch_scalars_init.shape[0] != elastic_kernel.n_branches:
            raise ValueError(
                f"Expected {elastic_kernel.n_branches} branch scalars, "
                f"got {log_branch_scalars_init.shape[0]}"
            )

    n_branches = elastic_kernel.n_branches

    # For simplicity, don't compact in elastic mode (tree structure matters)
    x = x_raw
    y_arr = y_raw
    cov_used = cov_arr
    weights_used = weights_arr

    n = x.shape[0]

    if opts.standardize:
        x = _zscore(x, mask_arr)
        if cov_used is not None:
            cov_cols = []
            for j in range(cov_used.shape[1]):
                cov_cols.append(_zscore(cov_used[:, j], mask_arr))
            cov_used = jnp.stack(cov_cols, axis=1)

    n_cov_used = int(cov_used.shape[1]) if cov_used is not None else 0

    # Warm start (ignore elastic phylogeny for initialization)
    mask_np = np.asarray(mask_arr)
    warm = _warm_start(
        np.asarray(x)[mask_np > 0], np.asarray(y_arr)[mask_np > 0], family
    )

    # Initial random effects (use identity covariance as approximation)
    eta_fixed = warm[0] + warm[1] * np.asarray(x)
    if family == "bernoulli":
        mu = 1.0 / (1.0 + np.exp(-eta_fixed))
        residuals = np.asarray(y_arr) - mu
    elif family == "poisson":
        mu = np.exp(eta_fixed)
        residuals = np.asarray(y_arr) - mu
    else:
        residuals = jnp.zeros_like(x)
    u_init = 0.1 * residuals  # Simple approximation (no phylogeny)
    gamma_init = (
        jnp.zeros((n_cov,), dtype=jnp.float64)
        if cov_used is not None
        else jnp.array([], dtype=jnp.float64)
    )

    # Parameter vector: [alpha, beta, gamma..., log_sigma, log_branch_scalars..., u]
    init_params = jnp.concatenate(
        [
            jnp.asarray(warm[0:1]),
            jnp.asarray(warm[1:2]),
            gamma_init,
            jnp.array([-1.0]),  # log_sigma
            log_branch_scalars_init,  # Branch scalars
            jnp.asarray(u_init, dtype=jnp.float64),  # Random effects
        ]
    )
    elastic_dim = int(init_params.shape[0])
    if opts.max_pql_dim > 0 and elastic_dim > int(opts.max_pql_dim):
        raise ValueError(
            "Elastic solver parameter dimension "
            f"{elastic_dim} exceeds max_pql_dim={int(opts.max_pql_dim)}. "
            "The elastic path forms dense Hessians over fixed effects, branch "
            "scalars, and random effects; raise max_pql_dim explicitly for "
            "small pilot runs."
        )

    ridge_lambda_cov = float(opts.ridge_lambda)
    focal_lambda_base = float(
        opts.focal_ridge_lambda
        if family == "bernoulli"
        else (opts.focal_ridge_lambda_poisson or opts.ridge_lambda)
    )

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
        n_par = params.shape[0]
        n_cov_l = int(covariates_local.shape[1]) if covariates_local is not None else 0
        n_branch_l = elastic_kernel_local.n_branches

        # Unpack parameters
        alpha = params[0]
        beta = params[1]
        gamma = params[2 : 2 + n_cov_l] if n_cov_l > 0 else jnp.array([])
        log_sigma = params[2 + n_cov_l]
        log_branch_scalars = params[2 + n_cov_l + 1 : 2 + n_cov_l + 1 + n_branch_l]
        u_raw = params[2 + n_cov_l + 1 + n_branch_l :]

        # Compute elastic covariance
        P_elastic = elastic_kernel_local.compute_covariance(log_branch_scalars)
        L_elastic = jnp.linalg.cholesky(P_elastic + 1e-6 * jnp.eye(P_elastic.shape[0]))

        # Rest of loss is same as standard PQL
        sigma = jnp.exp(log_sigma)
        if clamp_small_sigma_local:
            sigma = jnp.maximum(sigma, 0.01)

        u = sigma * (L_elastic @ u_raw)

        # Compute fixed effects (without u)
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

        # Prior on random effects (Gaussian with precision from elastic covariance)
        prior_u = -0.5 * jnp.sum(u_raw**2)

        # Prior on branch scalars (L2 penalty)
        prior_branch = -elastic_kernel_local.branch_penalty(
            log_branch_scalars, weight=branch_penalty_weight_local
        )

        # Fixed effect priors (ridge)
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
            L_phylo=None,  # Computed from elastic kernel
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

    # Run solver (no PQL iterations for elastic mode yet)
    loss_fn = _build_loss_elastic(y_arr, weights_used, family)
    params, res, loss_fn_final, loss_fn_final_jit = _run_solver_elastic(
        init_params, loss_fn
    )

    best = params
    success = bool(getattr(res, "success", False))
    best_np = np.asarray(best, dtype=np.float64)

    # Extract branch scalars
    log_branch_scalars_final = best_np[
        2 + n_cov_used + 1 : 2 + n_cov_used + 1 + n_branches
    ]
    branch_stretch_factors = np.exp(log_branch_scalars_final)
    branch_penalty_val = float(
        elastic_kernel.branch_penalty(log_branch_scalars_final, branch_penalty_weight)
    )
    branch_summary = elastic_kernel.summarize_stretching(log_branch_scalars_final)

    # Extract other parameters (same as standard solver)
    grad_best = jax.grad(loss_fn_final)(best)
    log_sigma_idx = 2 + n_cov_used
    max_grad_fixed = float(jnp.max(jnp.abs(grad_best[: log_sigma_idx + 1])))
    max_grad = max_grad_fixed
    converged = bool(success or (max_grad_fixed < opts.grad_tol))

    # Hessian for variance estimation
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

    # Create result object
    return ElasticSolverResult(
        # Standard solver fields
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
        # Elastic-specific fields
        branch_scalars=log_branch_scalars_final.tolist(),
        branch_stretch_factors=branch_stretch_factors.tolist(),
        branch_penalty=branch_penalty_val,
        branch_summary=branch_summary,
    )


@dataclass
class ElasticSolverResult(SolverResult):
    """Result from elastic solver with additional branch information."""

    branch_scalars: list[float]
    """Learned branch scalars (log scale)."""

    branch_stretch_factors: list[float]
    """Multiplicative stretch factors (exp of scalars)."""

    branch_penalty: float
    """Value of branch penalty term."""

    branch_summary: dict
    """Summary statistics about stretching."""
