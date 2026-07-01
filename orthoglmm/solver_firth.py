"""Firth-style fixed-effect refits for separated Bernoulli solver cases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402
from jax import jit  # noqa: E402

Array = jax.Array
_NUMERICAL_LINEAR_ALGEBRA_ERRORS = (
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
    ValueError,
)


@dataclass(frozen=True)
class FirthDynamicSolveRequest:
    X: Array
    y: Array
    offset: Array
    weights: Array
    ridge_lambda: float
    beta_init: Array
    max_iter: int
    tol: float
    jitter: float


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


def _build_firth_design_padded(
    x: Array, covariates: Optional[Array]
) -> tuple[np.ndarray, int]:
    cols: list[np.ndarray] = [
        np.ones(len(x), dtype=np.float64),
        np.asarray(x, dtype=np.float64),
    ]
    n_cov = 0
    if covariates is not None:
        cov_np = np.asarray(covariates, dtype=np.float64)
        if cov_np.ndim == 1:
            cov_np = cov_np.reshape(-1, 1)
        n_cov = int(cov_np.shape[1])
        for j in range(n_cov):
            cols.append(cov_np[:, j])
    return np.column_stack(cols), n_cov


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
        except _NUMERICAL_LINEAR_ALGEBRA_ERRORS:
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
    except _NUMERICAL_LINEAR_ALGEBRA_ERRORS:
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
    request: FirthDynamicSolveRequest,
) -> tuple[np.ndarray, Optional[np.ndarray], bool, float, float, int]:
    beta = jnp.asarray(request.beta_init, dtype=jnp.float64)
    success = False
    grad_norm = float("inf")
    jitter = float(request.jitter)
    ridge_lambda = float(request.ridge_lambda)
    loss_val = float(
        _firth_loss_dynamic(
            beta,
            request.X,
            request.y,
            request.offset,
            request.weights,
            ridge_lambda,
        )
    )
    it = 0
    for it in range(int(request.max_iter)):
        try:
            beta_new, step_norm, grad_abs_max, loss_new = _firth_newton_step_dynamic(
                beta,
                request.X,
                request.y,
                request.offset,
                request.weights,
                ridge_lambda,
                float(jitter),
            )
        except _NUMERICAL_LINEAR_ALGEBRA_ERRORS:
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
        if step_norm_f < float(request.tol):
            success = True
            break
    cov = None
    cov_ok = False
    try:
        cov = _firth_cov_dynamic(
            beta,
            request.X,
            request.y,
            request.offset,
            request.weights,
            ridge_lambda,
            float(jitter),
        )
        cov_np = np.asarray(cov)
        cov_ok = bool(np.all(np.isfinite(cov_np)))
    except _NUMERICAL_LINEAR_ALGEBRA_ERRORS:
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
    opts: Any,
) -> Optional[dict]:
    if bool(np.all(mask <= 0)):
        return None

    use_padded = bool(getattr(opts, "firth_padded_design", True))
    X, _ = (
        _build_firth_design_padded(x, covariates)
        if use_padded
        else _build_firth_design(x, covariates, mask)
    )
    if X.size == 0:
        return None

    mask_np = np.asarray(mask) > 0
    if use_padded:
        y_vec = np.asarray(y, dtype=np.float64)
        offset_vec = np.asarray(offset, dtype=np.float64)
        weights_vec = np.asarray(weights, dtype=np.float64)
        weights_vec = np.where(mask_np, np.clip(weights_vec, 1e-6, None), 0.0)
        X = np.asarray(X, dtype=np.float64).copy()
        X[~mask_np, :] = 0.0
    else:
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
        FirthDynamicSolveRequest(
            X=X_j,
            y=y_j,
            offset=offset_j,
            weights=weights_j,
            ridge_lambda=firth_ridge,
            beta_init=beta0,
            max_iter=int(opts.firth_max_iter),
            tol=float(opts.firth_tol),
            jitter=float(opts.hessian_jitter),
        )
    )
    return {
        "beta": beta,
        "cov": cov,
        "success": success,
        "grad_norm": grad_norm,
        "loss": loss_val,
        "n_iter": n_iter,
    }
