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

from orthoglmm.solver_inference import wald_stats  # noqa: E402
from orthoglmm.solver_utils import NUMERICAL_LINEAR_ALGEBRA_ERRORS  # noqa: E402

Array = jax.Array

_FIRTH_REFIT_ERRORS = (
    ArithmeticError,
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
    TypeError,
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


@dataclass
class FirthCorrection:
    alpha: float
    beta: float
    se: float
    z: float
    wald_p: float
    max_grad: float
    status: str | None


@dataclass(frozen=True)
class FirthRefitStats:
    alpha_hat: float
    beta_hat: float
    se_beta: float
    z_beta: float
    wald_p: float
    hessian_ok: bool
    max_grad: float


@dataclass(frozen=True)
class FirthRefitData:
    x: Any
    y: Any
    mask: Any
    warm: Any
    best_np: np.ndarray
    n_cov: int
    covariates: Any
    offset: Any
    weights: Any


@dataclass(frozen=True)
class FirthRefitRequest:
    family: str
    opts: Any
    stats: FirthRefitStats
    data: FirthRefitData


@dataclass(frozen=True)
class FirthRefitDecision:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    beta_hat: float
    se_beta: float
    z_beta: float
    hessian_ok: bool
    max_grad: float
    grad_tol: float


@dataclass(frozen=True)
class FirthRunRequest:
    x: Array
    y: Array
    covariates: Optional[Array]
    offset: Array
    weights: Array
    mask: Array
    beta_init: np.ndarray
    opts: Any


@dataclass(frozen=True)
class _FirthRefitPlan:
    run: bool
    status: str | None = None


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
        beta, jitter, grad_norm, loss_val, step_converged = (
            _firth_dynamic_iteration(
                request=request,
                beta=beta,
                jitter=jitter,
                ridge_lambda=ridge_lambda,
            )
        )
        if step_converged:
            success = True
            break
    cov = _firth_dynamic_covariance(request, beta, ridge_lambda, jitter)
    return (
        np.asarray(beta),
        cov,
        success,
        grad_norm,
        loss_val,
        it + 1,
    )


def _firth_dynamic_iteration(
    *,
    request: FirthDynamicSolveRequest,
    beta: Array,
    jitter: float,
    ridge_lambda: float,
) -> tuple[Array, float, float, float, bool]:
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
    except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        return beta, jitter * 10.0, float("inf"), float("nan"), False
    step_norm_f = float(step_norm)
    grad_norm = float(grad_abs_max)
    loss_val = float(loss_new)
    if not (
        np.isfinite(step_norm_f)
        and np.isfinite(grad_norm)
        and np.isfinite(loss_val)
    ):
        return beta, jitter * 10.0, grad_norm, loss_val, False
    return beta_new, jitter, grad_norm, loss_val, step_norm_f < float(request.tol)


def _firth_dynamic_covariance(
    request: FirthDynamicSolveRequest,
    beta: Array,
    ridge_lambda: float,
    jitter: float,
) -> Optional[np.ndarray]:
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
        return cov_np if bool(np.all(np.isfinite(cov_np))) else None
    except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        return None


def _run_firth_refit(request: FirthRunRequest) -> Optional[dict]:
    x = request.x
    y = request.y
    covariates = request.covariates
    offset = request.offset
    weights = request.weights
    mask = request.mask
    beta_init = request.beta_init
    opts = request.opts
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


def _binary_like(values: np.ndarray) -> bool:
    vals = np.unique(np.asarray(values, dtype=float)[np.isfinite(values)])
    return bool(vals.size <= 2 and np.all(np.isin(vals, [0.0, 1.0])))


def needs_firth_refit(decision: FirthRefitDecision) -> bool:
    x_valid, y_valid = _valid_firth_xy(
        x=decision.x, y=decision.y, mask=decision.mask
    )
    return bool(
        y_valid.size >= 3
        and (
            _has_sparse_binary_class(y_valid)
            or _has_unstable_firth_inputs(
                decision,
            )
            or _has_binary_separation_cell(x_valid, y_valid)
        )
    )


def _valid_firth_xy(
    *, x: np.ndarray, y: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mask_bool = np.asarray(mask) > 0
    y_valid = np.asarray(y, dtype=float)[mask_bool]
    x_valid = np.asarray(x, dtype=float)[mask_bool]
    finite = np.isfinite(y_valid) & np.isfinite(x_valid)
    return x_valid[finite], y_valid[finite]


def _has_sparse_binary_class(y_valid: np.ndarray) -> bool:
    class_counts = [int(np.sum(y_valid == cls)) for cls in (0.0, 1.0)]
    return min(class_counts) <= 2


def _has_unstable_firth_inputs(decision: FirthRefitDecision) -> bool:
    finite_stats = (
        np.isfinite(decision.beta_hat)
        and np.isfinite(decision.se_beta)
        and np.isfinite(decision.z_beta)
    )
    high_gradient = (
        np.isfinite(decision.max_grad)
        and decision.max_grad > 10.0 * float(decision.grad_tol)
    )
    return bool(
        (not finite_stats)
        or (not decision.hessian_ok)
        or decision.se_beta <= 0
        or abs(decision.beta_hat) >= 5.0
        or high_gradient
    )


def _has_binary_separation_cell(x_valid: np.ndarray, y_valid: np.ndarray) -> bool:
    if not _binary_like(x_valid):
        return False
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
    return bool(np.any(cells == 0))


def apply_firth_refit(request: FirthRefitRequest) -> FirthCorrection:
    plan = _firth_refit_plan(request)
    if not plan.run:
        return _existing_firth_correction(request.stats, plan.status)
    return _attempt_firth_refit(request)


def _firth_refit_plan(request: FirthRefitRequest) -> _FirthRefitPlan:
    firth_policy = _firth_policy(request.family, request.opts)

    should_firth = firth_policy == "always"
    if firth_policy == "auto" and request.family == "bernoulli":
        should_firth = _auto_firth_refit_needed(request)
        if not should_firth:
            return _FirthRefitPlan(False, "firth_skipped_auto")
    return _FirthRefitPlan(bool(should_firth and request.family == "bernoulli"))


def _attempt_firth_refit(request: FirthRefitRequest) -> FirthCorrection:
    status = None
    try:
        data = request.data
        offset_total = np.asarray(data.offset, dtype=np.float64)
        firth_res = _run_firth_initializations(
            _firth_seed_candidates(
                warm=data.warm, best_np=data.best_np, n_cov=data.n_cov
            ),
            request=request,
            offset=offset_total,
        )
        accepted = _accepted_firth_correction(firth_res, request.stats)
        if accepted is not None:
            return accepted
        if firth_res is not None:
            status = "firth_failed"
    except _FIRTH_REFIT_ERRORS:
        status = "firth_error"
    return _existing_firth_correction(request.stats, status)


def _existing_firth_correction(
    stats: FirthRefitStats, status: str | None
) -> FirthCorrection:
    return FirthCorrection(
        stats.alpha_hat,
        stats.beta_hat,
        stats.se_beta,
        stats.z_beta,
        stats.wald_p,
        stats.max_grad,
        status,
    )


def _firth_policy(family: str, opts) -> str:
    firth_policy = str(getattr(opts, "firth_policy", "always") or "always").lower()
    if not bool(getattr(opts, "use_firth", True)):
        firth_policy = "never"
    if family == "bernoulli" and firth_policy not in {"always", "auto", "never"}:
        raise ValueError(f"Unsupported firth_policy: {firth_policy}")
    return firth_policy


def _auto_firth_refit_needed(request: FirthRefitRequest) -> bool:
    stats = request.stats
    return needs_firth_refit(
        FirthRefitDecision(
            x=np.asarray(request.data.x, dtype=float),
            y=np.asarray(request.data.y, dtype=float),
            mask=np.asarray(request.data.mask, dtype=float),
            beta_hat=stats.beta_hat,
            se_beta=stats.se_beta,
            z_beta=stats.z_beta,
            hessian_ok=stats.hessian_ok,
            max_grad=stats.max_grad,
            grad_tol=float(request.opts.grad_tol),
        )
    )


def _firth_seed_candidates(*, warm, best_np: np.ndarray, n_cov: int) -> list[np.ndarray]:
    cov_zero = np.zeros(n_cov, dtype=np.float64)
    warm_seed = np.concatenate([np.asarray(warm[0:2], dtype=np.float64), cov_zero])
    best_seed = np.asarray(best_np[: 2 + n_cov], dtype=np.float64)
    best_seed = np.clip(np.nan_to_num(best_seed, nan=0.0), -10.0, 10.0)
    return [best_seed, warm_seed, np.zeros_like(best_seed)]


def _accepted_firth_correction(
    firth_res, stats: FirthRefitStats
) -> FirthCorrection | None:
    if not (firth_res and firth_res.get("success") and firth_res.get("cov") is not None):
        return None
    alpha_hat, beta_hat, se_beta, z_beta, wald_p, status = _accept_firth_result(
        firth_res, stats
    )
    max_grad = max(stats.max_grad, float(firth_res.get("grad_norm", 0.0)))
    return FirthCorrection(
        alpha_hat, beta_hat, se_beta, z_beta, wald_p, max_grad, status
    )


def _run_firth_initializations(
    beta_seeds: list[np.ndarray],
    *,
    request: FirthRefitRequest,
    offset: np.ndarray,
):
    data = request.data
    firth_res = None
    for beta_seed in beta_seeds:
        firth_try = _run_firth_refit(
            FirthRunRequest(
                x=data.x,
                y=data.y,
                covariates=data.covariates,
                offset=offset,
                weights=data.weights,
                mask=data.mask,
                beta_init=beta_seed,
                opts=request.opts,
            )
        )
        firth_res = firth_try
        if firth_try and firth_try.get("success") and firth_try.get("cov") is not None:
            break
    return firth_res


def _accept_firth_result(
    firth_res, stats: FirthRefitStats
) -> tuple[float, float, float, float, float, str]:
    firth_beta = firth_res["beta"]
    firth_cov = firth_res["cov"]
    firth_beta_abs = (
        abs(float(firth_beta[1])) if firth_beta.shape[0] > 1 else float("inf")
    )
    if not (
        np.isfinite(firth_beta_abs)
        and firth_beta_abs <= abs(stats.beta_hat) + 1e-9
    ):
        return (
            stats.alpha_hat,
            stats.beta_hat,
            stats.se_beta,
            stats.z_beta,
            stats.wald_p,
            "firth_refit_guarded",
        )

    alpha_hat = float(firth_beta[0])
    beta_hat = float(firth_beta[1])
    cov_beta = float(firth_cov[1, 1]) if firth_cov.shape[0] > 1 else float("nan")
    if np.isfinite(cov_beta) and cov_beta > 0:
        se_beta = float(np.sqrt(cov_beta))
    else:
        se_beta = stats.se_beta
    z_beta, wald_p = wald_stats(beta_hat, se_beta)
    return alpha_hat, beta_hat, se_beta, z_beta, wald_p, "firth_refit"
