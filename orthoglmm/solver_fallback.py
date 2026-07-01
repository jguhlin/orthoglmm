"""Non-phylogenetic fallback and warm-start helpers for the solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402
from jax.scipy import stats as jstats  # noqa: E402

from orthoglmm.solver_output import failed_solver_result_fields  # noqa: E402
from orthoglmm.solver_utils import (  # noqa: E402
    _optional_covariate_matrix,
    finite_input_diagnostics,
)

Array = jax.Array
Family = Literal["bernoulli", "poisson", "gaussian"]

try:
    from sklearn.linear_model import LogisticRegression, PoissonRegressor
except ImportError:
    LogisticRegression = None
    PoissonRegressor = None


class FallbackInputs(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    covariates: Optional[np.ndarray]
    sample_weight: Optional[np.ndarray]
    diag: dict


@dataclass(frozen=True)
class RidgeFallbackRequest:
    x_pheno: np.ndarray
    y: np.ndarray
    family: Family = "bernoulli"
    ridge_lambda: float = 0.25
    covariates: Optional[np.ndarray] = None
    sample_weight: Optional[np.ndarray] = None


class _FallbackArrays(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    covariates: Optional[np.ndarray]
    sample_weight: Optional[np.ndarray]


def _warm_start(x_np: np.ndarray, y_np: np.ndarray, family: Family) -> np.ndarray:
    """Cheap GLM warm-start for the focal intercept/slope."""

    x = np.asarray(x_np, dtype=np.float64).reshape(-1)
    y = np.asarray(y_np, dtype=np.float64).reshape(-1)
    if x.size == 0 or x.shape[0] != y.shape[0]:
        return np.zeros(2, dtype=np.float64)
    X = np.column_stack([np.ones_like(x), x])

    if family == "bernoulli":
        return _bernoulli_warm_start(X, y)

    if family == "poisson":
        return _poisson_warm_start(X, y)

    if family == "gaussian":
        return _gaussian_warm_start(X, y)

    return np.zeros(2, dtype=np.float64)


def _bernoulli_warm_start(X: np.ndarray, y: np.ndarray) -> np.ndarray:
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
        beta_new = _solve_irls_step(X, w, z, ridge)
        if beta_new is None:
            break
        if np.max(np.abs(beta_new - beta)) < 1e-5:
            beta = beta_new
            break
        beta = beta_new
    return np.clip(beta, -10.0, 10.0).astype(np.float64)


def _poisson_warm_start(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    y_clip = np.clip(y, 0.0, None)
    beta = np.array([np.log(np.mean(y_clip) + 1e-3), 0.0], dtype=np.float64)
    ridge = np.diag([0.0, 0.25])
    for _ in range(8):
        eta = np.clip(X @ beta, -20.0, 20.0)
        mu = np.exp(eta)
        w = np.clip(mu, 1e-4, 1e6)
        z = eta + (y_clip - mu) / w
        beta_new = _solve_irls_step(X, w, z, ridge)
        if beta_new is None:
            break
        if np.max(np.abs(beta_new - beta)) < 1e-5:
            beta = beta_new
            break
        beta = beta_new
    return np.clip(beta, -10.0, 10.0).astype(np.float64)


def _solve_irls_step(
    X: np.ndarray, weights: np.ndarray, z: np.ndarray, ridge: np.ndarray
) -> np.ndarray | None:
    H = X.T @ (weights[:, None] * X) + ridge
    b = X.T @ (weights * z)
    try:
        return np.linalg.solve(H, b)
    except np.linalg.LinAlgError:
        return None


def _gaussian_warm_start(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return np.asarray(beta, dtype=np.float64)
    except np.linalg.LinAlgError:
        return np.zeros(2, dtype=np.float64)


def _failed_fallback_result(
    error: str,
    *,
    method: str = "fallback_ridge",
    input_diag: dict,
) -> dict:
    return failed_solver_result_fields(
        error=error,
        method=method,
        sigma_phylo=0.0,
        diagnostics=input_diag,
    )


def _finite_fallback_inputs(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    covariates: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
) -> FallbackInputs:
    n_input = int(x_arr.shape[0])
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    cov_np = _optional_covariate_matrix(covariates, n_input)
    sw = _normalize_fallback_weights(sample_weight, n_input)
    if cov_np is not None:
        mask &= np.all(np.isfinite(cov_np), axis=1)
    if sw is not None:
        mask &= np.isfinite(sw)

    return _filtered_fallback_inputs(_FallbackArrays(x_arr, y_arr, cov_np, sw), mask)


def _normalize_fallback_weights(
    sample_weight: Optional[np.ndarray], n_input: int
) -> Optional[np.ndarray]:
    if sample_weight is None:
        return None
    sw = np.asarray(sample_weight, dtype=float).reshape(-1)
    if sw.shape[0] != n_input:
        raise ValueError(
            f"sample_weight length {sw.shape[0]} does not match n={n_input}"
        )
    return sw


def _filtered_fallback_inputs(
    arrays: _FallbackArrays,
    mask: np.ndarray,
) -> FallbackInputs:
    diag = finite_input_diagnostics(int(arrays.x.shape[0]), mask)
    if np.all(mask):
        return FallbackInputs(
            arrays.x, arrays.y, arrays.covariates, arrays.sample_weight, diag
        )
    return FallbackInputs(
        arrays.x[mask],
        arrays.y[mask],
        None if arrays.covariates is None else arrays.covariates[mask],
        None if arrays.sample_weight is None else arrays.sample_weight[mask],
        diag,
    )


def _fallback_feature_matrix(
    x_arr: np.ndarray, cov_np: Optional[np.ndarray]
) -> np.ndarray:
    feature_cols = [x_arr.reshape(-1, 1)]
    if cov_np is not None:
        feature_cols.append(cov_np)
    return np.hstack(feature_cols)


def _ridge_design(X_feat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_design = np.column_stack([np.ones(X_feat.shape[0]), X_feat])
    focal_and_covariate_penalty = np.ones(X_feat.shape[1], dtype=float)
    return X_design, np.concatenate([[0.0], focal_and_covariate_penalty])


def _weighted_ridge_hessian(
    X_design: np.ndarray,
    weights: np.ndarray,
    penalty_mask: np.ndarray,
    ridge_lambda: float,
) -> np.ndarray:
    penalty_diag = ridge_lambda * penalty_mask
    return X_design.T @ (weights[:, None] * X_design) + np.diag(penalty_diag)


def _ridge_se_from_weights(
    X_feat: np.ndarray,
    weights: np.ndarray,
    ridge_lambda: float,
) -> float:
    X_design, penalty_mask = _ridge_design(X_feat)
    H = _weighted_ridge_hessian(X_design, weights, penalty_mask, ridge_lambda)
    try:
        cov = np.linalg.inv(H)
        return float(np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        return float("nan")


def _solve_gaussian_ridge(
    X_feat: np.ndarray,
    y_arr: np.ndarray,
    sample_weight: Optional[np.ndarray],
    ridge_lambda: float,
) -> tuple[float, float]:
    X_design, penalty_mask = _ridge_design(X_feat)
    weights = (
        np.ones(y_arr.shape[0], dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    H = _weighted_ridge_hessian(X_design, weights, penalty_mask, ridge_lambda)
    coef = np.linalg.solve(H, X_design.T @ (weights * y_arr))
    resid = y_arr - X_design @ coef
    dof = max(len(y_arr) - X_design.shape[1], 1)
    sigma2 = float(np.sum(weights * resid**2) / dof)
    cov = np.linalg.inv(H)
    se = float(np.sqrt(max(sigma2 * cov[1, 1], 1e-12)))
    return float(coef[1]), se


def _wald_z_and_p(beta: float, se: float) -> tuple[float, float]:
    if np.isfinite(se) and se > 0:
        z = beta / se
        return z, float(2.0 * jstats.norm.sf(abs(z)))
    return float("nan"), float("nan")


def _successful_fallback_result(
    beta: float,
    se: float,
    n_iter: int,
    input_diag: dict,
) -> dict:
    z, p = _wald_z_and_p(beta, se)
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
        **input_diag,
    }


FallbackSolve = tuple[float, float, int] | dict


def solve_ridge_fallback(
    x_pheno: np.ndarray | RidgeFallbackRequest,
    y: np.ndarray | None = None,
    **options,
) -> dict:
    """Simple ridge GLM fallback without phylogeny."""

    if isinstance(x_pheno, RidgeFallbackRequest):
        if y is not None or options:
            raise TypeError("RidgeFallbackRequest cannot be combined with arguments")
        return _solve_ridge_fallback_request(x_pheno)
    if y is None:
        raise TypeError("missing required argument: y")
    request = RidgeFallbackRequest(
        x_pheno=x_pheno,
        y=y,
        family=options.pop("family", "bernoulli"),
        ridge_lambda=options.pop("ridge_lambda", 0.25),
        covariates=options.pop("covariates", None),
        sample_weight=options.pop("sample_weight", None),
    )
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"unexpected keyword argument(s): {names}")
    return _solve_ridge_fallback_request(request)


def _solve_ridge_fallback_request(request: RidgeFallbackRequest) -> dict:
    x_arr = np.asarray(request.x_pheno, dtype=float).reshape(-1)
    y_arr = np.asarray(request.y, dtype=float).reshape(-1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"x_pheno length {x_arr.shape[0]} != y length {y_arr.shape[0]}"
        )
    inputs = _finite_fallback_inputs(
        x_arr, y_arr, request.covariates, request.sample_weight
    )
    if inputs.x.size < 3:
        return _failed_fallback_result(
            "fewer than three finite observations after filtering",
            input_diag=inputs.diag,
        )

    X_feat = _fallback_feature_matrix(inputs.x, inputs.covariates)
    solved = _solve_fallback_coefficients(
        request.family, X_feat, inputs, request.ridge_lambda
    )
    if isinstance(solved, dict):
        return solved
    beta, se, n_iter = solved
    return _successful_fallback_result(beta, se, n_iter, inputs.diag)


def _solve_fallback_coefficients(
    family: Family,
    X_feat: np.ndarray,
    inputs: FallbackInputs,
    ridge_lambda: float,
) -> FallbackSolve:
    if family == "bernoulli":
        return _solve_bernoulli_fallback(X_feat, inputs, ridge_lambda)
    if family == "poisson":
        return _solve_poisson_fallback(X_feat, inputs, ridge_lambda)
    if family == "gaussian":
        beta, se = _solve_gaussian_ridge(
            X_feat, inputs.y, inputs.sample_weight, ridge_lambda
        )
        return beta, se, 0
    return {"error": f"Unsupported family {family}", "method": "fallback_ridge"}


def _solve_bernoulli_fallback(
    X_feat: np.ndarray,
    inputs: FallbackInputs,
    ridge_lambda: float,
) -> FallbackSolve:
    if LogisticRegression is None:
        return {"error": "sklearn not installed", "method": "fallback_ridge"}
    vals = np.unique(inputs.y[np.isfinite(inputs.y)])
    if vals.size < 2:
        return _failed_fallback_result(
            "bernoulli response has fewer than two classes after filtering",
            input_diag=inputs.diag,
        )
    C_val = 1.0 / max(ridge_lambda, 1e-4)
    model = LogisticRegression(
        fit_intercept=True, C=C_val, solver="lbfgs", max_iter=500
    )
    model.fit(X_feat, inputs.y, sample_weight=inputs.sample_weight)
    beta = float(model.coef_[0][0])
    work_w = model.predict_proba(X_feat)[:, 1]
    work_w = work_w * (1 - work_w) + 1e-8
    work_w = _apply_optional_weights(work_w, inputs.sample_weight)
    se = _ridge_se_from_weights(X_feat, work_w, ridge_lambda)
    n_iter = int(np.atleast_1d(getattr(model, "n_iter_", [0]))[0])
    return beta, se, n_iter


def _solve_poisson_fallback(
    X_feat: np.ndarray,
    inputs: FallbackInputs,
    ridge_lambda: float,
) -> FallbackSolve:
    if PoissonRegressor is None:
        return {"error": "sklearn not installed", "method": "fallback_ridge"}
    model = PoissonRegressor(alpha=ridge_lambda, fit_intercept=True, max_iter=500)
    model.fit(X_feat, inputs.y, sample_weight=inputs.sample_weight)
    beta = float(model.coef_[0])
    work_w = _apply_optional_weights(model.predict(X_feat) + 1e-8, inputs.sample_weight)
    se = _ridge_se_from_weights(X_feat, work_w, ridge_lambda)
    n_iter = int(getattr(model, "n_iter_", 0))
    return beta, se, n_iter


def _apply_optional_weights(
    work_w: np.ndarray, sample_weight: Optional[np.ndarray]
) -> np.ndarray:
    if sample_weight is None:
        return work_w
    return work_w * sample_weight


def _ridge_logistic_beta_se(
    x: Array, y: Array, ridge_lambda: float
) -> tuple[Array, Array]:
    """IRLS for ridge logistic regression (intercept + single covariate)."""

    X = jnp.stack([jnp.ones_like(x), x], axis=1)
    penalty = jnp.diag(jnp.array([0.0, float(ridge_lambda)], dtype=jnp.float64))

    def irls_step(beta):
        eta = X @ beta
        p = jax.nn.sigmoid(eta)
        W = p * (1.0 - p)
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
