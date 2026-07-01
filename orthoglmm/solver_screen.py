"""Fast matrix-free screening statistics for large OrthoGLMM scans."""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np

from orthoglmm.solver_utils import _array_content_cache_key


@dataclass(frozen=True)
class ReverseScoreContext:
    """Null-model quantities for reverse-regression score tests."""

    trait_family: str
    y: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray
    mu: np.ndarray
    residual: np.ndarray
    working_weight: np.ndarray
    nuisance_info: np.ndarray
    sigma2: float
    ridge_lambda: float


@dataclass(frozen=True)
class ReverseScoreNullInput:
    family: str
    y: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray
    design: np.ndarray
    cache_key: tuple


@dataclass(frozen=True)
class ReverseScoreSampleShape:
    n_input: int
    n_solver: int


@dataclass(frozen=True)
class ReverseScoreInputArrays:
    trait: np.ndarray
    feature: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray

    @property
    def n_input(self) -> int:
        return int(self.trait.shape[0])


@dataclass(frozen=True)
class FilteredReverseScoreInput:
    y: np.ndarray
    z_raw: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray
    sample: ReverseScoreSampleShape


@dataclass(frozen=True)
class BatchReverseScoreInputArrays:
    trait: np.ndarray
    features: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray
    families: Sequence[str | None]

    @property
    def n_features(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_input(self) -> int:
        return int(self.features.shape[1])


@dataclass(frozen=True)
class FilteredBatchReverseScoreInput:
    y: np.ndarray
    z_raw: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray
    sample: ReverseScoreSampleShape


@dataclass(frozen=True)
class StandardizedFeature:
    z: np.ndarray
    reason: str | None = None
    condition: str | None = None


@dataclass(frozen=True)
class BatchInvalidFeatureRequest:
    results: list[dict | None]
    raw_constant: np.ndarray
    weighted_bad: np.ndarray
    families: Sequence[str | None]
    sample: ReverseScoreSampleShape


@dataclass(frozen=True)
class BatchValidResultContext:
    score_context: ReverseScoreContext
    design: np.ndarray
    families: Sequence[str | None]
    sample: ReverseScoreSampleShape


@dataclass(frozen=True)
class BatchValidResultsRequest:
    results: list[dict | None]
    valid_idx: np.ndarray
    z_centered: np.ndarray
    z_sd: np.ndarray
    context: BatchValidResultContext


@dataclass(frozen=True)
class BatchFeatureResultRequest:
    local_index: int
    feature_index: int
    info: np.ndarray
    denom_var: np.ndarray
    score: np.ndarray
    z_adjusted: np.ndarray
    context: BatchValidResultContext


@dataclass(frozen=True)
class ReverseScoreSuccessRequest:
    beta: float
    se: float
    z_score: float
    p_value: float
    spa_p: float
    spa_status: str
    spa_iterations: int
    score_context: ReverseScoreContext
    feature_family: str | None
    sample: ReverseScoreSampleShape


@dataclass(frozen=True)
class ReverseScoreEvaluationRequest:
    ctx: ReverseScoreContext
    z: np.ndarray
    sample: ReverseScoreSampleShape
    feature_family: str | None


_REVERSE_SCORE_CONTEXT_CACHE: dict[tuple, ReverseScoreContext] = {}
_REVERSE_SCORE_NOTE = (
    "reverse-regression tier-1 score screen; "
    "effect is standardized trait~feature score coefficient"
)


def _normal_two_sided_p(z_score: float) -> float:
    if not np.isfinite(z_score):
        return float("nan")
    return float(math.erfc(abs(float(z_score)) / math.sqrt(2.0)))


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def _normal_pdf(x: float) -> float:
    return math.exp(-0.5 * float(x) * float(x)) / math.sqrt(2.0 * math.pi)


def _bernoulli_score_spa(
    score: float,
    coeff: np.ndarray,
    mu: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-10,
) -> tuple[float, str, int]:
    """Two-sided saddlepoint p-value for a Bernoulli score statistic.

    The statistic is U = sum_i coeff_i * (Y_i - mu_i) under the fitted
    nuisance-only Bernoulli model. The implementation returns explicit status
    codes instead of falling back silently to a normal approximation.
    """

    u, a, p, var, status = _prepare_bernoulli_spa_inputs(score, coeff, mu)
    if status is not None:
        return float("nan"), status, 0
    if abs(u) <= tol * math.sqrt(var):
        return 1.0, "ok", 0

    lower_bound, upper_bound = _bernoulli_score_support_bounds(a, p)
    if u <= lower_bound or u >= upper_bound:
        return 0.0, "ok_boundary", 0

    b0 = -a * p
    b1 = a * (1.0 - p)

    def k_terms(t: float) -> tuple[float, float, float]:
        return _bernoulli_spa_k_terms(t, b0, b1, p)

    direction = 1.0 if u > 0.0 else -1.0
    lo, hi, status, iterations = _find_spa_root_bracket(u, direction, k_terms)
    if status is not None:
        return float("nan"), status, iterations

    t, status, iterations = _solve_spa_root(
        u,
        lo=lo,
        hi=hi,
        direction=direction,
        max_iter=max_iter,
        tol=tol,
        k_terms=k_terms,
        iterations=iterations,
    )
    if status is not None:
        return float("nan"), status, iterations

    k, _kp, kpp = k_terms(t)
    return _spa_tail_probability(u, t, k, kpp, var, iterations)


def _prepare_bernoulli_spa_inputs(
    score: float, coeff: np.ndarray, mu: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, float, str | None]:
    u = float(score)
    a = np.asarray(coeff, dtype=np.float64).reshape(-1)
    p = np.asarray(mu, dtype=np.float64).reshape(-1)
    mask = np.isfinite(a) & np.isfinite(p) & (p > 0.0) & (p < 1.0)
    a = a[mask]
    p = np.clip(p[mask], 1e-12, 1.0 - 1e-12)
    if a.size < 3:
        return u, a, p, float("nan"), "insufficient_observations"
    if not np.isfinite(u):
        return u, a, p, float("nan"), "nonfinite_score"
    var = float(np.sum((a * a) * p * (1.0 - p)))
    if not np.isfinite(var) or var <= 0.0:
        return u, a, p, var, "insufficient_variance"
    return u, a, p, var, None


def _bernoulli_score_support_bounds(
    a: np.ndarray, p: np.ndarray
) -> tuple[float, float]:
    lower = float(np.sum(np.minimum(a * (0.0 - p), a * (1.0 - p))))
    upper = float(np.sum(np.maximum(a * (0.0 - p), a * (1.0 - p))))
    return lower, upper


def _bernoulli_spa_k_terms(
    t: float, b0: np.ndarray, b1: np.ndarray, p: np.ndarray
) -> tuple[float, float, float]:
    x0 = t * b0
    x1 = t * b1
    m = np.maximum(x0, x1)
    e0 = (1.0 - p) * np.exp(x0 - m)
    e1 = p * np.exp(x1 - m)
    denom = e0 + e1
    prob1_t = e1 / denom
    mean = b0 * (1.0 - prob1_t) + b1 * prob1_t
    var_t = ((b0 - mean) ** 2) * (1.0 - prob1_t) + ((b1 - mean) ** 2) * prob1_t
    k = float(np.sum(m + np.log(denom)))
    kp = float(np.sum(mean))
    kpp = float(np.sum(var_t))
    return k, kp, kpp


def _find_spa_root_bracket(
    u: float, direction: float, k_terms
) -> tuple[float, float, str | None, int]:
    lo = 0.0
    hi = direction
    iterations = 0
    for _ in range(80):
        _k_hi, kp_hi, _kpp_hi = k_terms(hi)
        if _spa_bracket_contains_score(direction, kp_hi, u):
            break
        lo = hi
        hi *= 2.0
        iterations += 1
        if abs(hi) > 1e6:
            return lo, hi, "saddlepoint_no_root", iterations
    else:
        return lo, hi, "saddlepoint_no_root", iterations
    return lo, hi, None, iterations


def _spa_bracket_contains_score(
    direction: float, derivative: float, score: float
) -> bool:
    if direction > 0.0:
        return derivative >= score
    return derivative <= score


def _outside_spa_bracket(value: float, lo: float, hi: float) -> bool:
    return not np.isfinite(value) or not (min(lo, hi) < value < max(lo, hi))


def _spa_root_moves_lower_bound(
    direction: float, derivative: float, score: float
) -> bool:
    if direction > 0.0:
        return derivative < score
    return derivative > score


def _solve_spa_root(
    u: float,
    *,
    lo: float,
    hi: float,
    direction: float,
    max_iter: int,
    tol: float,
    k_terms,
    iterations: int,
) -> tuple[float, str | None, int]:
    t = 0.5 * (lo + hi)
    for _ in range(max_iter):
        _k, kp, kpp = k_terms(t)
        diff = kp - u
        if abs(diff) <= tol * max(1.0, abs(u)):
            break
        if not np.isfinite(kpp) or kpp <= 0.0:
            return t, "saddlepoint_numeric_failure", iterations
        new_t = t - diff / kpp
        if _outside_spa_bracket(new_t, lo, hi):
            new_t = 0.5 * (lo + hi)
        if _spa_root_moves_lower_bound(direction, kp, u):
            lo = t
        else:
            hi = t
        t = new_t
        iterations += 1
    return t, None, iterations


def _spa_tail_probability(
    u: float, t: float, k: float, kpp: float, var: float, iterations: int
) -> tuple[float, str, int]:
    radicand = 2.0 * (t * u - k)
    if not np.isfinite(radicand) or radicand < 0.0 or kpp <= 0.0:
        return float("nan"), "saddlepoint_numeric_failure", iterations
    w = math.copysign(math.sqrt(max(radicand, 0.0)), t)
    v = t * math.sqrt(kpp)
    if abs(w) < 1e-8 or abs(v) < 1e-8:
        p_norm = _normal_two_sided_p(u / math.sqrt(var))
        return p_norm, "normal_fallback_near_mean", iterations

    cdf = _normal_cdf(w) + _normal_pdf(w) * (1.0 / w - 1.0 / v)
    cdf = min(max(cdf, 0.0), 1.0)
    one_sided = 1.0 - cdf if u > 0.0 else cdf
    p_two = min(1.0, max(0.0, 2.0 * min(one_sided, 1.0 - one_sided)))
    return float(p_two), "ok", iterations


def _as_2d_covariates(covariates: np.ndarray | None, n: int) -> np.ndarray:
    if covariates is None:
        return np.empty((n, 0), dtype=np.float64)
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.shape[0] != n:
        raise ValueError(f"covariates shape {cov.shape} incompatible with n={n}")
    return cov


def _trait_family_auto(trait: np.ndarray) -> str:
    finite = np.asarray(trait, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    vals = np.unique(finite)
    if vals.size == 2 and np.all(np.isin(vals, [0.0, 1.0])):
        return "bernoulli"
    return "gaussian"


def _reverse_score_null_input(
    trait: np.ndarray,
    covariates: np.ndarray | None,
    sample_weight: np.ndarray | None,
    ridge_lambda: float,
    trait_family: str,
) -> ReverseScoreNullInput:
    y_input = np.asarray(trait, dtype=np.float64).reshape(-1)
    n_input = y_input.shape[0]
    cov_input = _as_2d_covariates(covariates, n_input)
    weights_input = (
        np.ones(n_input, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    )
    if weights_input.shape[0] != n_input:
        raise ValueError(
            f"sample_weight length {weights_input.shape[0]} != n={n_input}"
        )

    mask = np.isfinite(y_input) & np.isfinite(weights_input)
    if cov_input.size:
        mask &= np.all(np.isfinite(cov_input), axis=1)
    y = y_input[mask]
    cov = cov_input[mask]
    weights = np.clip(weights_input[mask], 1e-12, None)
    if y.size < 3:
        raise ValueError("fewer than three finite observations for reverse score null")

    family = _trait_family_auto(y) if trait_family == "auto" else str(trait_family)
    if family not in {"bernoulli", "gaussian"}:
        raise ValueError(f"Unsupported reverse-score trait family: {family}")
    if family == "bernoulli" and np.unique(y).size < 2:
        raise ValueError("bernoulli trait has fewer than two classes")

    design = np.column_stack([np.ones(y.size, dtype=np.float64), cov])
    y_key_arr, y_key = _array_content_cache_key(y)
    cov_key_arr, cov_key = _array_content_cache_key(cov)
    weight_key_arr, weight_key = _array_content_cache_key(weights)
    return ReverseScoreNullInput(
        family=family,
        y=y_key_arr,
        covariates=cov_key_arr,
        weights=weight_key_arr,
        design=design,
        cache_key=(
            "reverse_score",
            family,
            y_key,
            cov_key,
            weight_key,
            round(float(ridge_lambda), 12),
        ),
    )


def _reverse_score_input_arrays(
    trait: np.ndarray,
    feature: np.ndarray,
    covariates: np.ndarray | None,
    sample_weight: np.ndarray | None,
) -> ReverseScoreInputArrays:
    trait_arr = np.asarray(trait, dtype=np.float64).reshape(-1)
    feature_arr = np.asarray(feature, dtype=np.float64).reshape(-1)
    n_input = trait_arr.shape[0]
    if feature_arr.shape[0] != n_input:
        raise ValueError(
            f"feature length {feature_arr.shape[0]} != trait length {n_input}"
        )
    cov_arr = _as_2d_covariates(covariates, n_input)
    weights_arr = (
        np.ones(n_input, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    )
    if weights_arr.shape[0] != n_input:
        raise ValueError(f"sample_weight length {weights_arr.shape[0]} != n={n_input}")
    return ReverseScoreInputArrays(
        trait=trait_arr,
        feature=feature_arr,
        covariates=cov_arr,
        weights=weights_arr,
    )


def _batch_reverse_score_input_arrays(
    trait: np.ndarray,
    features: np.ndarray,
    covariates: np.ndarray | None,
    sample_weight: np.ndarray | None,
    feature_families: Sequence[str | None] | None,
) -> BatchReverseScoreInputArrays:
    trait_arr = np.asarray(trait, dtype=np.float64).reshape(-1)
    feature_arr = np.asarray(features, dtype=np.float64)
    if feature_arr.ndim == 1:
        feature_arr = feature_arr.reshape(1, -1)
    if feature_arr.ndim != 2:
        raise ValueError("features must be a 1D or 2D array")
    n_features, n_input = feature_arr.shape
    if trait_arr.shape[0] != n_input:
        raise ValueError(
            f"features width {n_input} != trait length {trait_arr.shape[0]}"
        )
    cov_arr = _as_2d_covariates(covariates, n_input)
    weights_arr = (
        np.ones(n_input, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    )
    if weights_arr.shape[0] != n_input:
        raise ValueError(f"sample_weight length {weights_arr.shape[0]} != n={n_input}")
    return BatchReverseScoreInputArrays(
        trait=trait_arr,
        features=feature_arr,
        covariates=cov_arr,
        weights=weights_arr,
        families=_batch_feature_families(feature_families, n_features),
    )


def _filtered_reverse_score_input(
    arrays: ReverseScoreInputArrays,
) -> FilteredReverseScoreInput:
    mask = (
        np.isfinite(arrays.trait)
        & np.isfinite(arrays.feature)
        & np.isfinite(arrays.weights)
    )
    if arrays.covariates.size:
        mask &= np.all(np.isfinite(arrays.covariates), axis=1)
    n_solver = int(np.sum(mask))
    return FilteredReverseScoreInput(
        y=arrays.trait[mask],
        z_raw=arrays.feature[mask],
        covariates=arrays.covariates[mask],
        weights=arrays.weights[mask],
        sample=ReverseScoreSampleShape(n_input=arrays.n_input, n_solver=n_solver),
    )


def _filtered_batch_reverse_score_input(
    arrays: BatchReverseScoreInputArrays,
) -> FilteredBatchReverseScoreInput:
    mask = np.isfinite(arrays.trait) & np.isfinite(arrays.weights)
    if arrays.covariates.size:
        mask &= np.all(np.isfinite(arrays.covariates), axis=1)
    n_solver = int(np.sum(mask))
    weights = np.clip(arrays.weights[mask], 1e-12, None)
    return FilteredBatchReverseScoreInput(
        y=arrays.trait[mask],
        z_raw=arrays.features[:, mask],
        covariates=arrays.covariates[mask],
        weights=weights,
        sample=ReverseScoreSampleShape(n_input=arrays.n_input, n_solver=n_solver),
    )


def _standardize_scalar_feature(
    z_raw: np.ndarray, weights: np.ndarray
) -> StandardizedFeature:
    if np.nanstd(z_raw) <= 0:
        return StandardizedFeature(
            z=np.array([], dtype=np.float64),
            reason="feature is constant after filtering",
            condition="not_testable_constant_feature",
        )
    clipped_weights = np.clip(weights, 1e-12, None)
    z_mean = float(np.average(z_raw, weights=clipped_weights))
    z_centered = z_raw - z_mean
    z_sd = float(np.sqrt(np.average(z_centered**2, weights=clipped_weights)))
    if not np.isfinite(z_sd) or z_sd <= 0:
        return StandardizedFeature(
            z=np.array([], dtype=np.float64),
            reason="feature has zero weighted variance after filtering",
            condition="not_testable_zero_variance",
        )
    return StandardizedFeature(z=z_centered / z_sd)


def _failed_reverse_score(error: str, *, n_input: int, n_solver: int) -> dict:
    return {
        "beta": float("nan"),
        "se_beta": float("nan"),
        "z_beta": float("nan"),
        "wald_p": float("nan"),
        "p_value": float("nan"),
        "sigma_phylo": 0.0,
        "converged": False,
        "success": False,
        "max_grad": float("nan"),
        "n_iter": 0,
        "fun": float("nan"),
        "hessian_ok": False,
        "method": "reverse_score",
        "error": error,
        "note": error,
        "solver_method": "reverse_score",
        "solver_iterations": 0,
        "solver_condition": "invalid_screen_inputs",
        "score_p_spa": float("nan"),
        "score_spa_status": "not_computed",
        "score_spa_iterations": 0,
        "screen_backend": "reverse_score",
        "screen_statistic": "covariate_adjusted_score",
        "n_eff": float("nan"),
        "rho_used": float("nan"),
        "rho_blend": float("nan"),
        "n_input_observations": int(n_input),
        "n_solver_observations": int(n_solver),
        "n_solver_dropped_nonfinite": int(n_input - n_solver),
    }


def _not_testable_reverse_score(
    reason: str,
    *,
    condition: str,
    n_input: int,
    n_solver: int,
    feature_family: str | None = None,
) -> dict:
    return {
        "beta": float("nan"),
        "se_beta": float("nan"),
        "z_beta": 0.0,
        "wald_p": 1.0,
        "p_value": 1.0,
        "sigma_phylo": 0.0,
        "converged": False,
        "success": True,
        "max_grad": 0.0,
        "n_iter": 0,
        "fun": float("nan"),
        "hessian_ok": False,
        "method": "reverse_score",
        "error": None,
        "note": reason,
        "solver_method": "reverse_score",
        "solver_iterations": 0,
        "solver_condition": condition,
        "score_p_spa": float("nan"),
        "score_spa_status": "not_testable",
        "score_spa_iterations": 0,
        "convergence_status": "not_testable",
        "convergence_warning": False,
        "testable": False,
        "solver_failed": False,
        "feature_family": feature_family,
        "screen_backend": "reverse_score",
        "screen_feature_family": feature_family,
        "screen_statistic": "covariate_adjusted_score",
        "screen_feature_standardized": False,
        "n_eff": float(n_solver),
        "rho_used": float("nan"),
        "rho_blend": float("nan"),
        "n_input_observations": int(n_input),
        "n_solver_observations": int(n_solver),
        "n_solver_dropped_nonfinite": int(n_input - n_solver),
    }


def _solve_or_pinv(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix) @ rhs


def _fit_logistic_null(
    design: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    ridge_lambda: float,
    *,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, bool]:
    q = design.shape[1]
    beta = np.zeros(q, dtype=np.float64)
    p_mean = np.average(y, weights=weights)
    p_mean = float(np.clip(p_mean, 1e-5, 1.0 - 1e-5))
    beta[0] = math.log(p_mean / (1.0 - p_mean))
    penalty = np.diag(np.r_[0.0, np.full(q - 1, float(ridge_lambda))])
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        eta = np.clip(design @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        work = np.clip(weights * mu * (1.0 - mu), 1e-10, None)
        grad = design.T @ (weights * (y - mu)) - penalty @ beta
        info = design.T @ (work[:, None] * design) + penalty
        step = _solve_or_pinv(info, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            converged = True
            break
    eta = np.clip(design @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    work = np.clip(weights * mu * (1.0 - mu), 1e-10, None)
    info = design.T @ (work[:, None] * design) + penalty
    return beta, mu, work, info, n_iter, converged


def _fit_gaussian_null(
    design: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    q = design.shape[1]
    penalty = np.diag(np.r_[0.0, np.full(q - 1, float(ridge_lambda))])
    info = design.T @ (weights[:, None] * design) + penalty
    rhs = design.T @ (weights * y)
    beta = _solve_or_pinv(info, rhs)
    mu = design @ beta
    resid = y - mu
    dof = max(y.size - q, 1)
    sigma2 = float(np.sum(weights * resid**2) / dof)
    if not np.isfinite(sigma2) or sigma2 <= 0:
        sigma2 = 1.0
    return beta, mu, weights, info, sigma2


def build_reverse_score_context(
    trait: np.ndarray,
    *,
    covariates: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    ridge_lambda: float = 0.25,
    trait_family: str = "auto",
) -> ReverseScoreContext:
    """Fit/cache the nuisance-only reverse-regression null model."""

    prepared = _reverse_score_null_input(
        trait,
        covariates,
        sample_weight,
        ridge_lambda,
        trait_family,
    )
    cached = _REVERSE_SCORE_CONTEXT_CACHE.get(prepared.cache_key)
    if cached is not None:
        return cached

    if prepared.family == "bernoulli":
        _beta, mu, work, nuisance_info, _nit, _ok = _fit_logistic_null(
            prepared.design, prepared.y, prepared.weights, float(ridge_lambda)
        )
        residual = prepared.weights * (prepared.y - mu)
        sigma2 = 1.0
    else:
        _beta, mu, work, nuisance_info, sigma2 = _fit_gaussian_null(
            prepared.design, prepared.y, prepared.weights, float(ridge_lambda)
        )
        residual = prepared.weights * (prepared.y - mu)

    ctx = ReverseScoreContext(
        trait_family=prepared.family,
        y=prepared.y,
        covariates=prepared.covariates,
        weights=prepared.weights,
        mu=mu,
        residual=residual,
        working_weight=work,
        nuisance_info=nuisance_info,
        sigma2=float(sigma2),
        ridge_lambda=float(ridge_lambda),
    )
    _REVERSE_SCORE_CONTEXT_CACHE[prepared.cache_key] = ctx
    return ctx


def solve_reverse_score(
    trait: np.ndarray,
    feature: np.ndarray,
    *,
    covariates: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    ridge_lambda: float = 0.25,
    trait_family: str = "auto",
    feature_family: str | None = None,
) -> dict:
    """Test ``trait ~ feature + covariates`` with a nuisance-adjusted score test.

    This is intended as a fast tier-1 screen for large scans. It preserves row
    schema compatibility, but it is not the same estimand as the primary
    feature-as-response GLMM.
    """

    arrays = _reverse_score_input_arrays(trait, feature, covariates, sample_weight)
    filtered = _filtered_reverse_score_input(arrays)
    sample = filtered.sample
    if sample.n_solver < 3:
        return _failed_reverse_score(
            "fewer than three finite observations after filtering",
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )

    standardized = _standardize_scalar_feature(filtered.z_raw, filtered.weights)
    if standardized.condition is not None:
        return _not_testable_reverse_score(
            str(standardized.reason),
            condition=standardized.condition,
            n_input=sample.n_input,
            n_solver=sample.n_solver,
            feature_family=feature_family,
        )

    try:
        ctx = build_reverse_score_context(
            filtered.y,
            covariates=filtered.covariates,
            sample_weight=filtered.weights,
            ridge_lambda=ridge_lambda,
            trait_family=trait_family,
        )
    except ValueError as exc:
        return _failed_reverse_score(
            str(exc), n_input=sample.n_input, n_solver=sample.n_solver
        )

    return _reverse_score_result_for_context(
        ReverseScoreEvaluationRequest(
            ctx=ctx,
            z=standardized.z,
            sample=sample,
            feature_family=feature_family,
        )
    )


def _reverse_score_result_for_context(request: ReverseScoreEvaluationRequest) -> dict:
    ctx = request.ctx
    sample = request.sample
    design = np.column_stack([np.ones(ctx.y.size, dtype=np.float64), ctx.covariates])
    if design.shape[0] != request.z.size:
        return _failed_reverse_score(
            "internal reverse-score context alignment error",
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )

    z_adjusted, info, denom_var, score = _project_reverse_score_feature(
        request.z, ctx, design
    )
    if not np.isfinite(denom_var) or denom_var <= 0:
        return _failed_reverse_score(
            "non-positive score information",
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )

    spa_p, spa_status, spa_iterations = _reverse_score_spa_for_context(
        ctx, score, z_adjusted
    )
    beta = float(score / max(info, 1e-12))
    se = float(math.sqrt(max(denom_var, 1e-12)) / max(info, 1e-12))
    z_score = float(score / math.sqrt(denom_var))
    p_value = _normal_two_sided_p(z_score)
    return _successful_reverse_score_result(
        ReverseScoreSuccessRequest(
            beta=beta,
            se=se,
            z_score=z_score,
            p_value=p_value,
            spa_p=spa_p,
            spa_status=spa_status,
            spa_iterations=spa_iterations,
            score_context=ctx,
            feature_family=request.feature_family,
            sample=sample,
        )
    )


def _project_reverse_score_feature(
    z: np.ndarray, ctx: ReverseScoreContext, design: np.ndarray
) -> tuple[np.ndarray, float, float, float]:
    wz = ctx.working_weight * z
    nuisance_cross = design.T @ wz
    try:
        projected = np.linalg.solve(ctx.nuisance_info, nuisance_cross)
    except np.linalg.LinAlgError:
        projected = np.linalg.pinv(ctx.nuisance_info) @ nuisance_cross
    info = float(z @ wz - nuisance_cross @ projected)
    denom_var = info * (ctx.sigma2 if ctx.trait_family == "gaussian" else 1.0)
    score = float(z @ ctx.residual)
    z_adjusted = z - design @ projected
    return z_adjusted, info, float(denom_var), score


def _successful_reverse_score_result(request: ReverseScoreSuccessRequest) -> dict:
    ctx = request.score_context
    sample = request.sample
    return {
        "beta": request.beta,
        "se_beta": request.se,
        "z_beta": request.z_score,
        "wald_p": request.p_value,
        "p_value": request.p_value,
        "sigma_phylo": 0.0,
        "converged": True,
        "success": True,
        "max_grad": 0.0,
        "n_iter": 0,
        "fun": 0.0,
        "hessian_ok": True,
        "method": "reverse_score",
        "error": None,
        "note": _REVERSE_SCORE_NOTE,
        "solver_method": "reverse_score",
        "solver_iterations": 0,
        "solver_condition": "screen_score",
        "score_p_spa": request.spa_p,
        "score_spa_status": request.spa_status,
        "score_spa_iterations": int(request.spa_iterations),
        "family_fit": ctx.trait_family,
        "feature_family": request.feature_family,
        "screen_backend": "reverse_score",
        "screen_trait_family": ctx.trait_family,
        "screen_feature_family": request.feature_family,
        "screen_statistic": "covariate_adjusted_score",
        "screen_feature_standardized": True,
        "n_eff": float(ctx.y.size),
        "rho_used": float("nan"),
        "rho_blend": float("nan"),
        "n_input_observations": int(sample.n_input),
        "n_solver_observations": int(sample.n_solver),
        "n_solver_dropped_nonfinite": int(sample.n_input - sample.n_solver),
    }


def _batch_feature_families(
    feature_families: Sequence[str | None] | None, n_features: int
) -> list[str | None]:
    if feature_families is None:
        return [None] * n_features
    families = list(feature_families)
    if len(families) != n_features:
        raise ValueError(
            f"feature_families length {len(families)} != n_features {n_features}"
        )
    return families


def _failed_reverse_score_rows(
    error: str, *, n_rows: int, n_input: int, n_solver: int
) -> list[dict]:
    return [
        _failed_reverse_score(error, n_input=n_input, n_solver=n_solver)
        for _ in range(n_rows)
    ]


def _solve_nonfinite_feature_rows(
    trait_arr: np.ndarray,
    feature_arr: np.ndarray,
    *,
    cov_arr: np.ndarray,
    weights_arr: np.ndarray,
    ridge_lambda: float,
    trait_family: str,
    families: Sequence[str | None],
) -> list[dict]:
    return [
        solve_reverse_score(
            trait_arr,
            row,
            covariates=cov_arr,
            sample_weight=weights_arr,
            ridge_lambda=ridge_lambda,
            trait_family=trait_family,
            feature_family=families[index],
        )
        for index, row in enumerate(feature_arr)
    ]


def _batch_feature_standardization(
    z_raw: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_std = np.std(z_raw, axis=1)
    raw_constant = (~np.isfinite(raw_std)) | (raw_std <= 0)
    weight_sum = float(np.sum(weights))
    z_mean = (z_raw @ weights) / weight_sum
    z_centered = z_raw - z_mean[:, None]
    z_var = (z_centered**2 @ weights) / weight_sum
    z_sd = np.sqrt(z_var)
    weighted_bad = (~np.isfinite(z_sd)) | (z_sd <= 0)
    return z_centered, z_sd, raw_constant, weighted_bad


def _mark_invalid_batch_features(request: BatchInvalidFeatureRequest) -> np.ndarray:
    sample = request.sample
    for index in np.flatnonzero(request.raw_constant):
        family = request.families[int(index)]
        request.results[int(index)] = _not_testable_reverse_score(
            "feature is constant after filtering",
            condition="not_testable_constant_feature",
            n_input=sample.n_input,
            n_solver=sample.n_solver,
            feature_family=family,
        )
    for index in np.flatnonzero(~request.raw_constant & request.weighted_bad):
        family = request.families[int(index)]
        request.results[int(index)] = _not_testable_reverse_score(
            "feature has zero weighted variance after filtering",
            condition="not_testable_zero_variance",
            n_input=sample.n_input,
            n_solver=sample.n_solver,
            feature_family=family,
        )
    return np.flatnonzero(~(request.raw_constant | request.weighted_bad))


def _batch_projected_scores(
    z: np.ndarray, ctx: ReverseScoreContext, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wz = z * ctx.working_weight[None, :]
    nuisance_cross = wz @ design
    try:
        projected = np.linalg.solve(ctx.nuisance_info, nuisance_cross.T).T
    except np.linalg.LinAlgError:
        projected = (np.linalg.pinv(ctx.nuisance_info) @ nuisance_cross.T).T
    z_adjusted = z - projected @ design.T
    info = np.sum(z * wz, axis=1) - np.sum(nuisance_cross * projected, axis=1)
    denom_var = info * (ctx.sigma2 if ctx.trait_family == "gaussian" else 1.0)
    score = z @ ctx.residual
    return z_adjusted, info, denom_var, score


def _reverse_score_spa_for_context(
    ctx: ReverseScoreContext, score: float, coeff: np.ndarray
) -> tuple[float, str, int]:
    if ctx.trait_family == "bernoulli":
        return _bernoulli_score_spa(score, ctx.weights * coeff, ctx.mu)
    return float("nan"), "not_applicable_trait_family", 0


def _fill_valid_batch_results(request: BatchValidResultsRequest) -> None:
    if not request.valid_idx.size:
        return
    context = request.context
    z = request.z_centered[request.valid_idx] / request.z_sd[request.valid_idx, None]
    z_adjusted, info, denom_var, score = _batch_projected_scores(
        z, context.score_context, context.design
    )
    for local_index, feature_index in enumerate(request.valid_idx):
        request.results[int(feature_index)] = _batch_result_for_valid_feature(
            BatchFeatureResultRequest(
                local_index=local_index,
                feature_index=int(feature_index),
                info=info,
                denom_var=denom_var,
                score=score,
                z_adjusted=z_adjusted,
                context=context,
            )
        )


def _batch_result_for_valid_feature(request: BatchFeatureResultRequest) -> dict:
    context = request.context
    ctx = context.score_context
    sample = context.sample
    info_i = float(request.info[request.local_index])
    denom_i = float(request.denom_var[request.local_index])
    if not np.isfinite(denom_i) or denom_i <= 0:
        return _failed_reverse_score(
            "non-positive score information",
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )
    score_i = float(request.score[request.local_index])
    beta = float(score_i / max(info_i, 1e-12))
    se = float(math.sqrt(max(denom_i, 1e-12)) / max(info_i, 1e-12))
    z_score = float(score_i / math.sqrt(denom_i))
    p_value = _normal_two_sided_p(z_score)
    spa_p, spa_status, spa_iterations = _reverse_score_spa_for_context(
        ctx, score_i, request.z_adjusted[request.local_index]
    )
    return _successful_reverse_score_result(
        ReverseScoreSuccessRequest(
            beta=beta,
            se=se,
            z_score=z_score,
            p_value=p_value,
            spa_p=spa_p,
            spa_status=spa_status,
            spa_iterations=spa_iterations,
            score_context=ctx,
            feature_family=context.families[request.feature_index],
            sample=sample,
        )
    )


def solve_reverse_score_batch(
    trait: np.ndarray,
    features: np.ndarray,
    *,
    covariates: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    ridge_lambda: float = 0.25,
    trait_family: str = "auto",
    feature_families: Sequence[str | None] | None = None,
) -> list[dict]:
    """Vectorized reverse-score tests for many feature rows.

    ``features`` is shaped ``(n_features, n_observations)``. Rows containing
    non-finite feature values are delegated to ``solve_reverse_score`` so the
    filtering semantics stay identical to the scalar path.
    """

    arrays = _batch_reverse_score_input_arrays(
        trait, features, covariates, sample_weight, feature_families
    )

    if not np.isfinite(arrays.features).all():
        return _solve_nonfinite_feature_rows(
            arrays.trait,
            arrays.features,
            cov_arr=arrays.covariates,
            weights_arr=arrays.weights,
            ridge_lambda=ridge_lambda,
            trait_family=trait_family,
            families=arrays.families,
        )

    filtered = _filtered_batch_reverse_score_input(arrays)
    sample = filtered.sample
    if sample.n_solver < 3:
        error = "fewer than three finite observations after filtering"
        return _failed_reverse_score_rows(
            error,
            n_rows=arrays.n_features,
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )

    try:
        ctx = build_reverse_score_context(
            filtered.y,
            covariates=filtered.covariates,
            sample_weight=filtered.weights,
            ridge_lambda=ridge_lambda,
            trait_family=trait_family,
        )
    except ValueError as exc:
        return _failed_reverse_score_rows(
            str(exc),
            n_rows=arrays.n_features,
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )

    design = np.column_stack([np.ones(ctx.y.size, dtype=np.float64), ctx.covariates])
    if design.shape[0] != filtered.z_raw.shape[1]:
        error = "internal reverse-score context alignment error"
        return _failed_reverse_score_rows(
            error,
            n_rows=arrays.n_features,
            n_input=sample.n_input,
            n_solver=sample.n_solver,
        )

    return _solve_valid_batch_reverse_scores(
        filtered=filtered,
        ctx=ctx,
        design=design,
        families=arrays.families,
        n_features=arrays.n_features,
    )


def _solve_valid_batch_reverse_scores(
    *,
    filtered: FilteredBatchReverseScoreInput,
    ctx: ReverseScoreContext,
    design: np.ndarray,
    families: Sequence[str | None],
    n_features: int,
) -> list[dict]:
    z_centered, z_sd, raw_constant, weighted_bad = _batch_feature_standardization(
        filtered.z_raw, filtered.weights
    )
    results: list[dict | None] = [None] * n_features
    sample = filtered.sample
    batch_context = BatchValidResultContext(
        score_context=ctx,
        design=design,
        families=families,
        sample=sample,
    )
    valid_idx = _mark_invalid_batch_features(
        BatchInvalidFeatureRequest(
            results=results,
            raw_constant=raw_constant,
            weighted_bad=weighted_bad,
            families=families,
            sample=sample,
        )
    )
    _fill_valid_batch_results(
        BatchValidResultsRequest(
            results=results,
            valid_idx=valid_idx,
            z_centered=z_centered,
            z_sd=z_sd,
            context=batch_context,
        )
    )

    return [result for result in results if result is not None]
