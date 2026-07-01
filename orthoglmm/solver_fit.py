"""Preparation and outer-loop helpers for fixed-covariance GLMM fits."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Literal

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from orthoglmm.solver_fallback import _warm_start  # noqa: E402
from orthoglmm.solver_optim import run_pql_optimizer  # noqa: E402
from orthoglmm.solver_pql import (  # noqa: E402
    LinearPredictorInput,
    _linear_predictor,
    _pql_loss,
)
from orthoglmm.solver_utils import (  # noqa: E402
    NUMERICAL_LINEAR_ALGEBRA_ERRORS,
    _calculate_neff_from_cholesky,
    _safe_covariates,
    _safe_mask,
    _safe_offset,
    _safe_weights,
    _zscore,
)

Array = jax.Array
Family = Literal["bernoulli", "poisson"]
WorkingFamily = Literal["bernoulli", "poisson", "gaussian"]


@dataclass
class PreparedFitInputs:
    """Validated and optionally compacted inputs for one solver fit."""

    x: Array
    y: Array
    L: Array
    offset: Array
    mask: Array
    covariates: Array | None
    covariates_dynamic: Array
    weights: Array
    n_covariates: int


@dataclass
class InitialFitState:
    """Initial optimizer state and penalty constants for one fit."""

    warm_start: np.ndarray
    params: Array
    ridge_lambda_cov: float
    focal_ridge_lambda: float


@dataclass
class PqlFitState:
    """Result of the outer PQL loop."""

    params: Array
    optimizer_result: object
    dynamic_args: tuple


@dataclass(frozen=True)
class FitInputRequest:
    x_pheno: Array | np.ndarray
    y: Array | np.ndarray
    L_phylo: Array | np.ndarray
    offset: Array | np.ndarray | None
    covariates: Array | np.ndarray | None
    weights: Array | np.ndarray | None
    mask: Array | np.ndarray | None
    opts: object


@dataclass(frozen=True)
class CompactFitInputRequest:
    x_raw: Array
    y_raw: Array
    L_raw: Array
    offset_arr: Array
    mask_arr: Array
    cov_arr: Array | None
    weights_arr: Array
    compact_if_neff_lt: float


@dataclass(frozen=True)
class PqlTargetRequest:
    prepared: PreparedFitInputs
    initial: InitialFitState
    opts: object
    y_target: Array
    weights_target: Array
    family: WorkingFamily


@dataclass(frozen=True)
class WorkingResponseRequest:
    prepared: PreparedFitInputs
    params: Array
    original_family: Family
    iter_idx: int
    total_iters: int
    prev_working_y: np.ndarray | None
    outer_tol: float


def prepare_fit_inputs(request: FitInputRequest) -> PreparedFitInputs:
    """Validate, optionally compact, and standardize arrays for a solver fit."""

    opts = request.opts
    x_raw = jnp.asarray(request.x_pheno, dtype=jnp.float64)
    y_raw = jnp.asarray(request.y, dtype=jnp.float64)
    L_raw = jnp.asarray(request.L_phylo, dtype=jnp.float64)
    n_raw = x_raw.shape[0]

    offset_arr = _safe_offset(request.offset, n_raw)
    mask_arr = _safe_mask(request.mask, n_raw)
    cov_arr, _n_cov = _safe_covariates(request.covariates, n_raw)
    weights_arr = _safe_weights(request.weights, n_raw)

    x, y_arr, L, offset_arr, mask_arr, cov_used, weights_used = _maybe_compact_inputs(
        CompactFitInputRequest(
            x_raw=x_raw,
            y_raw=y_raw,
            L_raw=L_raw,
            offset_arr=offset_arr,
            mask_arr=mask_arr,
            cov_arr=cov_arr,
            weights_arr=weights_arr,
            compact_if_neff_lt=float(opts.compact_if_neff_lt or 0.0),
        )
    )

    n = x.shape[0]
    if L.shape != (n, n):
        raise ValueError(f"L_phylo shape {L.shape} does not match n={n}")

    x, cov_used = _maybe_standardize_inputs(
        x=x,
        covariates=cov_used,
        mask=mask_arr,
        standardize=bool(opts.standardize),
    )
    n_cov = int(cov_used.shape[1]) if cov_used is not None else 0
    cov_dynamic = (
        cov_used if cov_used is not None else jnp.zeros((n, 0), dtype=jnp.float64)
    )

    return PreparedFitInputs(
        x=x,
        y=y_arr,
        L=L,
        offset=offset_arr,
        mask=mask_arr,
        covariates=cov_used,
        covariates_dynamic=cov_dynamic,
        weights=weights_used,
        n_covariates=n_cov,
    )


def initialize_fit_state(
    prepared: PreparedFitInputs, family: Family, opts
) -> InitialFitState:
    """Build warm-start and initial optimizer parameters."""

    mask_np = np.asarray(prepared.mask)
    warm = _warm_start(
        np.asarray(prepared.x)[mask_np > 0],
        np.asarray(prepared.y)[mask_np > 0],
        family,
    )
    residuals = _fixed_effect_residuals(family, warm, prepared.x, prepared.y)
    u_init = 0.1 * (np.asarray(prepared.L).T @ residuals)
    gamma_init = jnp.zeros((prepared.n_covariates,), dtype=jnp.float64)
    init_params = jnp.concatenate(
        [
            jnp.asarray(warm[0:1]),
            jnp.asarray(warm[1:2]),
            gamma_init,
            jnp.array([-1.0]),
            jnp.asarray(u_init, dtype=jnp.float64),
        ]
    )

    return InitialFitState(
        warm_start=warm,
        params=init_params,
        ridge_lambda_cov=float(opts.ridge_lambda),
        focal_ridge_lambda=_focal_ridge_lambda(family, opts),
    )


def run_pql_outer_loop(
    prepared: PreparedFitInputs,
    initial: InitialFitState,
    family: Family,
    opts,
) -> PqlFitState:
    """Run optimizer targets across the requested outer PQL iterations."""

    total_iters = max(1, int(opts.pql_iterations))
    current_family: WorkingFamily = family
    current_y = prepared.y
    current_weights = prepared.weights
    params = initial.params
    result = None
    dynamic_args_final = None
    prev_working_y = None

    for iter_idx in range(total_iters):
        target = PqlTargetRequest(
            prepared=prepared,
            initial=initial,
            opts=opts,
            y_target=current_y,
            weights_target=current_weights,
            family=current_family,
        )
        loss_fn = build_pql_loss(target)
        dynamic_args = dynamic_loss_args(target)
        params, result, _loss_fn_final = run_pql_optimizer(
            opts, params, loss_fn, dynamic_args
        )
        dynamic_args_final = dynamic_args
        working_update = _next_bernoulli_working_response(
            WorkingResponseRequest(
                prepared=prepared,
                params=params,
                original_family=family,
                iter_idx=iter_idx,
                total_iters=total_iters,
                prev_working_y=prev_working_y,
                outer_tol=float(opts.pql_outer_tol),
            )
        )
        if working_update is None:
            break
        current_y, current_weights, prev_working_y = working_update
        current_family = "gaussian"

    if result is None or dynamic_args_final is None:
        raise RuntimeError(
            "Internal error: PQL solver finished without dynamic loss arguments"
        )
    return PqlFitState(
        params=params, optimizer_result=result, dynamic_args=dynamic_args_final
    )


def build_pql_loss(request: PqlTargetRequest):
    prepared = request.prepared
    initial = request.initial
    opts = request.opts
    return functools.partial(
        _pql_loss,
        x_pheno=prepared.x,
        y=jnp.asarray(request.y_target, dtype=jnp.float64),
        L_phylo=prepared.L,
        offset=prepared.offset,
        mask=prepared.mask,
        covariates=prepared.covariates_dynamic,
        weights=jnp.asarray(request.weights_target, dtype=jnp.float64),
        ridge_lambda=opts.ridge_lambda,
        ridge_lambda_cov=initial.ridge_lambda_cov,
        focal_ridge_lambda=initial.focal_ridge_lambda,
        family=request.family,
        clamp_small_sigma=opts.clamp_small_sigma,
    )


def dynamic_loss_args(request: PqlTargetRequest) -> tuple:
    prepared = request.prepared
    initial = request.initial
    opts = request.opts
    return (
        prepared.x,
        jnp.asarray(request.y_target, dtype=jnp.float64),
        prepared.L,
        prepared.offset,
        prepared.mask,
        prepared.covariates_dynamic,
        jnp.asarray(request.weights_target, dtype=jnp.float64),
        float(opts.ridge_lambda),
        float(initial.ridge_lambda_cov),
        float(initial.focal_ridge_lambda),
        request.family,
        bool(opts.clamp_small_sigma),
    )


def _maybe_compact_inputs(
    request: CompactFitInputRequest,
) -> tuple[Array, Array, Array, Array, Array, Array | None, Array]:
    x = request.x_raw
    y_arr = request.y_raw
    L = request.L_raw
    offset_arr = request.offset_arr
    mask_arr = request.mask_arr
    cov_used = request.cov_arr
    weights_used = request.weights_arr
    if request.compact_if_neff_lt <= 0:
        return x, y_arr, L, offset_arr, mask_arr, cov_used, weights_used

    idx = jnp.where(mask_arr > 0)[0]
    neff_est = _estimate_raw_neff(request.L_raw, request.x_raw.shape[0])
    if neff_est >= request.compact_if_neff_lt or idx.size <= 0:
        return x, y_arr, L, offset_arr, mask_arr, cov_used, weights_used

    x = request.x_raw[idx]
    y_arr = request.y_raw[idx]
    L = request.L_raw[jnp.ix_(idx, idx)]
    offset_arr = offset_arr[idx]
    mask_arr = jnp.ones_like(x)
    weights_used = request.weights_arr[idx]
    if request.cov_arr is not None:
        cov_used = request.cov_arr[idx]
    return x, y_arr, L, offset_arr, mask_arr, cov_used, weights_used


def _estimate_raw_neff(L_raw: Array, n_raw: int) -> float:
    try:
        return _calculate_neff_from_cholesky(
            jnp.linalg.cholesky(L_raw + 1e-4 * jnp.eye(n_raw))
        )
    except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        return float(n_raw)


def _maybe_standardize_inputs(
    *,
    x: Array,
    covariates: Array | None,
    mask: Array,
    standardize: bool,
) -> tuple[Array, Array | None]:
    if not standardize:
        return x, covariates
    x = _zscore(x, mask)
    if covariates is None:
        return x, covariates
    cov_cols = [_zscore(covariates[:, j], mask) for j in range(covariates.shape[1])]
    return x, jnp.stack(cov_cols, axis=1)


def _fixed_effect_residuals(
    family: Family, warm: np.ndarray, x: Array, y: Array
) -> np.ndarray:
    eta_fixed = warm[0] + warm[1] * np.asarray(x)
    if family == "bernoulli":
        mu = 1.0 / (1.0 + np.exp(-eta_fixed))
        return np.asarray(y) - mu
    if family == "poisson":
        mu = np.exp(eta_fixed)
        return np.asarray(y) - mu
    return np.zeros_like(np.asarray(x))


def _focal_ridge_lambda(family: Family, opts) -> float:
    if family == "bernoulli":
        return float(opts.focal_ridge_lambda)
    lam = opts.focal_ridge_lambda_poisson
    if lam is None:
        lam = opts.ridge_lambda
    return float(lam)


def _next_bernoulli_working_response(
    request: WorkingResponseRequest,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    prepared = request.prepared
    if (
        request.original_family != "bernoulli"
        or (request.iter_idx + 1) >= request.total_iters
    ):
        return None
    eta = _linear_predictor(
        request.params,
        LinearPredictorInput(
            x_pheno=prepared.x,
            offset=prepared.offset,
            covariates=prepared.covariates,
            L_phylo=prepared.L,
            mask=prepared.mask,
        ),
    )
    mu = jax.nn.sigmoid(jnp.clip(eta, -20.0, 20.0))
    mu = jnp.clip(mu, 1e-5, 1.0 - 1e-5)
    w_pql = jnp.clip(mu * (1.0 - mu), 1e-3, 0.25)
    z = eta + (jnp.asarray(prepared.y) - mu) / w_pql
    z_np = np.asarray(z, dtype=float)
    if _working_response_converged(z_np, request.prev_working_y, request.outer_tol):
        return None
    weights_np = np.asarray(prepared.weights * w_pql, dtype=float)
    return z_np, weights_np, z_np


def _working_response_converged(
    z_np: np.ndarray, prev_working_y, outer_tol: float
) -> bool:
    if prev_working_y is None:
        return False
    delta = float(np.nanmax(np.abs(z_np - np.asarray(prev_working_y, dtype=float))))
    return bool(np.isfinite(delta) and delta < outer_tol)
