"""Utility helpers for the deterministic OrthoGLMM solver.

This module holds shape handling, design-matrix assembly, bridge weighting, and
effective-sample-size helpers used by the modular solver implementation. They are
kept separate so optimization paths can stay focused.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, ClassVar, Optional, Tuple

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402

Array = jax.Array
NUMERICAL_LINEAR_ALGEBRA_ERRORS = (
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
    ValueError,
)


class TupleBackedDataclass:
    """Mixin for dataclass containers that preserve tuple-unpack compatibility."""

    _tuple_fields: ClassVar[tuple[str, ...]]

    def as_tuple(self) -> tuple[Any, ...]:
        return tuple(getattr(self, field) for field in self._tuple_fields)

    def __iter__(self):
        return iter(self.as_tuple())


@dataclass(frozen=True)
class SolverPaddingInput:
    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: Optional[np.ndarray]
    covariates: Optional[np.ndarray]
    weights: Optional[np.ndarray]
    pad_to_n: Optional[int]


@dataclass(frozen=True)
class PaddedSolverInput(TupleBackedDataclass):
    _tuple_fields: ClassVar[tuple[str, ...]] = (
        "x",
        "y",
        "P_cov",
        "offset",
        "covariates",
        "weights",
        "mask",
    )

    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray
    covariates: Optional[np.ndarray]
    weights: np.ndarray
    mask: np.ndarray


def assemble_design_matrix(
    x_pheno: np.ndarray | Array,
    busco_completeness: Optional[np.ndarray | Array] = None,
    extra_covariates: Optional[np.ndarray | Array] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Create the (x, covariates) pair consumed by ``fit_glmm_laplace``.

    The solver remains *univariate* on the primary phenotype predictor
    ``x_pheno`` while permitting nuisance covariates such as BUSCO
    completeness.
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
    """Up-weight species that deviate from phylogenetic expectation."""

    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    cov, inv_cov = _cached_bridge_inverse(phylo_cov)
    if np.isnan(y_arr).any():
        mean = np.nanmean(y_arr)
        y_arr = np.where(np.isnan(y_arr), mean, y_arr)
    y_expect = cov @ (inv_cov @ y_arr)
    resid = y_arr - y_expect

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


def _optional_vector(vec: Optional[np.ndarray], n: int, fill: float) -> np.ndarray:
    if vec is None:
        return np.full(n, fill, dtype=np.float64)
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(f"Vector length {arr.shape[0]} does not match n={n}")
    return arr


def _optional_covariate_matrix(
    covariates: Optional[np.ndarray], n: int
) -> Optional[np.ndarray]:
    if covariates is None:
        return None
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov.reshape(-1, 1)
    if cov.shape[0] != n:
        raise ValueError(f"covariates shape {cov.shape} does not match n={n}")
    return cov


def finite_input_diagnostics(n_input: int, mask: np.ndarray) -> dict:
    n_solver = int(np.sum(mask))
    return {
        "n_input_observations": n_input,
        "n_solver_observations": n_solver,
        "n_solver_dropped_nonfinite": int(n_input - n_solver),
    }


def _checked_covariance(P_cov: np.ndarray, n: int) -> np.ndarray:
    P_arr = np.asarray(P_cov, dtype=np.float64)
    if P_arr.shape[0] != n or P_arr.shape[1] != n:
        raise ValueError(f"Covariance shape {P_arr.shape} does not match n={n}")
    return P_arr


def _pad_vector(vec: np.ndarray, pad_target: int, fill: float) -> np.ndarray:
    if vec.shape[0] == pad_target:
        return vec
    pad_len = pad_target - vec.shape[0]
    pad_block = np.full(pad_len, fill, dtype=vec.dtype)
    return np.concatenate([vec, pad_block], axis=0)


def _pad_covariates(
    covariates: Optional[np.ndarray], pad_target: int
) -> Optional[np.ndarray]:
    if covariates is None:
        return None
    pad_rows = pad_target - covariates.shape[0]
    if pad_rows <= 0:
        return covariates
    pad_block = np.zeros((pad_rows, covariates.shape[1]), dtype=covariates.dtype)
    return np.vstack([covariates, pad_block])


def _pad_covariance(P_cov: np.ndarray, n: int, pad_target: int) -> np.ndarray:
    P_pad = np.eye(pad_target, dtype=np.float64)
    P_pad[:n, :n] = P_cov
    return P_pad


def _pad_inputs_for_solver(inputs: SolverPaddingInput) -> PaddedSolverInput:
    x_arr = np.asarray(inputs.x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(inputs.y, dtype=np.float64).reshape(-1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("x_pheno and y must have the same length")
    n = x_arr.shape[0]

    offset_arr = _optional_vector(inputs.offset, n, 0.0)
    weights_arr = _optional_vector(inputs.weights, n, 1.0)
    cov_arr = _optional_covariate_matrix(inputs.covariates, n)
    P_arr = _checked_covariance(inputs.P_cov, n)

    if inputs.pad_to_n is None or int(inputs.pad_to_n) == n:
        mask = np.ones(n, dtype=np.float64)
        return PaddedSolverInput(
            x=x_arr,
            y=y_arr,
            P_cov=P_arr,
            offset=offset_arr,
            covariates=cov_arr,
            weights=weights_arr,
            mask=mask,
        )

    pad_target = int(inputs.pad_to_n)
    if pad_target < n:
        raise ValueError(f"pad_to_n={pad_target} smaller than current n={n}")

    mask = np.zeros(pad_target, dtype=np.float64)
    mask[:n] = 1.0
    return PaddedSolverInput(
        x=_pad_vector(x_arr, pad_target, 0.0),
        y=_pad_vector(y_arr, pad_target, 0.0),
        P_cov=_pad_covariance(P_arr, n, pad_target),
        offset=_pad_vector(offset_arr, pad_target, 0.0),
        covariates=_pad_covariates(cov_arr, pad_target),
        weights=_pad_vector(weights_arr, pad_target, 0.0),
        mask=mask,
    )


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
    """Minimal rho in [0, 1] such that blended N_eff reaches target_neff."""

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
