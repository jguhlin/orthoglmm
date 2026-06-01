"""Utility helpers for the deterministic OrthoGLMM solver.

This module holds shape handling, design-matrix assembly, bridge weighting, and
effective-sample-size helpers used by :mod:`orthoglmm.solver`. They are kept
separate so the main solver module can focus on optimization paths.
"""

from __future__ import annotations

import hashlib
from typing import Optional, Tuple

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy as jsp

Array = jax.Array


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
