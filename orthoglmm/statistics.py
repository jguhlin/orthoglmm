"""Statistical helper utilities used across OrthoGLMM."""

from __future__ import annotations

import numpy as np
from scipy import stats


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks for possibly tied inputs (zero-based)."""

    if values.size == 0:
        return values.astype(float)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks_sorted = np.empty_like(sorted_vals, dtype=float)
    n = sorted_vals.size
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg = 0.5 * (i + (j - 1))
        ranks_sorted[i:j] = avg
        i = j
    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    return ranks


def rank_inverse_normal(values, mask: np.ndarray | None = None, offset: float = 0.375) -> np.ndarray:
    """Apply a Blom-style rank inverse normal transform.

    Parameters
    ----------
    values : array-like
        Input vector to transform.
    mask : array-like, optional
        Optional boolean/indicator mask; entries with mask <= 0 are skipped.
    offset : float, default 0.375
        Offset used in the Blom formula ((rank + 1 - offset)/(n + 1 - 2*offset)).
    """

    arr = np.asarray(values, dtype=float).reshape(-1)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=float).reshape(-1)
        if mask_arr.shape[0] != arr.shape[0]:
            raise ValueError("mask length does not match values length")
        valid &= mask_arr > 0
    n = int(np.sum(valid))
    if n == 0:
        return out
    ranks = _average_ranks(arr[valid])
    denom = max(n + 1.0 - 2.0 * offset, 1e-8)
    uniforms = (ranks + 1.0 - offset) / denom
    uniforms = np.clip(uniforms, 1e-6, 1.0 - 1e-6)
    transformed = stats.norm.ppf(uniforms)
    out[valid] = transformed
    return out


def covariance_to_correlation(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix."""

    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("covariance matrix must be square")
    diag = np.diag(arr).copy()
    diag[diag < eps] = eps
    scale = np.sqrt(diag)
    denom = np.outer(scale, scale)
    corr = arr / denom
    np.fill_diagonal(corr, 1.0)
    return corr
