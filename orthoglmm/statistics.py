"""Statistical helper utilities used across OrthoGLMM."""

from __future__ import annotations

import numpy as np
from scipy import stats

CHI2_MEDIAN_1DF = float(stats.chi2.ppf(0.5, 1))


def _as_float_array(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in "biufc":
        return arr.astype(float, copy=False)
    out = np.empty(arr.shape, dtype=float)
    for idx, value in np.ndenumerate(arr):
        try:
            out[idx] = float(value)
        except (TypeError, ValueError):
            out[idx] = np.nan
    return out


def valid_p_mask(pvals) -> np.ndarray:
    """Mask finite p-values in the closed interval [0, 1]."""

    p = _as_float_array(pvals)
    return np.isfinite(p) & (p >= 0.0) & (p <= 1.0)


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR, preserving invalid p-values as NaN."""

    p = _as_float_array(pvals)
    out = np.full(p.shape, np.nan, dtype=float)
    valid = valid_p_mask(p)
    if not np.any(valid):
        return out

    valid_p = p[valid]
    order = np.argsort(valid_p)
    ranked = valid_p[order]
    m = ranked.size
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    valid_out = np.empty_like(adj)
    valid_out[order] = np.clip(adj, 0.0, 1.0)
    out[valid] = valid_out
    return out


def storey_qvalues(pvals, lam: float = 0.5) -> np.ndarray:
    """Storey q-values with pi0 estimated at the supplied lambda."""

    lam = float(lam)
    if not 0.0 <= lam < 1.0:
        raise ValueError("lam must be in [0, 1)")
    p = _as_float_array(pvals)
    out = np.full(p.shape, np.nan, dtype=float)
    valid = valid_p_mask(p)
    if not np.any(valid):
        return out

    valid_p = p[valid]
    m = valid_p.size
    pi0 = min(1.0, max(0.0, float(np.mean(valid_p > lam) / (1.0 - lam))))
    order = np.argsort(valid_p)
    ranked = valid_p[order]
    q = pi0 * ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    valid_out = np.empty_like(q)
    valid_out[order] = np.clip(q, 0.0, 1.0)
    out[valid] = valid_out
    return out


def lambda_gc_from_z(z_vals) -> float:
    """Median genomic-control lambda from z-scores."""

    z = np.asarray(z_vals, dtype=float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return float("nan")
    return float(np.median(z**2) / CHI2_MEDIAN_1DF)


def lambda_gc_from_p(pvals, *, empty: float | None = float("nan")) -> float | None:
    """Median genomic-control lambda from p-values."""

    p = _as_float_array(pvals)
    p = p[np.isfinite(p)]
    p = p[(p > 0.0) & (p <= 1.0)]
    if p.size == 0:
        return empty
    chi2_vals = stats.chi2.isf(p, 1)
    chi2_vals = chi2_vals[np.isfinite(chi2_vals)]
    if chi2_vals.size == 0:
        return empty
    return float(np.median(chi2_vals) / CHI2_MEDIAN_1DF)


def lambda_tail_from_p(pvals, tail_fraction: float = 0.10, *, empty: float | None = float("nan")) -> float | None:
    """Tail lambda from the chi-square quantile implied by p-values."""

    tail_fraction = float(np.clip(tail_fraction, 0.0, 1.0))
    if tail_fraction <= 0.0 or tail_fraction >= 1.0:
        return empty
    p = _as_float_array(pvals)
    p = p[np.isfinite(p)]
    p = p[(p > 0.0) & (p < 1.0)]
    if p.size == 0:
        return empty
    chi2_vals = stats.chi2.isf(p, 1)
    chi2_vals = chi2_vals[np.isfinite(chi2_vals)]
    if chi2_vals.size == 0:
        return empty
    quantile = 1.0 - tail_fraction
    return float(np.quantile(chi2_vals, quantile) / stats.chi2.ppf(quantile, 1))


def uniform_ks(pvals) -> dict[str, float | int]:
    """Kolmogorov-Smirnov distance from Uniform(0, 1) for valid p-values."""

    p = _as_float_array(pvals)
    p = p[valid_p_mask(p)]
    if p.size == 0:
        return {"ks_d": float("nan"), "ks_p": float("nan"), "ks_n": 0}
    res = stats.kstest(p, "uniform")
    return {"ks_d": float(res.statistic), "ks_p": float(res.pvalue), "ks_n": int(p.size)}


def mid_p_from_abs(obs_z: float, null_z) -> float:
    """Two-sided empirical mid-p using absolute z-scores."""

    pool = np.abs(np.asarray(null_z, dtype=float))
    pool = pool[np.isfinite(pool)]
    if pool.size == 0 or not np.isfinite(obs_z):
        return float("nan")
    obs = abs(float(obs_z))
    gt = int(np.sum(pool > obs))
    eq = int(np.sum(pool == obs))
    return float((1.0 + gt + 0.5 * eq) / (1.0 + pool.size))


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
