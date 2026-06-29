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


def bh_fdr_testable_neutral(
    pvals, testable, *, neutral_value: float = 1.0
) -> np.ndarray:
    """Benjamini-Hochberg FDR on testable rows, neutralizing untestable rows.

    Invalid p-values among testable rows remain NaN. Rows marked untestable are
    assigned ``neutral_value`` and excluded from the multiple-testing
    denominator.
    """

    p = _as_float_array(pvals)
    mask = np.asarray(testable, dtype=bool)
    if mask.shape != p.shape:
        raise ValueError("testable mask must have the same shape as pvals")
    out = np.full(p.shape, np.nan, dtype=float)
    out[~mask] = float(neutral_value)
    valid = mask & valid_p_mask(p)
    if np.any(valid):
        out[valid] = bh_fdr(p[valid])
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

    z = _as_float_array(z_vals)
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


def lambda_tail_from_p(
    pvals, tail_fraction: float = 0.10, *, empty: float | None = float("nan")
) -> float | None:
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


def lambda_tail_from_chi2(
    chi2_vals, tail_fraction: float = 0.10, *, empty: float | None = float("nan")
) -> float | None:
    """Tail lambda from already-computed one-degree chi-square statistics."""

    tail_fraction = float(np.clip(tail_fraction, 0.0, 1.0))
    if tail_fraction <= 0.0 or tail_fraction >= 1.0:
        return empty
    chi = _as_float_array(chi2_vals)
    chi = chi[np.isfinite(chi) & (chi >= 0.0)]
    if chi.size == 0:
        return empty
    quantile = 1.0 - tail_fraction
    return float(np.quantile(chi, quantile) / stats.chi2.ppf(quantile, 1))


def uniform_ks(pvals) -> dict[str, float | int]:
    """Kolmogorov-Smirnov distance from Uniform(0, 1) for valid p-values."""

    p = _as_float_array(pvals)
    p = p[valid_p_mask(p)]
    if p.size == 0:
        return {"ks_d": float("nan"), "ks_p": float("nan"), "ks_n": 0}
    res = stats.kstest(p, "uniform")
    return {
        "ks_d": float(res.statistic),
        "ks_p": float(res.pvalue),
        "ks_n": int(p.size),
    }


def mid_p_from_abs(obs_z: float, null_z) -> float:
    """Two-sided empirical mid-p using absolute z-scores."""

    pool = np.abs(_as_float_array(null_z).reshape(-1))
    pool = pool[np.isfinite(pool)]
    try:
        obs = abs(float(obs_z))
    except (TypeError, ValueError):
        return float("nan")
    if pool.size == 0 or not np.isfinite(obs):
        return float("nan")
    gt = int(np.sum(pool > obs))
    eq = int(np.sum(pool == obs))
    return float((1.0 + gt + 0.5 * eq) / (1.0 + pool.size))


def mid_p_from_abs_array(obs_z, null_z) -> np.ndarray:
    """Vectorized two-sided empirical mid-p using absolute z-scores."""

    obs = np.abs(_as_float_array(obs_z))
    pool = np.abs(_as_float_array(null_z).reshape(-1))
    pool = np.sort(pool[np.isfinite(pool)])
    out = np.full(obs.shape, np.nan, dtype=float)
    valid = np.isfinite(obs)
    if pool.size == 0 or not np.any(valid):
        return out
    valid_obs = obs[valid]
    lo = np.searchsorted(pool, valid_obs, side="left")
    hi = np.searchsorted(pool, valid_obs, side="right")
    gt = pool.size - hi
    eq = hi - lo
    out[valid] = (1.0 + gt + 0.5 * eq) / (1.0 + pool.size)
    return out


def mid_p_upper(obs: float, vals) -> float:
    """Upper-tail empirical mid-p with +1 smoothing.

    Non-finite null values are ignored. Invalid observations or empty finite
    null pools return NaN.
    """

    pool = _as_float_array(vals).reshape(-1)
    pool = pool[np.isfinite(pool)]
    try:
        obs_f = float(obs)
    except (TypeError, ValueError):
        return float("nan")
    if pool.size == 0 or not np.isfinite(obs_f):
        return float("nan")
    gt = int(np.sum(pool > obs_f))
    eq = int(np.sum(pool == obs_f))
    return float((1.0 + gt + 0.5 * eq) / (1.0 + pool.size))


def mid_p_upper_array(obs, vals) -> np.ndarray:
    """Vectorized upper-tail empirical mid-p against one null pool."""

    obs_arr = _as_float_array(obs)
    pool = _as_float_array(vals).reshape(-1)
    pool = np.sort(pool[np.isfinite(pool)])
    out = np.full(obs_arr.shape, np.nan, dtype=float)
    valid = np.isfinite(obs_arr)
    if pool.size == 0 or not np.any(valid):
        return out
    valid_obs = obs_arr[valid]
    lo = np.searchsorted(pool, valid_obs, side="left")
    hi = np.searchsorted(pool, valid_obs, side="right")
    gt = pool.size - hi
    eq = hi - lo
    out[valid] = (1.0 + gt + 0.5 * eq) / (1.0 + pool.size)
    return out


def mid_p_lower(obs: float, vals) -> float:
    """Lower-tail empirical mid-p with +1 smoothing."""

    pool = _as_float_array(vals).reshape(-1)
    pool = pool[np.isfinite(pool)]
    try:
        obs_f = float(obs)
    except (TypeError, ValueError):
        return float("nan")
    if pool.size == 0 or not np.isfinite(obs_f):
        return float("nan")
    lt = int(np.sum(pool < obs_f))
    eq = int(np.sum(pool == obs_f))
    return float((1.0 + lt + 0.5 * eq) / (1.0 + pool.size))


def mid_p_lower_array(obs, vals) -> np.ndarray:
    """Vectorized lower-tail empirical mid-p against one null pool."""

    obs_arr = _as_float_array(obs)
    pool = _as_float_array(vals).reshape(-1)
    pool = np.sort(pool[np.isfinite(pool)])
    out = np.full(obs_arr.shape, np.nan, dtype=float)
    valid = np.isfinite(obs_arr)
    if pool.size == 0 or not np.any(valid):
        return out
    valid_obs = obs_arr[valid]
    lo = np.searchsorted(pool, valid_obs, side="left")
    hi = np.searchsorted(pool, valid_obs, side="right")
    lt = lo
    eq = hi - lo
    out[valid] = (1.0 + lt + 0.5 * eq) / (1.0 + pool.size)
    return out


def max_stat_empirical_p(obs_stat: float, null_stats) -> float:
    """Empirical max-statistic p-value with +1 smoothing.

    Invalid null statistics are ignored. Invalid observed statistics, or an
    empty valid null pool, return NaN.
    """

    try:
        obs = float(obs_stat) if np.isscalar(obs_stat) else float("nan")
    except (TypeError, ValueError):
        obs = float("nan")
    pool = _as_float_array(null_stats).reshape(-1)
    pool = pool[np.isfinite(pool)]
    if pool.size == 0 or not np.isfinite(obs):
        return float("nan")
    return float((1.0 + np.sum(pool >= obs)) / (1.0 + pool.size))


def empirical_p_floor(null_pool_size: int | float) -> float:
    """Smallest empirical p-value possible with +1 smoothing."""

    try:
        n = float(null_pool_size)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(n) or n < 0:
        return float("nan")
    return float(1.0 / (np.floor(n) + 1.0))


def projected_empirical_q_floor(
    current_q_floor: float,
    current_null_pool_size: int | float,
    target_null_pool_size: int | float,
) -> float:
    """Project empirical q-floor after increasing null depth.

    This preserves the observed FDR rank and scales the floor by the empirical
    p-value resolution ratio, so it is a planning approximation rather than a
    replacement for rerunning calibration.
    """

    try:
        q = float(current_q_floor)
        n_current = float(current_null_pool_size)
        n_target = float(target_null_pool_size)
    except (TypeError, ValueError):
        return float("nan")
    if not (
        np.isfinite(q)
        and np.isfinite(n_current)
        and np.isfinite(n_target)
        and 0.0 <= q <= 1.0
        and n_current >= 0
        and n_target >= 0
    ):
        return float("nan")
    return float(q * (np.floor(n_current) + 1.0) / (np.floor(n_target) + 1.0))


def required_null_pool_size_for_q_floor(
    current_q_floor: float,
    current_null_pool_size: int | float,
    target_q_floor: float,
) -> int:
    """Null pool size needed to project the empirical q-floor at or below target."""

    try:
        q = float(current_q_floor)
        n_current = float(current_null_pool_size)
        target = float(target_q_floor)
    except (TypeError, ValueError):
        return -1
    if not (
        np.isfinite(q)
        and np.isfinite(n_current)
        and np.isfinite(target)
        and 0.0 <= q <= 1.0
        and n_current >= 0
        and 0.0 < target <= 1.0
    ):
        return -1
    required = np.ceil(q * (np.floor(n_current) + 1.0) / target - 1.0)
    return int(max(0, required))


def two_sided_p_from_z(z_vals) -> np.ndarray:
    """Two-sided normal p-values from z-scores using survival tails."""

    z = _as_float_array(z_vals)
    out = np.full(z.shape, np.nan, dtype=float)
    valid = np.isfinite(z)
    if np.any(valid):
        out[valid] = np.minimum(1.0, 2.0 * stats.norm.sf(np.abs(z[valid])))
    return out


def mannwhitneyu_greater(x, y) -> dict[str, float | int]:
    """One-sided Mann-Whitney U test for finite ``x > y``.

    Non-finite values are dropped. If either finite group is empty, the
    statistic and p-value are returned as NaN with the finite group sizes.
    """

    x_arr = _as_float_array(x).reshape(-1)
    y_arr = _as_float_array(y).reshape(-1)
    x_arr = x_arr[np.isfinite(x_arr)]
    y_arr = y_arr[np.isfinite(y_arr)]
    if x_arr.size == 0 or y_arr.size == 0:
        return {
            "u": float("nan"),
            "p": float("nan"),
            "n_x": int(x_arr.size),
            "n_y": int(y_arr.size),
            "median_x": float("nan"),
            "median_y": float("nan"),
        }
    res = stats.mannwhitneyu(x_arr, y_arr, alternative="greater")
    return {
        "u": float(res.statistic),
        "p": float(res.pvalue),
        "n_x": int(x_arr.size),
        "n_y": int(y_arr.size),
        "median_x": float(np.median(x_arr)),
        "median_y": float(np.median(y_arr)),
    }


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


def rank_inverse_normal(
    values, mask: np.ndarray | None = None, offset: float = 0.375
) -> np.ndarray:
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
