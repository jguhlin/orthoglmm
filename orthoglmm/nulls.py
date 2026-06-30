"""Null simulation and calibration utilities for OrthoGLMM v2.

Implements the Phase 2 checklist from UPGRADE.md: Pagel's lambda estimation,
lambda-matched null simulation, and isotonic calibration helpers.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Iterable, List, Dict

import jax
import jax.numpy as jnp
import numpy as np
from jax import random as jrandom
from scipy import optimize

from orthoglmm.statistics import mid_p_upper as _statistics_mid_p_upper
from orthoglmm.statistics import mid_p_upper_array


# ---------------------------------------------------------------------------
# Lambda estimation
# ---------------------------------------------------------------------------


def build_null_covariance(
    phylo_cov: np.ndarray, lambda_val: float, jitter: float = 1e-6
) -> np.ndarray:
    """Blend a phylogenetic covariance matrix with identity using Pagel's lambda."""

    lam = float(np.clip(lambda_val, 0.0, 1.0))
    P = np.asarray(phylo_cov, dtype=float)
    eye = np.eye(P.shape[0])
    return lam * P + (1.0 - lam) * eye + jitter * eye


def lambda_loss(
    lambda_val: float, trait: np.ndarray, phylo_cov: np.ndarray, jitter: float = 1e-6
) -> float:
    """Negative log-likelihood of a trait under MVN(0, V_lambda).

    Used as the objective for ``estimate_pagels_lambda``.
    """

    lam = float(np.clip(lambda_val, 0.0, 1.0))
    y = np.asarray(trait, dtype=float).reshape(-1)
    V = build_null_covariance(phylo_cov, lam, jitter=jitter)
    try:
        L = np.linalg.cholesky(V)
    except np.linalg.LinAlgError:
        return math.inf
    alpha = np.linalg.solve(L, y)
    n = y.shape[0]
    nll = 0.5 * (
        alpha @ alpha + 2.0 * np.sum(np.log(np.diag(L))) + n * math.log(2.0 * math.pi)
    )
    return float(nll)


def estimate_pagels_lambda(
    trait: np.ndarray, phylo_cov: np.ndarray
) -> Tuple[float, optimize.OptimizeResult]:
    """Estimate Pagel's lambda via bounded scalar minimization in [0, 1]."""

    obj = lambda lam: lambda_loss(lam, trait, phylo_cov)
    res = optimize.minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    lam_hat = float(np.clip(res.x if res.success else 0.0, 0.0, 1.0))
    return lam_hat, res


# ---------------------------------------------------------------------------
# Lambda-matched null simulations (JAX)
# ---------------------------------------------------------------------------


def _jax_covariance_dtype():
    return jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32


def simulate_lambda_nulls(
    key: jrandom.PRNGKey, n_sims: int, cov_matrix: np.ndarray, lambda_val: float
) -> jnp.ndarray:
    """Simulate MVN(0, V_lambda) phenotypes using JAX for speed."""

    V_mod = build_null_covariance(cov_matrix, lambda_val, jitter=1e-6)
    V_jax = jnp.asarray(V_mod, dtype=_jax_covariance_dtype())
    L = jnp.linalg.cholesky(V_jax)
    n_species = V_jax.shape[0]
    z = jrandom.normal(key, (n_species, n_sims))
    return L @ z


def is_binary_trait(trait: np.ndarray) -> bool:
    """Return True when finite trait values are exactly binary 0/1."""

    y = np.asarray(trait, dtype=float).reshape(-1)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return False
    vals = set(np.unique(y).tolist())
    return vals.issubset({0.0, 1.0}) and len(vals) <= 2


def simulate_liability_threshold_nulls(
    observed_trait: np.ndarray,
    phylo_cov: np.ndarray,
    lambda_val: float,
    n_sims: int,
    rng: np.random.Generator,
    *,
    jitter: float = 1e-6,
) -> np.ndarray:
    """Draw binary liability-threshold null phenotypes.

    Each simulated phenotype has exactly the same number of cases as the
    observed binary trait. Case locations are assigned to the largest latent
    Gaussian liabilities drawn under the Pagel-lambda covariance.
    """

    y = np.asarray(observed_trait, dtype=float).reshape(-1)
    if not is_binary_trait(y):
        raise ValueError("Liability-threshold nulls require a binary 0/1 phenotype")
    n_cases = int(np.sum(y > 0.5))
    n = y.size
    if n_cases <= 0 or n_cases >= n:
        raise ValueError(
            "Liability-threshold nulls require at least one case and one control"
        )
    if n_sims <= 0:
        return np.empty((0, n), dtype=float)

    V = build_null_covariance(phylo_cov, lambda_val, jitter=jitter)
    L = np.linalg.cholesky(V)
    latent = rng.standard_normal((int(n_sims), n)) @ L.T
    out = np.zeros_like(latent, dtype=float)
    top_idx = np.argpartition(latent, kth=n - n_cases, axis=1)[:, -n_cases:]
    rows = np.arange(latent.shape[0])[:, None]
    out[rows, top_idx] = 1.0
    return out


def simulate_rank_matched_nulls(
    observed_trait: np.ndarray,
    phylo_cov: np.ndarray,
    lambda_val: float,
    n_sims: int,
    rng: np.random.Generator,
    *,
    jitter: float = 1e-6,
) -> np.ndarray:
    """Draw rank-matched Pagel null phenotypes preserving observed values."""

    y = np.asarray(observed_trait, dtype=float).reshape(-1)
    if not np.all(np.isfinite(y)):
        raise ValueError("Rank-matched nulls require finite observed phenotype values")
    n = y.size
    if n_sims <= 0:
        return np.empty((0, n), dtype=float)

    V = build_null_covariance(phylo_cov, lambda_val, jitter=jitter)
    L = np.linalg.cholesky(V)
    latent = rng.standard_normal((int(n_sims), n)) @ L.T
    sorted_values = np.sort(y)
    out = np.empty_like(latent, dtype=float)
    order = np.argsort(latent, axis=1)
    rows = np.arange(latent.shape[0])[:, None]
    out[rows, order] = sorted_values
    return out


# ---------------------------------------------------------------------------
# Isotonic calibration helpers
# ---------------------------------------------------------------------------


@dataclass
class IsotonicCalibrator:
    z: np.ndarray
    p: np.ndarray

    def apply(self, z_scores: np.ndarray) -> np.ndarray:
        return apply_isotonic_calibrator(z_scores, {"z": self.z, "p": self.p})


def fit_isotonic_calibrator(
    null_z: np.ndarray, real_z: np.ndarray
) -> IsotonicCalibrator:
    """Fit an upper-tail isotonic calibrator mapping z -> mid-P."""

    null_z = np.asarray(null_z, dtype=float)
    real_z = np.asarray(real_z, dtype=float)
    z_grid, p_grid = isotonic_decreasing_fit(real_z, _mid_p(real_z, null_z))
    return IsotonicCalibrator(z=z_grid, p=p_grid)


def _mid_p(obs: np.ndarray, pool: np.ndarray) -> np.ndarray:
    return mid_p_upper_array(obs, pool)


def apply_isotonic_calibrator(z_scores: np.ndarray, calibrator: dict) -> np.ndarray:
    """Map raw z-scores to calibrated p-values using a fitted calibrator."""

    if calibrator is None:
        return np.full_like(np.asarray(z_scores, dtype=float), np.nan)
    z_grid = np.asarray(calibrator.get("z"), dtype=float)
    p_grid = np.asarray(calibrator.get("p"), dtype=float)
    if z_grid.size == 0 or p_grid.size == 0:
        return np.full_like(np.asarray(z_scores, dtype=float), np.nan)
    z = np.asarray(z_scores, dtype=float)
    out = np.interp(z, z_grid, p_grid, left=p_grid[0], right=p_grid[-1])
    finite_p = p_grid[np.isfinite(p_grid)]
    if finite_p.size:
        out = np.clip(out, np.min(finite_p), np.max(finite_p))
    return out


def lambda_null_quantile(z_score: float, null_z: np.ndarray) -> float:
    """Return the upper-tail quantile of a z-score under the lambda null."""

    return mid_p_upper(z_score, null_z)


# ---------------------------------------------------------------------------
# Isotonic utilities & calibrator-from-null JSON helpers (single source)
# ---------------------------------------------------------------------------


def isotonic_decreasing_fit(
    x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool-Adjacent-Violators for non-increasing y(x) with x ascending.

    Returns (x_sorted_unique, y_fitted_step) compressed to breakpoints.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    v = -y.copy()
    w = np.ones_like(v)
    means: List[float] = []
    weights: List[float] = []
    for i in range(v.size):
        means.append(float(v[i]))
        weights.append(float(w[i]))
        while len(means) >= 2 and means[-2] > means[-1] + 1e-18:
            m2, m1 = means[-2], means[-1]
            w2, w1 = weights[-2], weights[-1]
            new_w = w1 + w2
            new_m = (w1 * m1 + w2 * m2) / new_w
            means[-2:] = [new_m]
            weights[-2:] = [new_w]
    y_fit = np.empty_like(y)
    idx = 0
    for m, ww in zip(means, weights):
        k = int(round(ww))
        y_fit[idx : idx + k] = -m
        idx += k
    xb: List[float] = []
    pb: List[float] = []
    last = None
    for xi, yi in zip(x, y_fit):
        if last is None or abs(yi - last) > 1e-15:
            xb.append(float(xi))
            pb.append(float(yi))
            last = float(yi)
    return np.array(xb, dtype=float), np.array(pb, dtype=float)


def mid_p_upper(obs: float, vals: Iterable[float]) -> float:
    """Upper-tail mid-p against a pool."""
    return _statistics_mid_p_upper(obs, vals)


def _read_null_json(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text())
    except Exception as exc:
        warnings.warn(
            f"Skipping unreadable null calibration file {path}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if not isinstance(obj, dict):
        warnings.warn(
            f"Skipping null calibration file {path}: expected a JSON object",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return obj


def _stat_pool(canary_null: dict, key: str) -> list[float]:
    values = canary_null.get(key) or []
    return [
        row.get("stat_z_beta")
        for row in values
        if isinstance(row, dict) and row.get("stat_z_beta") is not None
    ]


def _append_mid_p_pair(
    pairs: dict[str, list[tuple[float, float]]],
    key: str,
    z_obs: object,
    pool: Iterable[float],
) -> None:
    if z_obs is None:
        return
    p = mid_p_upper(float(z_obs), pool)
    if np.isfinite(p):
        pairs[key].append((float(z_obs), float(p)))


def collect_calibrator_pairs(
    null_dirs: Iterable[Path],
) -> Dict[str, List[Tuple[float, float]]]:
    """Collect (z_obs, mid-p) pairs from NULL_*.json files across dirs."""
    pairs = {"presence": [], "copynumber": []}
    files: List[Path] = []
    for d in null_dirs:
        files.extend(sorted(Path(d).glob("NULL_*.json")))
    if not files:
        return pairs
    for jf in files:
        obj = _read_null_json(jf)
        if obj is None:
            continue
        pres = obj.get("gene_presence_enrichment", {})
        can = obj.get("canary_null", {})
        _append_mid_p_pair(
            pairs, "presence", pres.get("stat_z_beta"), _stat_pool(can, "presence")
        )

        cop = obj.get("gene_copynumber_enrichment", {})
        _append_mid_p_pair(
            pairs,
            "copynumber",
            cop.get("stat_z_beta"),
            _stat_pool(can, "copynumber"),
        )
    return pairs


def build_calibrator_from_null_dirs(null_dirs: Iterable[Path]) -> dict:
    """Return calibrator JSON dict built from null-suite outputs."""
    pairs = collect_calibrator_pairs(null_dirs)
    out = {
        "stat": "z_beta",
        "tail": "upper",
        "source": [str(Path(p)) for p in null_dirs],
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "presence": None,
        "copynumber": None,
        "n_points": {k: len(v) for k, v in pairs.items()},
    }
    for key in ("presence", "copynumber"):
        if not pairs[key]:
            continue
        z, p = zip(*pairs[key])
        zb, pb = isotonic_decreasing_fit(np.array(z, float), np.array(p, float))
        out[key] = {"z": list(map(float, zb)), "p": list(map(float, pb))}
    return out
