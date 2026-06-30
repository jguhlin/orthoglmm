"""Isotonic and empirical null calibration helpers."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np

from orthoglmm.statistics import mid_p_upper as _statistics_mid_p_upper
from orthoglmm.statistics import mid_p_upper_array

CALIBRATOR_KEYS = ("presence", "copynumber")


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

    z = np.asarray(z_scores, dtype=float)
    if calibrator is None:
        return np.full_like(z, np.nan)
    z_grid = np.asarray(calibrator.get("z"), dtype=float)
    p_grid = np.asarray(calibrator.get("p"), dtype=float)
    if z_grid.size == 0 or p_grid.size == 0:
        return np.full_like(z, np.nan)
    out = np.interp(z, z_grid, p_grid, left=p_grid[0], right=p_grid[-1])
    finite_p = p_grid[np.isfinite(p_grid)]
    if finite_p.size:
        out = np.clip(out, np.min(finite_p), np.max(finite_p))
    return out


def lambda_null_quantile(z_score: float, null_z: np.ndarray) -> float:
    """Return the upper-tail quantile of a z-score under the lambda null."""

    return mid_p_upper(z_score, null_z)


def isotonic_decreasing_fit(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators fit for non-increasing y(x)."""

    x_sorted, y_sorted = _sort_fit_inputs(x, y)
    means, weights = _pav_non_decreasing(-y_sorted)
    y_fit = _expand_pav_fit(means, weights, y_sorted.shape)
    return _compress_isotonic_breakpoints(x_sorted, -y_fit)


def _sort_fit_inputs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    return x[order], y[order]


def _pav_non_decreasing(values: np.ndarray) -> tuple[list[float], list[float]]:
    means: list[float] = []
    weights: list[float] = []
    for value in values:
        means.append(float(value))
        weights.append(1.0)
        _merge_pav_violations(means, weights)
    return means, weights


def _merge_pav_violations(means: list[float], weights: list[float]) -> None:
    while len(means) >= 2 and means[-2] > means[-1] + 1e-18:
        right_mean = means.pop()
        left_mean = means.pop()
        right_weight = weights.pop()
        left_weight = weights.pop()
        new_weight = left_weight + right_weight
        means.append((left_weight * left_mean + right_weight * right_mean) / new_weight)
        weights.append(new_weight)


def _expand_pav_fit(
    means: list[float], weights: list[float], shape: tuple[int, ...]
) -> np.ndarray:
    fitted = np.empty(shape, dtype=float)
    offset = 0
    for mean, weight in zip(means, weights):
        block_size = int(round(weight))
        fitted[offset : offset + block_size] = mean
        offset += block_size
    return fitted


def _compress_isotonic_breakpoints(
    x_sorted: np.ndarray, y_fit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[float] = []
    ys: list[float] = []
    last_y: float | None = None
    for x_val, y_val in zip(x_sorted, y_fit):
        if last_y is None or abs(y_val - last_y) > 1e-15:
            xs.append(float(x_val))
            ys.append(float(y_val))
            last_y = float(y_val)
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def mid_p_upper(obs: float, vals: Iterable[float]) -> float:
    """Upper-tail mid-p against a pool."""

    return _statistics_mid_p_upper(obs, vals)


def collect_calibrator_pairs(
    null_dirs: Iterable[Path],
) -> dict[str, list[tuple[float, float]]]:
    """Collect (z_obs, mid-p) pairs from NULL_*.json files across dirs."""

    pairs: dict[str, list[tuple[float, float]]] = {key: [] for key in CALIBRATOR_KEYS}
    for json_file in _iter_null_json_files(null_dirs):
        obj = _read_null_json(json_file)
        if obj is None:
            continue
        _append_file_pairs(pairs, obj)
    return pairs


def _iter_null_json_files(null_dirs: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for directory in null_dirs:
        files.extend(sorted(Path(directory).glob("NULL_*.json")))
    return files


def _read_null_json(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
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


def _append_file_pairs(pairs: dict[str, list[tuple[float, float]]], obj: dict) -> None:
    canary_null = obj.get("canary_null", {})
    _append_mid_p_pair(
        pairs,
        "presence",
        obj.get("gene_presence_enrichment", {}).get("stat_z_beta"),
        _stat_pool(canary_null, "presence"),
    )
    _append_mid_p_pair(
        pairs,
        "copynumber",
        obj.get("gene_copynumber_enrichment", {}).get("stat_z_beta"),
        _stat_pool(canary_null, "copynumber"),
    )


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


def build_calibrator_from_null_dirs(null_dirs: Iterable[Path]) -> dict:
    """Return calibrator JSON dict built from null-suite outputs."""

    null_dirs = list(null_dirs)
    pairs = collect_calibrator_pairs(null_dirs)
    out = {
        "stat": "z_beta",
        "tail": "upper",
        "source": [str(Path(p)) for p in null_dirs],
        "created": datetime.now().isoformat(timespec="seconds"),
        "presence": None,
        "copynumber": None,
        "n_points": {key: len(values) for key, values in pairs.items()},
    }
    for key in CALIBRATOR_KEYS:
        out[key] = _fit_calibrator_payload(pairs[key])
    return out


def _fit_calibrator_payload(
    pairs: list[tuple[float, float]],
) -> dict[str, list[float]] | None:
    if not pairs:
        return None
    z_values, p_values = zip(*pairs)
    z_grid, p_grid = isotonic_decreasing_fit(
        np.array(z_values, dtype=float), np.array(p_values, dtype=float)
    )
    return {"z": list(map(float, z_grid)), "p": list(map(float, p_grid))}
