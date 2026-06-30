"""P-value augmentation helpers for calibrated result tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.calibrate_io import read_solver_null_shard, validate_solver_null_shard
from orthoglmm.statistics import bh_fdr, mid_p_from_abs


PVAL_ADD_COLUMNS = [
    "pval_adds_version",
    "score_beta",
    "score_se",
    "score_z",
    "score_p_asymptotic",
    "score_status",
    "score_p_empirical",
    "score_q_empirical",
    "score_null_pool_size",
    "score_empirical_status",
    "score_p_spa",
    "score_spa_status",
    "score_spa_iterations",
    "p_tail_extrapolated",
    "tail_fit_status",
    "tail_fit_n_exceedances",
    "tail_fit_threshold_abs_z",
    "rank_abs_z",
    "rank_score_p_asymptotic",
    "rank_score_p_spa",
    "rank_score_p_empirical",
    "rank_tail_extrapolated",
    "rank_empirical_then_abs_z",
]


@dataclass(frozen=True)
class TailFit:
    status: str
    n_tail: int
    threshold: float
    params: tuple[float, float, float] | None
    tail_fraction: float


def empty_pval_add_columns(out: pd.DataFrame) -> pd.DataFrame:
    out["pval_adds_version"] = "v1"
    for col in [
        "score_beta",
        "score_se",
        "score_z",
        "score_p_asymptotic",
        "score_p_empirical",
        "score_q_empirical",
        "score_null_pool_size",
        "score_p_spa",
        "score_spa_iterations",
        "p_tail_extrapolated",
        "tail_fit_n_exceedances",
        "tail_fit_threshold_abs_z",
    ]:
        out[col] = np.nan
    out["score_status"] = "not_computed"
    out["score_empirical_status"] = "not_computed"
    out["score_spa_status"] = "not_computed"
    out["tail_fit_status"] = "not_computed"
    return out


def load_solver_null_pools_for_column(
    paths: list[Path],
    expected_hash: str | set[str] | list[str],
    *,
    column: str,
    expected_compatibility_hash: str | set[str] | list[str] | None = None,
) -> dict[str, dict[str, list[float]]] | None:
    pools: dict[str, dict[str, list[float]]] = {
        "presence_absence": {},
        "copy_number": {},
    }
    found = False
    for path in paths:
        sub = read_solver_null_shard(path)
        validate_solver_null_shard(
            sub, path, expected_hash, expected_compatibility_hash
        )
        if column not in sub.columns:
            continue
        found = True
        for row in sub.itertuples(index=False):
            mode = str(getattr(row, "mode"))
            bin_id = str(getattr(row, "bin_id"))
            value = float(getattr(row, column))
            if np.isfinite(value):
                pools.setdefault(mode, {}).setdefault(bin_id, []).append(value)
    return pools if found else None


def flatten_mode_null_pool(
    bin_pools: dict[str, dict[str, list[float]]], mode_name: str
) -> np.ndarray:
    return np.asarray(
        [z for vals in bin_pools.get(mode_name, {}).values() for z in vals],
        dtype=float,
    )


def pool_for_calibration_row(
    pools: dict[str, dict[str, list[float]]] | None,
    mode_name: str,
    calibration_bin: object,
) -> np.ndarray:
    if pools is None:
        return np.asarray([], dtype=float)
    mode_pools = pools.get(str(mode_name), {})
    label = "" if pd.isna(calibration_bin) else str(calibration_bin)
    if label == "global":
        return np.asarray(mode_pools.get("global", []), dtype=float)
    if "global_fallback" in label or label.endswith(":global"):
        return flatten_mode_null_pool(pools, str(mode_name))
    prefix = f"{mode_name}:"
    if label.startswith(prefix):
        bin_id = label[len(prefix) :].split(":", 1)[0]
        return np.asarray(mode_pools.get(bin_id, []), dtype=float)
    if label in mode_pools:
        return np.asarray(mode_pools.get(label, []), dtype=float)
    return flatten_mode_null_pool(pools, str(mode_name))


def apply_score_empirical_fields(
    out: pd.DataFrame,
    *,
    score_pools: dict[str, dict[str, list[float]]] | None,
) -> pd.DataFrame:
    if score_pools is None:
        out["score_empirical_status"] = "null_score_missing"
        return out
    p_emp = np.full(len(out), np.nan, dtype=float)
    pool_sizes = np.zeros(len(out), dtype=float)
    statuses = np.full(len(out), "null_score_missing", dtype=object)
    for pos, row in enumerate(out.itertuples(index=False)):
        obs = float(getattr(row, "score_z", np.nan))
        mode_name = str(getattr(row, "test_mode"))
        cal_bin = getattr(row, "calibration_bin", "")
        pool = pool_for_calibration_row(score_pools, mode_name, cal_bin)
        pool = pool[np.isfinite(pool)]
        pool_sizes[pos] = float(pool.size)
        if not np.isfinite(obs):
            statuses[pos] = "score_missing"
        elif pool.size == 0:
            statuses[pos] = "null_score_missing"
        else:
            p_emp[pos] = mid_p_from_abs(obs, pool)
            statuses[pos] = "ok"
    out["score_p_empirical"] = p_emp
    out["score_null_pool_size"] = pool_sizes
    out["score_empirical_status"] = statuses
    q_emp = np.full(len(out), np.nan, dtype=float)
    ok = statuses == "ok"
    if np.any(ok):
        q_emp[ok] = bh_fdr(p_emp[ok])
    out["score_q_empirical"] = q_emp
    return out


def fit_tail_model(null_pool: np.ndarray) -> TailFit:
    abs_pool = np.abs(np.asarray(null_pool, dtype=float))
    abs_pool = abs_pool[np.isfinite(abs_pool)]
    if abs_pool.size < 1000:
        return TailFit("insufficient_null_pool", 0, np.nan, None, np.nan)
    threshold = float(np.quantile(abs_pool, 0.95))
    exceed = abs_pool[abs_pool > threshold] - threshold
    if exceed.size < 100:
        return TailFit(
            "insufficient_tail_exceedances", int(exceed.size), threshold, None, np.nan
        )
    try:
        from scipy.stats import genpareto

        shape, loc, scale = genpareto.fit(exceed, floc=0.0)
        if not np.isfinite(scale) or scale <= 0:
            return TailFit("tail_fit_failed", int(exceed.size), threshold, None, np.nan)
        return TailFit(
            "ok_gpd_95pct",
            int(exceed.size),
            threshold,
            (float(shape), float(loc), float(scale)),
            float(exceed.size / abs_pool.size),
        )
    except Exception:
        return TailFit("tail_fit_failed", int(exceed.size), threshold, None, np.nan)


def tail_extrapolated_p(
    abs_obs: float, null_pool: np.ndarray
) -> tuple[float, str, int, float]:
    fit = fit_tail_model(null_pool)
    p_val, status = apply_tail_model(abs_obs, fit)
    return p_val, status, fit.n_tail, fit.threshold


def apply_tail_model(abs_obs: float, fit: TailFit) -> tuple[float, str]:
    if fit.status != "ok_gpd_95pct":
        return np.nan, fit.status
    if not np.isfinite(abs_obs):
        return np.nan, "observed_stat_missing"
    if abs_obs <= fit.threshold:
        return np.nan, "below_tail_threshold"
    from scipy.stats import genpareto

    shape, loc, scale = fit.params or (np.nan, np.nan, np.nan)
    p_val = fit.tail_fraction * genpareto.sf(
        abs_obs - fit.threshold, shape, loc=loc, scale=scale
    )
    return float(min(max(p_val, np.nextafter(0.0, 1.0)), 1.0)), "ok_gpd_95pct"


def apply_tail_fields(
    out: pd.DataFrame,
    *,
    z_pools: dict[str, dict[str, list[float]]] | None,
) -> pd.DataFrame:
    p_tail = np.full(len(out), np.nan, dtype=float)
    statuses = np.full(len(out), "null_pool_missing", dtype=object)
    n_exceed = np.full(len(out), np.nan, dtype=float)
    thresholds = np.full(len(out), np.nan, dtype=float)
    model_cache: dict[tuple[str, str], TailFit] = {}
    for pos, row in enumerate(out.itertuples(index=False)):
        mode_name = str(getattr(row, "test_mode"))
        cal_bin = getattr(row, "calibration_bin", "")
        obs = abs(float(getattr(row, "z_score", np.nan)))
        label = "" if pd.isna(cal_bin) else str(cal_bin)
        key = (mode_name, label)
        if key not in model_cache:
            pool = pool_for_calibration_row(z_pools, mode_name, cal_bin)
            model_cache[key] = fit_tail_model(pool)
        fit = model_cache[key]
        p_val, status = apply_tail_model(obs, fit)
        p_tail[pos] = p_val
        statuses[pos] = status
        n_exceed[pos] = float(fit.n_tail) if fit.n_tail else np.nan
        thresholds[pos] = fit.threshold
    out["p_tail_extrapolated"] = p_tail
    out["tail_fit_status"] = statuses
    out["tail_fit_n_exceedances"] = n_exceed
    out["tail_fit_threshold_abs_z"] = thresholds
    return out
