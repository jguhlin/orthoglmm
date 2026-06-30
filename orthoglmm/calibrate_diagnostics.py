"""Diagnostic column assembly for calibrated result tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orthoglmm.calibrate_results import result_testable_mask
from orthoglmm.statistics import lambda_tail_from_chi2, lambda_tail_from_p, uniform_ks


def _tail90_from_chi2(chi2_vals: np.ndarray | pd.Series) -> float:
    return float(lambda_tail_from_chi2(chi2_vals, 0.10, empty=float("nan")))


def _tail90_from_p(pvals: np.ndarray | pd.Series) -> float:
    return float(lambda_tail_from_p(pvals, 0.10, empty=float("nan")))


def _add_mode_qc_columns(
    out: pd.DataFrame,
    *,
    ks_raw_map: dict[str, dict[str, float | int]],
    ks_cal_map: dict[str, dict[str, float | int]],
    lambda90_raw_map: dict[str, float],
    lambda90_cal_map: dict[str, float],
) -> pd.DataFrame:
    out["ks_d_raw"] = out["test_mode"].map(
        lambda mode: ks_raw_map.get(mode, {}).get("ks_d", np.nan)
    )
    out["ks_p_raw"] = out["test_mode"].map(
        lambda mode: ks_raw_map.get(mode, {}).get("ks_p", np.nan)
    )
    out["ks_n_raw"] = out["test_mode"].map(
        lambda mode: ks_raw_map.get(mode, {}).get("ks_n", 0)
    )
    out["ks_d_calibrated"] = out["test_mode"].map(
        lambda mode: ks_cal_map.get(mode, {}).get("ks_d", np.nan)
    )
    out["ks_p_calibrated"] = out["test_mode"].map(
        lambda mode: ks_cal_map.get(mode, {}).get("ks_p", np.nan)
    )
    out["ks_n_calibrated"] = out["test_mode"].map(
        lambda mode: ks_cal_map.get(mode, {}).get("ks_n", 0)
    )
    out["lambda_gc_90_raw"] = out["test_mode"].map(lambda90_raw_map)
    out["lambda_gc_90_calibrated"] = out["test_mode"].map(lambda90_cal_map)
    return out


def add_calibration_diagnostics(
    df: pd.DataFrame,
    mode_payload: dict[str, dict],
    lambda_raw_map: dict[str, float],
    lambda_cal_map: dict[str, float],
) -> pd.DataFrame:
    """Attach raw/calibrated p-value, lambda, KS, and tail diagnostics."""

    out = df.copy()
    if "wald_p" in out.columns:
        out["p_value_raw"] = out["wald_p"]
    elif "p_value" in out.columns:
        out["p_value_raw"] = out["p_value"]
    else:
        out["p_value_raw"] = np.nan
    out["p_value_calibrated"] = out["p_val_calibrated"]
    out["lambda_gc_raw"] = out["test_mode"].map(lambda_raw_map)
    out["lambda_gc_calibrated"] = out["test_mode"].map(lambda_cal_map)

    ks_raw_map: dict[str, dict[str, float | int]] = {}
    ks_cal_map: dict[str, dict[str, float | int]] = {}
    lambda90_raw_map: dict[str, float] = {}
    lambda90_cal_map: dict[str, float] = {}
    for mode_name, sub in out.groupby("test_mode"):
        testable_sub = sub.loc[result_testable_mask(sub)]
        raw_stats = uniform_ks(testable_sub["p_value_raw"])
        cal_stats = uniform_ks(testable_sub["p_value_calibrated"])
        if "z_score" in sub.columns:
            lambda90_raw = _tail90_from_chi2(
                testable_sub["z_score"].to_numpy(dtype=float) ** 2
            )
        else:
            lambda90_raw = _tail90_from_p(testable_sub["p_value_raw"])
        lambda90_cal = _tail90_from_p(testable_sub["p_value_calibrated"])

        ks_raw_map[mode_name] = raw_stats
        ks_cal_map[mode_name] = cal_stats
        lambda90_raw_map[mode_name] = lambda90_raw
        lambda90_cal_map[mode_name] = lambda90_cal

        payload = mode_payload.get(mode_name)
        if payload is not None:
            payload["not_testable_rows"] = int(len(sub) - len(testable_sub))
            payload["ks_d_raw"] = raw_stats["ks_d"]
            payload["ks_p_raw"] = raw_stats["ks_p"]
            payload["ks_n_raw"] = raw_stats["ks_n"]
            payload["ks_d_calibrated"] = cal_stats["ks_d"]
            payload["ks_p_calibrated"] = cal_stats["ks_p"]
            payload["ks_n_calibrated"] = cal_stats["ks_n"]
            payload["lambda_gc_90_raw"] = lambda90_raw
            payload["lambda_gc_90_calibrated"] = lambda90_cal

    return _add_mode_qc_columns(
        out,
        ks_raw_map=ks_raw_map,
        ks_cal_map=ks_cal_map,
        lambda90_raw_map=lambda90_raw_map,
        lambda90_cal_map=lambda90_cal_map,
    )
