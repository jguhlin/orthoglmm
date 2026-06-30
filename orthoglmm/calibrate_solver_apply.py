"""Apply solver-null pools to genome-wide calibration rows."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from orthoglmm.calibrate_pvals import flatten_mode_null_pool
from orthoglmm.calibrate_results import result_testable_mask
from orthoglmm.calibrate_state import mode_uses_global_solver_pool
from orthoglmm.calibrate_solver_tasks import selected_solver_og_count_for_mode
from orthoglmm.statistics import lambda_gc_from_p, lambda_gc_from_z, mid_p_from_abs


def init_solver_calibration_columns(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    out_df = df.copy()
    out_df["calibration_bin"] = None
    out_df["calibration_null_pool_size"] = 0
    out_df["calibration_null_scheme"] = state["resolved_scheme"]
    out_df["calibration_null_binning"] = state["resolved_binning"]
    return out_df


def mark_not_testable_calibration(
    out_df: pd.DataFrame, sub: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    mask = result_testable_mask(sub)
    not_testable = sub.index[~mask.to_numpy()]
    if len(not_testable):
        out_df.loc[not_testable, "p_val_calibrated"] = 1.0
        out_df.loc[not_testable, "calibration_bin"] = "not_testable"
        out_df.loc[not_testable, "calibration_null_pool_size"] = 0
    return sub.loc[mask], int(len(not_testable))


def solver_pool_payload_common(
    payload: dict,
    *,
    args: argparse.Namespace,
    state: dict,
    lambda_gc: float,
    lambda_gc_cal: float,
) -> dict:
    payload.update(
        {
            "solver_null_scheme": args.solver_null_scheme,
            "solver_null_scheme_resolved": state["resolved_scheme"],
            "solver_null_binning": state["resolved_binning"],
            "solver_null_perms": args.solver_null_perms,
            "lambda_gc": lambda_gc,
            "lambda_gc_raw": lambda_gc,
            "lambda_gc_calibrated": lambda_gc_cal,
        }
    )
    return payload


def calibrate_global_solver_pool(
    obs_z: np.ndarray,
    null_pool: np.ndarray,
    *,
    args: argparse.Namespace,
    state: dict,
    mode_name: str,
    calibrate_mode_from_pooled_null,
) -> tuple[np.ndarray, dict, float, float]:
    lambda_gc = lambda_gc_from_z(obs_z)
    p_cal, payload = calibrate_mode_from_pooled_null(
        obs_z, null_pool, min_pool=args.solver_null_min_pool
    )
    lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
    solver_pool_payload_common(
        payload,
        args=args,
        state=state,
        lambda_gc=lambda_gc,
        lambda_gc_cal=lambda_gc_cal,
    )
    payload["solver_null_ogs"] = selected_solver_og_count_for_mode(state, mode_name)
    if payload["solver_null_ogs"] == 0 and state.get("resolved_binning") == "global":
        payload["solver_null_ogs"] = len(state.get("selected_ogs", []))
    return p_cal, payload, lambda_gc, lambda_gc_cal


def calibrate_binned_solver_rows(
    sub: pd.DataFrame,
    *,
    mode_name: str,
    mode_meta: dict[str, dict],
    bin_pools: dict[str, dict[str, list[float]]],
    min_pool: int,
) -> tuple[np.ndarray, list[str], list[int], int, int, np.ndarray]:
    obs_z = sub["z_score"].to_numpy(dtype=float)
    p_cal = np.full(obs_z.shape, np.nan, dtype=float)
    row_bins: list[str] = []
    row_pool_sizes: list[int] = []
    fallback_count = 0
    unavailable_count = 0
    global_pool = flatten_mode_null_pool(bin_pools, mode_name)
    for pos, (_, row) in enumerate(sub.iterrows()):
        pool, label = _pool_for_binned_row(
            row=row,
            mode_name=mode_name,
            mode_meta=mode_meta,
            bin_pools=bin_pools,
            global_pool=global_pool,
            min_pool=min_pool,
        )
        row_bins.append(label)
        row_pool_sizes.append(int(pool.size))
        if label.endswith(":global_fallback"):
            fallback_count += 1
        elif label == "unavailable" or label.endswith(":unavailable"):
            unavailable_count += 1
            continue
        p_cal[pos] = mid_p_from_abs(float(row["z_score"]), pool)
    return (
        p_cal,
        row_bins,
        row_pool_sizes,
        fallback_count,
        unavailable_count,
        global_pool,
    )


def _pool_for_binned_row(
    *,
    row: pd.Series,
    mode_name: str,
    mode_meta: dict[str, dict],
    bin_pools: dict[str, dict[str, list[float]]],
    global_pool: np.ndarray,
    min_pool: int,
) -> tuple[np.ndarray, str]:
    og_id = str(row["orthogroup_id"])
    bin_id = mode_meta.get(mode_name, {}).get(og_id, {}).get("bin")
    if bin_id is None:
        return np.asarray([], dtype=float), "unavailable"
    bin_pool = np.asarray(bin_pools.get(mode_name, {}).get(str(bin_id), []), dtype=float)
    if bin_pool.size >= min_pool:
        return bin_pool, f"{mode_name}:{bin_id}"
    if global_pool.size >= min_pool:
        return global_pool, f"{mode_name}:{bin_id}:global_fallback"
    return bin_pool, f"{mode_name}:{bin_id}:unavailable"


def binned_solver_pool_payload(
    *,
    args: argparse.Namespace,
    state: dict,
    mode_name: str,
    selected_by_mode: dict[str, dict[str, list[str]]],
    bin_payload: dict[str, object],
    bin_pools: dict[str, dict[str, list[float]]],
    global_pool: np.ndarray,
    fallback_count: int,
    unavailable_count: int,
    lambda_gc: float,
    lambda_gc_cal: float,
) -> dict:
    payload = {
        "mode": "solver_permutation_binned_empirical",
        "z_input": "abs_z_score",
        "null_pool_size": int(global_pool.size),
        "z": [],
        "p": [],
        "solver_null_ogs": int(
            sum(len(v) for v in selected_by_mode.get(mode_name, {}).values())
        ),
        "solver_reps_per_bin": args.solver_reps_per_bin,
        "solver_representative_min_raw_p": args.solver_representative_min_raw_p,
        "bin_edges": bin_payload.get(mode_name, {}),
        "bins": {
            bin_id: {
                "representative_ogs": selected_by_mode.get(mode_name, {}).get(
                    bin_id, []
                ),
                "null_pool_size": int(len(vals)),
            }
            for bin_id, vals in sorted(bin_pools.get(mode_name, {}).items())
        },
        "global_fallback_rows": int(fallback_count),
        "unavailable_rows": int(unavailable_count),
        "min_p_resolution": float(
            1.0
            / (
                1.0
                + max(
                    [len(vals) for vals in bin_pools.get(mode_name, {}).values()]
                    or [0]
                )
            )
        ),
    }
    return solver_pool_payload_common(
        payload,
        args=args,
        state=state,
        lambda_gc=lambda_gc,
        lambda_gc_cal=lambda_gc_cal,
    )


def apply_solver_pools_to_df(
    df: pd.DataFrame,
    args: argparse.Namespace,
    state: dict,
    bin_pools: dict[str, dict[str, list[float]]],
    *,
    calibrate_mode_from_pooled_null,
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, float], dict[str, float], float]:
    out_df = init_solver_calibration_columns(df, state)
    mode_payload: dict[str, dict] = {}
    lambda_raw_map: dict[str, float] = {}
    lambda_cal_map: dict[str, float] = {}

    resolved_binning = str(state["resolved_binning"])
    mode_meta = state.get("mode_meta", {})
    bin_payload = state.get("bin_payload", {})
    selected_by_mode = state.get("selected_by_mode", {})

    for mode_name, sub in out_df.groupby("test_mode"):
        sub_testable, not_testable_count = mark_not_testable_calibration(out_df, sub)
        if mode_uses_global_solver_pool(resolved_binning, mode_name):
            _apply_global_solver_pool(
                out_df=out_df,
                sub_testable=sub_testable,
                mode_name=mode_name,
                args=args,
                state=state,
                bin_pools=bin_pools,
                resolved_binning=resolved_binning,
                not_testable_count=not_testable_count,
                calibrate_mode_from_pooled_null=calibrate_mode_from_pooled_null,
                mode_payload=mode_payload,
                lambda_raw_map=lambda_raw_map,
                lambda_cal_map=lambda_cal_map,
            )
            continue
        _apply_binned_solver_pool(
            out_df=out_df,
            sub_testable=sub_testable,
            mode_name=mode_name,
            args=args,
            state=state,
            mode_meta=mode_meta,
            bin_payload=bin_payload,
            selected_by_mode=selected_by_mode,
            bin_pools=bin_pools,
            not_testable_count=not_testable_count,
            mode_payload=mode_payload,
            lambda_raw_map=lambda_raw_map,
            lambda_cal_map=lambda_cal_map,
        )
    return out_df, mode_payload, lambda_raw_map, lambda_cal_map, float(state["lam_hat"])


def _apply_global_solver_pool(
    *,
    out_df: pd.DataFrame,
    sub_testable: pd.DataFrame,
    mode_name: str,
    args: argparse.Namespace,
    state: dict,
    bin_pools: dict[str, dict[str, list[float]]],
    resolved_binning: str,
    not_testable_count: int,
    calibrate_mode_from_pooled_null,
    mode_payload: dict[str, dict],
    lambda_raw_map: dict[str, float],
    lambda_cal_map: dict[str, float],
) -> None:
    obs_z = sub_testable["z_score"].to_numpy(dtype=float)
    null_pool = (
        np.asarray(bin_pools.get(mode_name, {}).get("global", []), dtype=float)
        if resolved_binning == "global"
        else flatten_mode_null_pool(bin_pools, mode_name)
    )
    p_cal, payload, lambda_gc, lambda_gc_cal = calibrate_global_solver_pool(
        obs_z,
        null_pool,
        args=args,
        state=state,
        mode_name=mode_name,
        calibrate_mode_from_pooled_null=calibrate_mode_from_pooled_null,
    )
    out_df.loc[sub_testable.index, "p_val_calibrated"] = p_cal
    out_df.loc[sub_testable.index, "calibration_bin"] = (
        "global" if resolved_binning == "global" else f"{mode_name}:global"
    )
    out_df.loc[sub_testable.index, "calibration_null_pool_size"] = int(null_pool.size)
    payload["mode_null_binning"] = "global"
    payload["not_testable_rows"] = not_testable_count
    if resolved_binning == "hybrid":
        payload["source_bins"] = {
            bin_id: int(len(vals))
            for bin_id, vals in sorted(bin_pools.get(mode_name, {}).items())
        }
    lambda_raw_map[mode_name] = lambda_gc
    lambda_cal_map[mode_name] = lambda_gc_cal
    mode_payload[mode_name] = payload


def _apply_binned_solver_pool(
    *,
    out_df: pd.DataFrame,
    sub_testable: pd.DataFrame,
    mode_name: str,
    args: argparse.Namespace,
    state: dict,
    mode_meta: dict[str, dict],
    bin_payload: dict[str, object],
    selected_by_mode: dict[str, dict[str, list[str]]],
    bin_pools: dict[str, dict[str, list[float]]],
    not_testable_count: int,
    mode_payload: dict[str, dict],
    lambda_raw_map: dict[str, float],
    lambda_cal_map: dict[str, float],
) -> None:
    obs_z = sub_testable["z_score"].to_numpy(dtype=float)
    lambda_gc = lambda_gc_from_z(obs_z)
    lambda_raw_map[mode_name] = lambda_gc
    (
        p_cal,
        row_bins,
        row_pool_sizes,
        fallback_count,
        unavailable_count,
        global_pool,
    ) = calibrate_binned_solver_rows(
        sub_testable,
        mode_name=mode_name,
        mode_meta=mode_meta,
        bin_pools=bin_pools,
        min_pool=args.solver_null_min_pool,
    )
    out_df.loc[sub_testable.index, "p_val_calibrated"] = p_cal
    out_df.loc[sub_testable.index, "calibration_bin"] = row_bins
    out_df.loc[sub_testable.index, "calibration_null_pool_size"] = row_pool_sizes
    lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
    payload = binned_solver_pool_payload(
        args=args,
        state=state,
        mode_name=mode_name,
        selected_by_mode=selected_by_mode,
        bin_payload=bin_payload,
        bin_pools=bin_pools,
        global_pool=global_pool,
        fallback_count=fallback_count,
        unavailable_count=unavailable_count,
        lambda_gc=lambda_gc,
        lambda_gc_cal=lambda_gc_cal,
    )
    payload["mode_null_binning"] = "matched"
    payload["not_testable_rows"] = not_testable_count
    lambda_cal_map[mode_name] = lambda_gc_cal
    mode_payload[mode_name] = payload
