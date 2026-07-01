"""Node-test calibration and metrics helpers for concat_results."""

from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from orthoglmm.concat_inference import _finite_numeric_array
from orthoglmm.concat_main import _iso_eval
from orthoglmm.statistics import (
    bh_fdr,
    lambda_gc_from_z,
    mid_p_lower_array,
    storey_qvalues,
    valid_p_mask,
)


def _add_node_bayes_and_abf(nodes_df: pd.DataFrame) -> None:
    if "clade_bayes_p" in nodes_df.columns:
        p = pd.to_numeric(nodes_df["clade_bayes_p"], errors="coerce").to_numpy(
            dtype=float
        )
        nodes_df["fdr_bh"] = bh_fdr(p)
        nodes_df["q_storey"] = storey_qvalues(p)

    try:
        se_node = (nodes_df["clade_ci_high"] - nodes_df["clade_ci_low"]) / (2 * 1.96)
        z_node = nodes_df["clade_effect"] / se_node.replace(0, np.nan)
        nodes_df["z_wald"] = z_node
        W = 2.0**2
        V = se_node**2
        r = V / (V + W)
        nodes_df["abf_log10"] = 0.5 * np.log10(r) + 0.5 * (
            np.log(np.e) / np.log(10)
        ) * (z_node**2 * (1 - r))
    except Exception as exc:
        warnings.warn(f"Could not compute node ABF diagnostics: {exc}", RuntimeWarning)


def _node_iso_row_p(row, mapping: tuple[list[float], list[float]] | None) -> float:
    z = row.get("clade_z_beta")
    if z is None or not np.isfinite(z):
        try:
            z = abs(float(row.get("clade_effect"))) / max(
                float(
                    (row.get("clade_ci_high") - row.get("clade_ci_low")) / (2 * 1.96)
                ),
                1e-8,
            )
        except (TypeError, ValueError, ZeroDivisionError):
            z = None
    if z is None or not np.isfinite(z):
        return np.nan
    val = _iso_eval(float(z), mapping)
    return val if val is not None else np.nan


def _apply_node_isotonic_calibrator(
    nodes_df: pd.DataFrame, node_calibrator: str | None
) -> None:
    try:
        mapping = _load_node_isotonic_mapping(node_calibrator)
        if mapping is None:
            return
        nodes_df["clade_p_calibrated_iso"] = nodes_df.apply(
            lambda row: _node_iso_row_p(row, mapping), axis=1
        )
        p_emp = pd.to_numeric(
            nodes_df["clade_p_calibrated_iso"], errors="coerce"
        ).to_numpy(dtype=float)
        nodes_df["iso_fdr_bh"] = bh_fdr(p_emp)
    except Exception as exc:
        warnings.warn(
            f"Could not apply node isotonic calibration: {exc}", RuntimeWarning
        )


def _load_node_isotonic_mapping(
    node_calibrator: str | None,
) -> tuple[list[float], list[float]] | None:
    if not node_calibrator or not os.path.exists(node_calibrator):
        return None
    with open(node_calibrator, "r", encoding="utf-8") as fh:
        return _node_isotonic_mapping_from_payload(json.load(fh))


def _node_isotonic_mapping_from_payload(
    payload: dict,
) -> tuple[list[float], list[float]] | None:
    node_map = payload.get("node") or {}
    xs = _float_values(node_map.get("z", []) or [])
    ys = _float_values(node_map.get("p", []) or [])
    if not xs or not ys or len(xs) != len(ys):
        return None
    return xs, ys


def _float_values(values) -> list[float]:
    return [float(value) for value in values]


def _iter_node_null_pvalues(recs: list):
    for rec in recs:
        yield from _node_null_pvalues_for_record(rec)


def _node_null_pvalues_for_record(rec) -> list:
    return (rec.get("node_canary_null") or {}).get("pvals") or []


def _pooled_node_null_pvalues(recs: list) -> np.ndarray:
    raw_values = list(_iter_node_null_pvalues(recs))
    pooled_null_arr = pd.to_numeric(pd.Series(raw_values), errors="coerce").to_numpy(
        dtype=float
    )
    return pooled_null_arr[valid_p_mask(pooled_null_arr)]


def _add_node_empirical_outputs(nodes_df: pd.DataFrame, recs: list) -> None:
    try:
        pooled_null = _pooled_node_null_pvalues(recs)
        if len(pooled_null) == 0 or "clade_bayes_p" not in nodes_df.columns:
            return
        pobs = pd.to_numeric(nodes_df["clade_bayes_p"], errors="coerce").to_numpy(
            dtype=float
        )
        emp = mid_p_lower_array(pobs, pooled_null)
        emp[~valid_p_mask(pobs)] = np.nan
        nodes_df["clade_p_empirical"] = emp
        p_emp = pd.to_numeric(nodes_df["clade_p_empirical"], errors="coerce").to_numpy(
            dtype=float
        )
        nodes_df["emp_fdr_bh"] = bh_fdr(p_emp)
        nodes_df["emp_q_storey"] = storey_qvalues(p_emp)
        neglog_emp = -np.log10(
            np.clip(nodes_df["clade_p_empirical"].astype(float), 1e-300, 1)
        )
        neglog_bayes = -np.log10(
            np.clip(nodes_df["clade_bayes_p"].astype(float), 1e-300, 1)
        )
        neglog = np.where(np.isfinite(neglog_emp), neglog_emp, neglog_bayes)
        abf = nodes_df.get("abf_log10", pd.Series(np.zeros(len(nodes_df))))
        eff_abs = np.abs(nodes_df["clade_effect"].astype(float))
        nodes_df["priority"] = neglog + 0.5 * abf + 0.1 * eff_abs
    except Exception as exc:
        warnings.warn(
            f"Could not compute empirical node p-values: {exc}", RuntimeWarning
        )


def _process_nodes_df(
    node_rows: list[dict], recs: list, *, args: argparse.Namespace
) -> pd.DataFrame:
    if not node_rows:
        return pd.DataFrame()
    nodes_df = pd.DataFrame(node_rows)
    try:
        _add_node_bayes_and_abf(nodes_df)
        _apply_node_isotonic_calibrator(nodes_df, args.node_calibrator)
        _add_node_empirical_outputs(nodes_df, recs)
    except Exception as exc:
        warnings.warn(
            f"Could not compute node statistical outputs: {exc}", RuntimeWarning
        )
    nodes_df.to_csv(args.nodes_csv, index=False)
    return nodes_df


def _append_node_lambda(
    lambda_df: pd.DataFrame, nodes_df: pd.DataFrame, metrics_csv: str
) -> None:
    try:
        z = None
        if "z_wald" in nodes_df.columns:
            z = _finite_numeric_array(nodes_df["z_wald"])
        if (z is None or z.size == 0) and "clade_z_beta" in nodes_df.columns:
            z = _finite_numeric_array(nodes_df["clade_z_beta"])
        if z is not None and z.size > 0:
            extra = pd.DataFrame(
                [
                    {
                        "test": "node_tests",
                        "lambda_gc": lambda_gc_from_z(z),
                        "n": int(len(z)),
                    }
                ]
            )
            pd.concat([lambda_df, extra], ignore_index=True).to_csv(
                metrics_csv, index=False
            )
    except Exception as exc:
        warnings.warn(f"Could not append node lambda metric: {exc}", RuntimeWarning)
