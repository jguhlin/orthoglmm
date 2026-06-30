"""Main-test empirical calibration and output helpers for concat_results."""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings

import numpy as np
import pandas as pd

from orthoglmm.concat_inference import add_inference_stats
from orthoglmm.statistics import bh_fdr, mid_p_lower, valid_p_mask


def _iso_eval(
    z: float, mapping: tuple[list[float], list[float]] | None
) -> float | None:
    if mapping is None:
        return None
    xs, ys = mapping
    if not xs:
        return None
    from orthoglmm.nulls import apply_isotonic_calibrator

    p = apply_isotonic_calibrator(
        np.array([float(z)]), {"z": np.array(xs), "p": np.array(ys)}
    )
    return float(p[0])


def _canary_pvalue_map(recs: list) -> dict[str, dict[str, np.ndarray]]:
    canary_map = {}
    for rec in recs:
        og = rec.get("orthogroup_id")
        cn = rec.get("canary_null") or {}
        if not og or not cn:
            continue
        pres = pd.to_numeric(
            pd.Series(
                [
                    d.get("bayes_two_sided")
                    for d in (cn.get("presence") or [])
                    if isinstance(d, dict)
                ]
            ),
            errors="coerce",
        ).to_numpy(dtype=float)
        copy = pd.to_numeric(
            pd.Series(
                [
                    d.get("bayes_two_sided")
                    for d in (cn.get("copynumber") or [])
                    if isinstance(d, dict)
                ]
            ),
            errors="coerce",
        ).to_numpy(dtype=float)
        canary_map[og] = {
            "presence": pres[valid_p_mask(pres)],
            "copynumber": copy[valid_p_mask(copy)],
        }
    return canary_map


def _add_main_empirical_pvalues(main_df: pd.DataFrame, recs: list) -> None:
    try:
        canary_map = _canary_pvalue_map(recs)

        def emp_p(row):
            og = row.get("orthogroup_id")
            key = row.get("test")
            pobs = row.get("bayes_p")
            if og not in canary_map or not bool(valid_p_mask([pobs])[0]):
                return np.nan
            if key == "gene_presence_enrichment":
                perms = canary_map[og]["presence"]
            elif key == "gene_copynumber_enrichment":
                perms = canary_map[og]["copynumber"]
            else:
                return np.nan
            if np.asarray(perms).size == 0:
                return np.nan
            return mid_p_lower(float(pobs), perms)

        main_df["p_empirical"] = main_df.apply(emp_p, axis=1)
    except Exception as exc:
        warnings.warn(
            f"Could not compute canary empirical p-values: {exc}", RuntimeWarning
        )


def _iso_eval_main(z, xs: list[float], ys: list[float]) -> float:
    try:
        z = float(z)
    except (TypeError, ValueError):
        return math.nan
    if not xs or not math.isfinite(z):
        return math.nan
    from orthoglmm.nulls import apply_isotonic_calibrator

    p = apply_isotonic_calibrator(np.array([z]), {"z": np.array(xs), "p": np.array(ys)})
    return float(p[0])


def _load_main_calibrator_maps(
    calibrator: str | None,
) -> dict[str, tuple[list[float], list[float]]] | None:
    if not calibrator or not os.path.exists(calibrator):
        return None
    with open(calibrator, "r") as fh:
        cal = json.load(fh)
    out = {}
    for test_name, key in [
        ("gene_presence_enrichment", "presence"),
        ("gene_copynumber_enrichment", "copynumber"),
    ]:
        block = cal.get(key) or {}
        out[test_name] = (
            list(map(float, block.get("z", []) or [])),
            list(map(float, block.get("p", []) or [])),
        )
    return out


def _main_iso_z_column(main_df: pd.DataFrame) -> str | None:
    if "z_beta" in main_df.columns:
        return "z_beta"
    if "z" in main_df.columns:
        return "z"
    return None


def _fill_main_iso_for_test(
    main_df: pd.DataFrame,
    *,
    test_name: str,
    xs: list[float],
    ys: list[float],
    zcol: str,
) -> None:
    mask = main_df["test"] == test_name
    zvals = main_df.loc[mask, zcol].abs().astype(float)
    filled = [_iso_eval_main(z, xs, ys) for z in zvals]
    cur = main_df.loc[mask, "p_calibrated_iso"]
    main_df.loc[mask, "p_calibrated_iso"] = [
        c if (isinstance(c, float) and math.isfinite(c)) else f
        for c, f in zip(cur, filled)
    ]


def _refresh_main_iso_fdr(main_df: pd.DataFrame) -> None:
    if "p_calibrated_iso" not in main_df.columns:
        return
    for _test_name, sub in main_df.groupby("test"):
        idx = sub.index
        pvals = pd.to_numeric(sub["p_calibrated_iso"], errors="coerce").values
        if not np.all(np.isnan(pvals)):
            main_df.loc[idx, "iso_fdr_bh"] = bh_fdr(pvals)


def _apply_main_isotonic_calibrator(
    main_df: pd.DataFrame, calibrator: str | None
) -> None:
    try:
        maps = _load_main_calibrator_maps(calibrator)
        if maps is None:
            return
        if "p_calibrated_iso" not in main_df.columns:
            main_df["p_calibrated_iso"] = math.nan
        zcol = _main_iso_z_column(main_df)
        if zcol is not None:
            for test_name, (xs, ys) in maps.items():
                _fill_main_iso_for_test(
                    main_df, test_name=test_name, xs=xs, ys=ys, zcol=zcol
                )
        _refresh_main_iso_fdr(main_df)
    except Exception as exc:
        warnings.warn(
            f"Could not apply main-test isotonic calibration: {exc}", RuntimeWarning
        )


def _add_main_gate_and_priority(main_df: pd.DataFrame) -> None:
    try:
        bayes_ok = main_df.get("bayes_p").astype(float) < 0.05
    except (AttributeError, TypeError, ValueError):
        bayes_ok = pd.Series(False, index=main_df.index)
    try:
        emp_ok = main_df.get("p_empirical").astype(float) < 0.1
    except (AttributeError, TypeError, ValueError):
        emp_ok = pd.Series(False, index=main_df.index)
    main_df["call_gate_strict"] = bayes_ok & emp_ok

    try:
        neglog_emp = -np.log10(
            np.clip(
                main_df.get(
                    "p_empirical", pd.Series(np.nan, index=main_df.index)
                ).astype(float),
                1e-300,
                1,
            )
        )
        neglog_bayes = -np.log10(
            np.clip(
                main_df.get("bayes_p", pd.Series(np.nan, index=main_df.index)).astype(
                    float
                ),
                1e-300,
                1,
            )
        )
        neglog = neglog_emp.where(neglog_emp.notna(), neglog_bayes)
        abf = main_df.get(
            "abf_log10", pd.Series(np.zeros(len(main_df)), index=main_df.index)
        )
        eff_abs = np.abs(main_df["effect"].astype(float))
        main_df["priority"] = neglog + 0.5 * abf + 0.1 * eff_abs
    except Exception as exc:
        warnings.warn(
            f"Could not compute main-test priority scores: {exc}", RuntimeWarning
        )


def _process_main_df(
    main_rows: list[dict], recs: list, *, args: argparse.Namespace
) -> pd.DataFrame:
    main_df = pd.DataFrame(main_rows)
    if main_df.empty:
        print("No main tests found.")
        return main_df
    _add_main_empirical_pvalues(main_df, recs)
    main_df = add_inference_stats(main_df)
    _apply_main_isotonic_calibrator(main_df, args.calibrator)
    _add_main_gate_and_priority(main_df)
    main_df.to_csv(args.summary_csv, index=False)
    return main_df
