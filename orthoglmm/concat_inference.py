"""Inference, FDR, and lambda-GC helpers for concat_results."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from orthoglmm.statistics import (
    CHI2_MEDIAN_1DF,
    bh_fdr,
    lambda_gc_from_z,
    storey_qvalues,
    two_sided_p_from_z,
    valid_p_mask,
)

_CHI2_MEDIAN_1DF = CHI2_MEDIAN_1DF


def _finite_numeric_array(values) -> np.ndarray:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def _ci_inference_pvalues(
    df: pd.DataFrame,
) -> tuple[pd.Series | None, pd.Series | None]:
    if {"ci_high", "ci_low", "effect"}.issubset(df.columns):
        se = (df["ci_high"] - df["ci_low"]) / (2 * 1.96)
        z_ci = df["effect"] / se.replace(0, np.nan)
        if "z" not in df.columns:
            df["z"] = z_ci
        zabs = z_ci.abs().astype(float)
        return z_ci, pd.Series(
            two_sided_p_from_z(zabs.to_numpy(dtype=float)), index=df.index
        )
    return None, None


def _assign_pval_column(df: pd.DataFrame, p_ci: pd.Series | None) -> None:
    if "p_value" in df.columns:
        df["pval"] = pd.to_numeric(df["p_value"], errors="coerce")
    elif "wald_p" in df.columns:
        df["pval"] = pd.to_numeric(df["wald_p"], errors="coerce")
    elif p_ci is not None:
        df["pval"] = p_ci
    elif "pval" in df.columns:
        df["pval"] = pd.to_numeric(df["pval"], errors="coerce")
    else:
        df["pval"] = np.nan


def _add_main_abf_diagnostics(df: pd.DataFrame, z_from_ci: pd.Series | None) -> None:
    if {"ci_high", "ci_low", "effect"}.issubset(df.columns):
        try:
            se = (df["ci_high"] - df["ci_low"]) / (2 * 1.96)
            W = 2.0**2
            V = se**2
            r = V / (V + W)
            z_for_abf = df["z"] if "z" in df.columns else z_from_ci
            if z_for_abf is None:
                z_for_abf = pd.Series(np.nan, index=df.index)
            df["abf_log10"] = 0.5 * np.log10(r) + 0.5 * (np.log(np.e) / np.log(10)) * (
                z_for_abf**2 * (1 - r)
            )
        except Exception as exc:
            warnings.warn(
                f"Could not compute main-test ABF diagnostics: {exc}", RuntimeWarning
            )


def _add_grouped_adjustments(
    df: pd.DataFrame,
    source_col: str,
    fdr_col: str,
    q_col: str | None = None,
) -> None:
    if source_col not in df.columns:
        return
    for _test_name, sub in df.groupby("test"):
        idx = sub.index
        pvals = pd.to_numeric(sub[source_col], errors="coerce").values
        if source_col != "pval" and not np.any(valid_p_mask(pvals)):
            continue
        df.loc[idx, fdr_col] = bh_fdr(pvals)
        if q_col is not None:
            df.loc[idx, q_col] = storey_qvalues(pvals)


def add_inference_stats(df: pd.DataFrame) -> pd.DataFrame:
    # Approximate SE from 95% CI if available, then Wald z/p.
    df = df.copy()
    z_from_ci, p_ci = _ci_inference_pvalues(df)
    _assign_pval_column(df, p_ci)
    _add_main_abf_diagnostics(df, z_from_ci)

    # Benjamini-Hochberg FDR per test type.
    _add_grouped_adjustments(df, "pval", "fdr")
    # Bayesian tail probability FDR (if available)
    _add_grouped_adjustments(df, "bayes_p", "fdr_bayes", "q_bayes_storey")
    # Calibrated isotonic p-value FDR (if available)
    _add_grouped_adjustments(df, "p_calibrated_iso", "iso_fdr_bh", "iso_q_storey")
    # If we have rank_two_sided, also compute BH-FDR on that
    _add_grouped_adjustments(df, "rank_two_sided", "fdr_rank", "q_rank_storey")
    return df


def lambda_gc(df: pd.DataFrame) -> pd.DataFrame:
    # Compute genomic control lambda: median(chi2) / chi2_median_1df, by test.
    rows = []
    for test, sub in df.groupby("test"):
        z = _finite_numeric_array(sub["z"])
        if z.size == 0:
            lam = np.nan
        else:
            lam = lambda_gc_from_z(z)
        rows.append({"test": test, "lambda_gc": lam, "n": int(sub.shape[0])})
    return pd.DataFrame(rows)
