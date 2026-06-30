import argparse
import glob
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.statistics import (
    CHI2_MEDIAN_1DF,
    bh_fdr,
    lambda_gc_from_z,
    mid_p_lower,
    mid_p_lower_array,
    storey_qvalues,
    two_sided_p_from_z,
    valid_p_mask,
)

_CHI2_MEDIAN_1DF = CHI2_MEDIAN_1DF


MAIN_TEST_CONFIGS = [
    (
        "gene_presence_enrichment",
        "logistic",
        "odds_ratio",
        "effect_logit",
        "ci_logit",
        "ci_or",
        "phylo_var_mean",
    ),
    (
        "gene_copynumber_enrichment",
        None,
        "rate_ratio",
        "effect_log_rate",
        "ci_log_rate",
        "ci_rate_ratio",
        "phylo_var_mean",
    ),
    (
        "gene_duplication_enrichment",
        None,
        "rate_ratio",
        "effect_log_rate",
        "ci_log_rate",
        "ci_rate_ratio",
        "phylo_var_mean",
    ),
    (
        "gene_loss_enrichment",
        None,
        "rate_ratio",
        "effect_log_rate",
        "ci_log_rate",
        "ci_rate_ratio",
        "phylo_var_mean",
    ),
    (
        "phenotype_vs_gene_random_slope",
        "logistic",
        None,
        "effect_logit",
        "ci_logit",
        None,
        None,
    ),
]

LEGACY_PREFIX_MAP = {
    "gene_presence_enrichment": "pa_enrichment",
    "gene_copynumber_enrichment": "cn_enrichment",
    "gene_duplication_enrichment": "dup_enrichment",
    "gene_loss_enrichment": "loss_enrichment",
    "phenotype_vs_gene_random_slope": "pa_rs",
}


def _finite_numeric_array(values) -> np.ndarray:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def load_json(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        return {"orthogroup_id": path.stem, "error": str(e)}


def summarize_main_tests_deterministic(
    rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Summarize deterministic ridge/GC JSON rows from run_solver_on_real_data.

    Input is a list of flat records, each with keys like:
      orthogroup_id, model, beta, se_beta, z_beta, p_value, sigma_phylo, n_eff, ...
    We map:
      model == 'presence'   -> gene_presence_enrichment
      model == 'copynumber' -> gene_copynumber_enrichment
      model == 'node'       -> node tests
    """

    main_rows: list[dict] = []
    node_rows: list[dict] = []
    for r in rows:
        og = r.get("orthogroup_id")
        model = r.get("model")
        if not og or not model:
            continue
        if model in ("presence", "copynumber"):
            test = (
                "gene_presence_enrichment"
                if model == "presence"
                else "gene_copynumber_enrichment"
            )
            family = "bernoulli" if model == "presence" else "poisson"
            beta = r.get("beta")
            z = r.get("z_beta")
            p = r.get("p_value", r.get("wald_p"))
            row = {
                "orthogroup_id": og,
                "test": test,
                "family": family,
                "effect": beta,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "z": z,
                "wald_p": p,
                "p_value": p,
                "sigma_phylo": r.get("sigma_phylo"),
                "n_eff": r.get("n_eff"),
                "method": r.get("method"),
                "rho_blend": r.get("rho_blend"),
                "rho_used": r.get("rho_used"),
                "ridge_lambda": r.get("ridge_lambda"),
            }
            main_rows.append(row)
        elif model == "node":
            z = r.get("z_beta")
            p = r.get("p_value", r.get("wald_p"))
            node_rows.append(
                {
                    "orthogroup_id": og,
                    "node_id": r.get("node_id"),
                    "clade_effect": r.get("beta"),
                    "clade_z_beta": z,
                    "clade_wald_p": p,
                    "n_in_clade": r.get("n_in_clade"),
                    "n_total_subset": r.get("n_total_subset"),
                    "score_diff_prop": r.get("score_diff_prop"),
                    "method": r.get("method"),
                }
            )
        else:
            # error / other rows are ignored here
            continue
    return main_rows, node_rows


def _pair_values(values) -> tuple[object, object]:
    pair = values or [np.nan, np.nan]
    return pair[0], pair[1]


def _add_ranking_fields(row: dict, rec: dict, key: str) -> None:
    if not isinstance(rec.get("ranking"), dict):
        return
    ranking_key = None
    if key == "gene_presence_enrichment":
        ranking_key = "presence"
    elif key == "gene_copynumber_enrichment":
        ranking_key = "copynumber"
    if ranking_key is None:
        return
    rank_block = rec["ranking"].get(ranking_key)
    if isinstance(rank_block, dict):
        row["rank_two_sided"] = rank_block.get("two_sided")
        row["rank_neglog10p"] = rank_block.get("neglog10_p")


def _structured_main_row(
    rec: dict,
    og: str | None,
    key: str,
    family: str | None,
    ratio_key: str | None,
    eff_key: str,
    ci_key: str,
    ci_ratio_key: str | None,
    var_key: str | None,
) -> dict | None:
    if key not in rec:
        return None
    d = rec[key]
    ci_low, ci_high = _pair_values(d.get(ci_key))
    convergence = d.get("convergence") or {}
    row = {
        "orthogroup_id": og,
        "test": key,
        "family": d.get("family", family),
        "effect": d.get(eff_key, np.nan),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "convergence_stalled": convergence.get("stalled"),
        "stabilization_iter": convergence.get("stabilization_iter"),
        "final_loss": convergence.get("final_loss"),
        "post_pr_gt0": d.get("post_pr_gt0"),
        "post_pr_lt0": d.get("post_pr_lt0"),
        "bayes_p": d.get("bayes_two_sided"),
        "p_calibrated_iso": d.get("p_calibrated_isotonic"),
        "p_calibrated_iso_refined": d.get("p_calibrated_isotonic_refined"),
        "z_beta": d.get("stat_z_beta"),
    }
    if row["family"] == "nb":
        row["overdisp_alpha_mean"] = d.get("overdisp_alpha_mean")
    if ratio_key:
        ratio_ci_low, ratio_ci_high = _pair_values(d.get(ci_ratio_key))
        row["ratio"] = d.get(ratio_key, np.nan)
        row["ratio_ci_low"] = ratio_ci_low
        row["ratio_ci_high"] = ratio_ci_high
        row["ratio_point"] = d.get(f"{ratio_key}_point", np.nan)
    if var_key:
        row["phylo_var_mean"] = d.get(var_key)
    _add_ranking_fields(row, rec, key)
    return row


def _legacy_main_row(
    rec: dict,
    og: str | None,
    key: str,
    family: str | None,
) -> dict | None:
    prefix = LEGACY_PREFIX_MAP[key]
    eff = rec.get(f"{prefix}_effect")
    if eff is None:
        return None
    return {
        "orthogroup_id": og,
        "test": key,
        "family": family,
        "effect": eff,
        "ci_low": rec.get(f"{prefix}_ci_low"),
        "ci_high": rec.get(f"{prefix}_ci_high"),
        "final_loss": rec.get(f"{prefix}_final_elbo"),
        "phylo_var_mean": rec.get(f"{prefix}_phylo_var"),
    }


def summarize_main_tests(rec: dict) -> list[dict]:
    og = rec.get("orthogroup_id")
    out = []
    for (
        key,
        family,
        ratio_key,
        eff_key,
        ci_key,
        ci_ratio_key,
        var_key,
    ) in MAIN_TEST_CONFIGS:
        row = _structured_main_row(
            rec, og, key, family, ratio_key, eff_key, ci_key, ci_ratio_key, var_key
        )
        if row is None:
            row = _legacy_main_row(rec, og, key, family)
        if row is not None:
            out.append(row)
    return out


def summarize_node_tests(rec: dict) -> list[dict]:
    og = rec.get("orthogroup_id")
    rows = []
    for nd in rec.get("node_tests", []) or []:
        if "error" in nd:
            continue
        rows.append(
            {
                "orthogroup_id": og,
                "node_id": nd.get("node_id"),
                "n_in_clade": nd.get("n_in_clade"),
                "clade_effect": nd.get("clade_effect"),
                "clade_ci_low": nd.get("clade_ci_low"),
                "clade_ci_high": nd.get("clade_ci_high"),
                "clade_odds_ratio": nd.get("clade_odds_ratio"),
                "clade_or_ci_low": nd.get("clade_or_ci_low"),
                "clade_or_ci_high": nd.get("clade_or_ci_high"),
                "clade_post_pr_gt0": nd.get("clade_post_pr_gt0"),
                "clade_post_pr_lt0": nd.get("clade_post_pr_lt0"),
                "clade_bayes_p": nd.get("clade_bayes_two_sided"),
                "stalled": (nd.get("convergence") or {}).get("stalled"),
                "final_loss": nd.get("clade_final_elbo"),
            }
        )
    return rows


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Concatenate orthoglmm JSON results into tidy CSVs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--results_glob", default="OG*.json", help="Glob to JSON results to include"
    )
    p.add_argument(
        "--summary_csv",
        default="summary_main_tests.csv",
        help="Output CSV for main tests",
    )
    p.add_argument(
        "--nodes_csv",
        default="summary_node_tests.csv",
        help="Output CSV for node tests",
    )
    p.add_argument(
        "--metrics_csv",
        default="summary_metrics.csv",
        help="Output CSV for QC metrics (lambda GC)",
    )
    p.add_argument(
        "--node_calibrator",
        default=None,
        help="Optional JSON calibrator with a 'node' z->p mapping",
    )
    p.add_argument(
        "--calibrator",
        default=None,
        help="Optional calibrator_zbeta.json to map main-test z to calibrated p (presence/copynumber)",
    )
    return p


def _summarize_records(recs: list) -> tuple[list[dict], list[dict]]:
    main_rows: list[dict] = []
    node_rows: list[dict] = []
    is_det = isinstance(recs[0], list)
    if is_det:
        for rows in recs:
            if isinstance(rows, list):
                mr, nr = summarize_main_tests_deterministic(rows)
                main_rows.extend(mr)
                node_rows.extend(nr)
        return main_rows, node_rows

    for rec in recs:
        main_rows.extend(summarize_main_tests(rec))
        node_rows.extend(summarize_node_tests(rec))
    return main_rows, node_rows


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
        if not node_calibrator or not os.path.exists(node_calibrator):
            return
        with open(node_calibrator, "r") as fh:
            cal = json.load(fh)
        node_map = cal.get("node") or {}
        xs = list(map(float, node_map.get("z", []) or []))
        ys = list(map(float, node_map.get("p", []) or []))
        mapping = (xs, ys) if xs and ys and len(xs) == len(ys) else None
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


def _pooled_node_null_pvalues(recs: list) -> np.ndarray:
    pooled_null: list[float] = []
    for rec in recs:
        nc = rec.get("node_canary_null") or {}
        for value in nc.get("pvals") or []:
            try:
                pooled_null.append(float(value))
            except (TypeError, ValueError):
                continue
    pooled_null_arr = pd.to_numeric(pd.Series(pooled_null), errors="coerce").to_numpy(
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


def _write_overdispersion_summary(main_df: pd.DataFrame) -> None:
    try:
        if "overdisp_alpha_mean" not in main_df.columns:
            nb_df = pd.DataFrame()
        else:
            nb_df = main_df[
                (main_df["family"] == "nb") & main_df["overdisp_alpha_mean"].notna()
            ]
        if nb_df.empty:
            return
        rows = []
        for test, sub in nb_df.groupby("test"):
            vals = sub["overdisp_alpha_mean"].astype(float)
            rows.append(
                {
                    "test": test,
                    "mean_overdisp_alpha": float(vals.mean()),
                    "median_overdisp_alpha": float(vals.median()),
                    "n": int(vals.shape[0]),
                }
            )
        pd.DataFrame(rows).to_csv("summary_overdisp.csv", index=False)
    except Exception as exc:
        warnings.warn(f"Could not write overdispersion summary: {exc}", RuntimeWarning)


def _write_metrics(
    main_df: pd.DataFrame, nodes_df: pd.DataFrame, metrics_csv: str
) -> None:
    if main_df.empty:
        return
    lambda_df = lambda_gc(main_df)
    lambda_df.to_csv(metrics_csv, index=False)
    if not nodes_df.empty:
        _append_node_lambda(lambda_df, nodes_df, metrics_csv)
    _write_overdispersion_summary(main_df)


def main():
    args = build_parser().parse_args()
    files = [Path(x) for x in glob.glob(args.results_glob)]
    if not files:
        print("No result files found for glob:", args.results_glob)
        return

    recs = [load_json(f) for f in files]
    main_rows, node_rows = _summarize_records(recs)
    main_df = _process_main_df(main_rows, recs, args=args)
    nodes_df = _process_nodes_df(node_rows, recs, args=args)
    _write_metrics(main_df, nodes_df, args.metrics_csv)

    print("Wrote:")
    print("  ", args.summary_csv)
    if not nodes_df.empty:
        print("  ", args.nodes_csv)
    if not main_df.empty:
        print("  ", args.metrics_csv)
        if os.path.exists("summary_overdisp.csv"):
            print("  ", "summary_overdisp.csv")


if __name__ == "__main__":
    main()
