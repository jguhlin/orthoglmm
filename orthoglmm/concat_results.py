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


def summarize_main_tests(rec: dict) -> list[dict]:
    og = rec.get("orthogroup_id")
    out = []

    # Prefer new structured keys, but fall back to old flat keys if needed.
    configs = [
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

    for key, family, ratio_key, eff_key, ci_key, ci_ratio_key, var_key in configs:
        if key in rec:
            d = rec[key]
            fam = d.get("family", family)
            row = {
                "orthogroup_id": og,
                "test": key,
                "family": fam,
                "effect": d.get(eff_key, np.nan),
                "ci_low": (d.get(ci_key) or [np.nan, np.nan])[0],
                "ci_high": (d.get(ci_key) or [np.nan, np.nan])[1],
                "convergence_stalled": (d.get("convergence") or {}).get("stalled"),
                "stabilization_iter": (d.get("convergence") or {}).get(
                    "stabilization_iter"
                ),
                "final_loss": (d.get("convergence") or {}).get("final_loss"),
            }
            # Posterior sign probabilities and two-sided Bayesian tail
            row["post_pr_gt0"] = d.get("post_pr_gt0")
            row["post_pr_lt0"] = d.get("post_pr_lt0")
            row["bayes_p"] = d.get("bayes_two_sided")
            # Optional calibrated p from isotonic mapping (when --calibration-file was used)
            row["p_calibrated_iso"] = d.get("p_calibrated_isotonic")
            row["p_calibrated_iso_refined"] = d.get("p_calibrated_isotonic_refined")
            # Optional z-like test statistic used for calibration (for troubleshooting)
            row["z_beta"] = d.get("stat_z_beta")
            # Optional: overdispersion alpha (NB only)
            if fam == "nb":
                row["overdisp_alpha_mean"] = d.get("overdisp_alpha_mean")
            if ratio_key:
                row["ratio"] = d.get(ratio_key, np.nan)
                row["ratio_ci_low"] = (d.get(ci_ratio_key) or [np.nan, np.nan])[0]
                row["ratio_ci_high"] = (d.get(ci_ratio_key) or [np.nan, np.nan])[1]
                # include point estimate exp(effect)
                point_key = f"{ratio_key}_point"
                row["ratio_point"] = d.get(point_key, np.nan)
            if var_key:
                row["phylo_var_mean"] = d.get(var_key)
            # Ranking and provenance if present
            if isinstance(rec.get("ranking"), dict):
                rk = rec["ranking"]
                if key == "gene_presence_enrichment" and isinstance(
                    rk.get("presence"), dict
                ):
                    row["rank_two_sided"] = rk["presence"].get("two_sided")
                    row["rank_neglog10p"] = rk["presence"].get("neglog10_p")
                if key == "gene_copynumber_enrichment" and isinstance(
                    rk.get("copynumber"), dict
                ):
                    row["rank_two_sided"] = rk["copynumber"].get("two_sided")
                    row["rank_neglog10p"] = rk["copynumber"].get("neglog10_p")
            out.append(row)
        else:
            # Try flat keys
            prefix_map = {
                "gene_presence_enrichment": "pa_enrichment",
                "gene_copynumber_enrichment": "cn_enrichment",
                "gene_duplication_enrichment": "dup_enrichment",
                "gene_loss_enrichment": "loss_enrichment",
                "phenotype_vs_gene_random_slope": "pa_rs",
            }
            prefix = prefix_map[key]
            eff = rec.get(f"{prefix}_effect")
            if eff is None:
                continue
            row = {
                "orthogroup_id": og,
                "test": key,
                "family": family,
                "effect": eff,
                "ci_low": rec.get(f"{prefix}_ci_low"),
                "ci_high": rec.get(f"{prefix}_ci_high"),
                "final_loss": rec.get(f"{prefix}_final_elbo"),
            }
            row["phylo_var_mean"] = rec.get(f"{prefix}_phylo_var")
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


def add_inference_stats(df: pd.DataFrame) -> pd.DataFrame:
    # Approximate SE from 95% CI if available, then Wald z/p
    df = df.copy()
    z_from_ci = None
    if {"ci_high", "ci_low", "effect"}.issubset(df.columns):
        se = (df["ci_high"] - df["ci_low"]) / (2 * 1.96)
        z_ci = df["effect"] / se.replace(0, np.nan)
        z_from_ci = z_ci
        if "z" not in df.columns:
            df["z"] = z_ci
        zabs = z_ci.abs().astype(float)
        p_ci = pd.Series(two_sided_p_from_z(zabs.to_numpy(dtype=float)), index=df.index)
    else:
        p_ci = None

    # Choose raw p-value source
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

    # Wakefield ABF for main tests where prior sd=2.0 (matches pipeline priors on slopes)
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
    # Benjamini-Hochberg FDR per test type
    for test_name, sub in df.groupby("test"):
        idx = sub.index
        pvals = pd.to_numeric(sub["pval"], errors="coerce").values
        df.loc[idx, "fdr"] = bh_fdr(pvals)

    # Bayesian tail probability FDR (if available)
    if "bayes_p" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = pd.to_numeric(sub["bayes_p"], errors="coerce").values
            if not np.any(valid_p_mask(pvals)):
                continue
            df.loc[idx, "fdr_bayes"] = bh_fdr(pvals)
            # Storey q-values on bayes_p
            df.loc[idx, "q_bayes_storey"] = storey_qvalues(pvals)

    # Calibrated isotonic p-value FDR (if available)
    if "p_calibrated_iso" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = pd.to_numeric(sub["p_calibrated_iso"], errors="coerce").values
            if not np.any(valid_p_mask(pvals)):
                continue
            df.loc[idx, "iso_fdr_bh"] = bh_fdr(pvals)
            df.loc[idx, "iso_q_storey"] = storey_qvalues(pvals)

    # If we have rank_two_sided, also compute BH-FDR on that
    if "rank_two_sided" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = pd.to_numeric(sub["rank_two_sided"], errors="coerce").values
            if not np.any(valid_p_mask(pvals)):
                continue
            df.loc[idx, "fdr_rank"] = bh_fdr(pvals)
            df.loc[idx, "q_rank_storey"] = storey_qvalues(pvals)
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


def main():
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
    args = p.parse_args()

    files = [Path(x) for x in glob.glob(args.results_glob)]
    if not files:
        print("No result files found for glob:", args.results_glob)
        return

    recs = [load_json(f) for f in files]

    # Detect deterministic vs SVI JSON schema.
    # - SVI: each rec is a dict with keys like "gene_presence_enrichment".
    # - Deterministic: each rec is a list[dict] with "model" field.
    is_det = isinstance(recs[0], list)

    main_rows: list[dict] = []
    node_rows: list[dict] = []
    if is_det:
        # Deterministic ridge/GC schema
        for rows in recs:
            if isinstance(rows, list):
                mr, nr = summarize_main_tests_deterministic(rows)
                main_rows.extend(mr)
                node_rows.extend(nr)
    else:
        # Legacy SVI schema
        for r in recs:
            main_rows.extend(summarize_main_tests(r))
            node_rows.extend(summarize_node_tests(r))

    main_df = pd.DataFrame(main_rows)
    if not main_df.empty:
        # Add empirical p-values from per-OG canary permutations when available
        try:
            canary_map = {}
            for r in recs:
                og = r.get("orthogroup_id")
                cn = r.get("canary_null") or {}
                if not og or not cn:
                    continue
                # Build lists of two-sided p from permutations for presence/copy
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

        main_df = add_inference_stats(main_df)

        # Apply isotonic calibrator to main tests if provided (presence/copynumber)
        try:
            if args.calibrator and os.path.exists(args.calibrator):
                with open(args.calibrator, "r") as fh:
                    cal = json.load(fh)
                pres = cal.get("presence") or {}
                copy = cal.get("copynumber") or {}
                px = list(map(float, pres.get("z", []) or []))
                py = list(map(float, pres.get("p", []) or []))
                cx = list(map(float, copy.get("z", []) or []))
                cy = list(map(float, copy.get("p", []) or []))

                def _iso_eval_inner(z, xs, ys):
                    try:
                        z = float(z)
                    except (TypeError, ValueError):
                        return math.nan
                    if not xs or not math.isfinite(z):
                        return math.nan
                    from orthoglmm.nulls import apply_isotonic_calibrator

                    p = apply_isotonic_calibrator(
                        np.array([z]), {"z": np.array(xs), "p": np.array(ys)}
                    )
                    return float(p[0])

                # If p_calibrated_iso missing or has NaN, fill from mapping
                if "p_calibrated_iso" not in main_df.columns:
                    main_df["p_calibrated_iso"] = math.nan
                # Prefer z_beta if present, else use |z| from Wald
                zcol = (
                    "z_beta"
                    if "z_beta" in main_df.columns
                    else ("z" if "z" in main_df.columns else None)
                )
                if zcol is not None:
                    for test_name, xs, ys in [
                        ("gene_presence_enrichment", px, py),
                        ("gene_copynumber_enrichment", cx, cy),
                    ]:
                        mask = main_df["test"] == test_name
                        zvals = main_df.loc[mask, zcol].abs().astype(float)
                        filled = [_iso_eval_inner(z, xs, ys) for z in zvals]
                        # only overwrite where missing
                        cur = main_df.loc[mask, "p_calibrated_iso"]
                        main_df.loc[mask, "p_calibrated_iso"] = [
                            c if (isinstance(c, float) and math.isfinite(c)) else f
                            for c, f in zip(cur, filled)
                        ]
                # FDR on calibrated p per test
                if "p_calibrated_iso" in main_df.columns:
                    for test_name, sub in main_df.groupby("test"):
                        idx = sub.index
                        pvals = pd.to_numeric(
                            sub["p_calibrated_iso"], errors="coerce"
                        ).values
                        if np.all(np.isnan(pvals)):
                            continue
                        main_df.loc[idx, "iso_fdr_bh"] = bh_fdr(pvals)
        except Exception as exc:
            warnings.warn(
                f"Could not apply main-test isotonic calibration: {exc}", RuntimeWarning
            )
        # Gate calling: require Bayesian two-sided < 0.05 and empirical perm p < 0.1
        try:
            bayes_ok = main_df.get("bayes_p").astype(float) < 0.05
        except (AttributeError, TypeError, ValueError):
            bayes_ok = pd.Series(False, index=main_df.index)
        try:
            emp_ok = main_df.get("p_empirical").astype(float) < 0.1
        except (AttributeError, TypeError, ValueError):
            emp_ok = pd.Series(False, index=main_df.index)
        main_df["call_gate_strict"] = bayes_ok & emp_ok
        # Main-test priority score: neglog10(p_empirical or bayes_p) + 0.5*abf + 0.1*|effect|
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
                    main_df.get(
                        "bayes_p", pd.Series(np.nan, index=main_df.index)
                    ).astype(float),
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
        main_df.to_csv(args.summary_csv, index=False)
    else:
        print("No main tests found.")

    if node_rows:
        nodes_df = pd.DataFrame(node_rows)
        # Add BH and Storey FDR on clade_bayes_p across all node tests
        try:
            if "clade_bayes_p" in nodes_df.columns:
                p = pd.to_numeric(nodes_df["clade_bayes_p"], errors="coerce").to_numpy(
                    dtype=float
                )
                nodes_df["fdr_bh"] = bh_fdr(p)
                nodes_df["q_storey"] = storey_qvalues(p)

            # Approximate SE/z for nodes from CIs (fallback when clade_z_beta missing); ABF via Wakefield formula
            try:
                se_node = (nodes_df["clade_ci_high"] - nodes_df["clade_ci_low"]) / (
                    2 * 1.96
                )
                z_node = nodes_df["clade_effect"] / se_node.replace(0, np.nan)
                nodes_df["z_wald"] = z_node
                # Wakefield ABF with prior sd = 2.0 (matches pipeline prior on slopes)
                W = 2.0**2
                V = se_node**2
                r = V / (V + W)
                # log10 ABF = 0.5*log10(r) + 0.5*log10(e) * (z^2 * (1-r))
                nodes_df["abf_log10"] = 0.5 * np.log10(r) + 0.5 * (
                    np.log(np.e) / np.log(10)
                ) * (z_node**2 * (1 - r))
            except Exception as exc:
                warnings.warn(
                    f"Could not compute node ABF diagnostics: {exc}", RuntimeWarning
                )

            # Apply isotonic node calibrator if provided
            try:
                if args.node_calibrator and os.path.exists(args.node_calibrator):
                    with open(args.node_calibrator, "r") as fh:
                        cal = json.load(fh)
                    node_map = cal.get("node") or {}
                    xs = list(map(float, node_map.get("z", []) or []))
                    ys = list(map(float, node_map.get("p", []) or []))
                    mapping = (xs, ys) if xs and ys and len(xs) == len(ys) else None

                    # Prefer pipeline-provided clade_z_beta; fallback to |effect|/SE
                    def _row_p(row):
                        z = row.get("clade_z_beta")
                        if z is None or not np.isfinite(z):
                            try:
                                z = abs(float(row.get("clade_effect"))) / max(
                                    float(
                                        (
                                            row.get("clade_ci_high")
                                            - row.get("clade_ci_low")
                                        )
                                        / (2 * 1.96)
                                    ),
                                    1e-8,
                                )
                            except (TypeError, ValueError, ZeroDivisionError):
                                z = None
                        if z is None or not np.isfinite(z):
                            return np.nan
                        val = _iso_eval(float(z), mapping)
                        return val if val is not None else np.nan

                    if mapping is not None:
                        nodes_df["clade_p_calibrated_iso"] = nodes_df.apply(
                            _row_p, axis=1
                        )
                        # FDR on calibrated p
                        p_emp = pd.to_numeric(
                            nodes_df["clade_p_calibrated_iso"], errors="coerce"
                        ).to_numpy(dtype=float)
                        nodes_df["iso_fdr_bh"] = bh_fdr(p_emp)
            except Exception as exc:
                warnings.warn(
                    f"Could not apply node isotonic calibration: {exc}", RuntimeWarning
                )

            # Empirical node p-values using pooled node_canary_null pvals
            try:
                pooled_null: list[float] = []
                for r in recs:
                    nc = r.get("node_canary_null") or {}
                    pv = nc.get("pvals") or []
                    for v in pv:
                        try:
                            pooled_null.append(float(v))
                        except (TypeError, ValueError):
                            continue
                if pooled_null:
                    pooled_null_arr = pd.to_numeric(
                        pd.Series(pooled_null), errors="coerce"
                    ).to_numpy(dtype=float)
                    pooled_null = pooled_null_arr[valid_p_mask(pooled_null_arr)]
                    if len(pooled_null) > 0 and "clade_bayes_p" in nodes_df.columns:
                        pobs = pd.to_numeric(
                            nodes_df["clade_bayes_p"], errors="coerce"
                        ).to_numpy(dtype=float)
                        emp = mid_p_lower_array(pobs, pooled_null)
                        emp[~valid_p_mask(pobs)] = np.nan
                        nodes_df["clade_p_empirical"] = emp
                        # BH and Storey on empirical p
                        p_emp = pd.to_numeric(
                            nodes_df["clade_p_empirical"], errors="coerce"
                        ).to_numpy(dtype=float)
                        nodes_df["emp_fdr_bh"] = bh_fdr(p_emp)
                        nodes_df["emp_q_storey"] = storey_qvalues(p_emp)
                        # Priority score for nodes: neglog10(p_empirical or bayes), + 0.5*abf, + 0.1*|effect|
                        neglog_emp = -np.log10(
                            np.clip(
                                nodes_df["clade_p_empirical"].astype(float), 1e-300, 1
                            )
                        )
                        neglog_bayes = -np.log10(
                            np.clip(nodes_df["clade_bayes_p"].astype(float), 1e-300, 1)
                        )
                        neglog = np.where(
                            np.isfinite(neglog_emp), neglog_emp, neglog_bayes
                        )
                        abf = nodes_df.get(
                            "abf_log10", pd.Series(np.zeros(len(nodes_df)))
                        )
                        eff_abs = np.abs(nodes_df["clade_effect"].astype(float))
                        nodes_df["priority"] = neglog + 0.5 * abf + 0.1 * eff_abs
            except Exception as exc:
                warnings.warn(
                    f"Could not compute empirical node p-values: {exc}", RuntimeWarning
                )
        except Exception as exc:
            warnings.warn(
                f"Could not compute node statistical outputs: {exc}", RuntimeWarning
            )
        nodes_df.to_csv(args.nodes_csv, index=False)

    if not main_df.empty:
        lambda_df = lambda_gc(main_df)
        lambda_df.to_csv(args.metrics_csv, index=False)
        # Also compute a nodes lambda if available
        try:
            if node_rows:
                # Use z_wald if available, else approximate from clade_z_beta
                z = None
                if "z_wald" in nodes_df.columns:
                    z = _finite_numeric_array(nodes_df["z_wald"])
                if (z is None or z.size == 0) and "clade_z_beta" in nodes_df.columns:
                    z = _finite_numeric_array(nodes_df["clade_z_beta"])
                if z is not None and z.size > 0:
                    lam_nodes = lambda_gc_from_z(z)
                    extra = pd.DataFrame(
                        [
                            {
                                "test": "node_tests",
                                "lambda_gc": lam_nodes,
                                "n": int(len(z)),
                            }
                        ]
                    )
                    pd.concat([lambda_df, extra], ignore_index=True).to_csv(
                        args.metrics_csv, index=False
                    )
        except Exception as exc:
            warnings.warn(f"Could not append node lambda metric: {exc}", RuntimeWarning)

        # Overdispersion summary (NB fits only) by test
        try:
            if "overdisp_alpha_mean" not in main_df.columns:
                nb_df = pd.DataFrame()
            else:
                nb_df = main_df[
                    (main_df["family"] == "nb") & main_df["overdisp_alpha_mean"].notna()
                ]
            if not nb_df.empty:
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
            warnings.warn(
                f"Could not write overdispersion summary: {exc}", RuntimeWarning
            )

    print("Wrote:")
    print("  ", args.summary_csv)
    if node_rows:
        print("  ", args.nodes_csv)
    if not main_df.empty:
        print("  ", args.metrics_csv)
        if os.path.exists("summary_overdisp.csv"):
            print("  ", "summary_overdisp.csv")


if __name__ == "__main__":
    main()
