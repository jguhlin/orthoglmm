import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2 as _chi2_dist

_CHI2_MEDIAN_1DF = float(_chi2_dist.ppf(0.5, 1))  # ≈ 0.4549364


def _finite_numeric_array(values) -> np.ndarray:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def load_json(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        return {"orthogroup_id": path.stem, "error": str(e)}


def summarize_main_tests_deterministic(rows: list[dict]) -> tuple[list[dict], list[dict]]:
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
            test = "gene_presence_enrichment" if model == "presence" else "gene_copynumber_enrichment"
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
        ("gene_presence_enrichment", "logistic", "odds_ratio", "effect_logit", "ci_logit", "ci_or", "phylo_var_mean"),
        ("gene_copynumber_enrichment", None, "rate_ratio", "effect_log_rate", "ci_log_rate", "ci_rate_ratio", "phylo_var_mean"),
        ("gene_duplication_enrichment", None, "rate_ratio", "effect_log_rate", "ci_log_rate", "ci_rate_ratio", "phylo_var_mean"),
        ("gene_loss_enrichment", None, "rate_ratio", "effect_log_rate", "ci_log_rate", "ci_rate_ratio", "phylo_var_mean"),
        ("phenotype_vs_gene_random_slope", "logistic", None, "effect_logit", "ci_logit", None, None),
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
                "stabilization_iter": (d.get("convergence") or {}).get("stabilization_iter"),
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
                if key == "gene_presence_enrichment" and isinstance(rk.get("presence"), dict):
                    row["rank_two_sided"] = rk["presence"].get("two_sided")
                    row["rank_neglog10p"] = rk["presence"].get("neglog10_p")
                if key == "gene_copynumber_enrichment" and isinstance(rk.get("copynumber"), dict):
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
        rows.append({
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
        })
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
        erf_vec = np.vectorize(math.erf)
        zabs = z_ci.abs().astype(float)
        p_ci = 2 * (1 - 0.5 * (1 + erf_vec(zabs / math.sqrt(2))))
    else:
        p_ci = None

    # Choose raw p-value source
    if "p_value" in df.columns:
        df["pval"] = pd.to_numeric(df["p_value"], errors="coerce")
    elif "wald_p" in df.columns:
        df["pval"] = pd.to_numeric(df["wald_p"], errors="coerce")
    elif p_ci is not None:
        df["pval"] = p_ci
    else:
        df["pval"] = np.nan

    # Wakefield ABF for main tests where prior sd=2.0 (matches pipeline priors on slopes)
    if {"ci_high", "ci_low", "effect"}.issubset(df.columns):
        try:
            se = (df["ci_high"] - df["ci_low"]) / (2 * 1.96)
            W = 2.0 ** 2
            V = se ** 2
            r = V / (V + W)
            z_for_abf = df["z"] if "z" in df.columns else z_from_ci
            if z_for_abf is None:
                z_for_abf = pd.Series(np.nan, index=df.index)
            df["abf_log10"] = 0.5 * np.log10(r) + 0.5 * (np.log(np.e) / np.log(10)) * (z_for_abf ** 2 * (1 - r))
        except Exception:
            pass
    # Benjamini-Hochberg FDR per test type
    for test_name, sub in df.groupby("test"):
        idx = sub.index
        pvals = pd.to_numeric(sub["pval"], errors="coerce").values
        order = np.argsort(pvals)
        ranked = pvals[order]
        n = len(ranked)
        adj = ranked * n / (np.arange(1, n + 1))
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        fdr = np.empty_like(adj)
        fdr[order] = np.clip(adj, 0, 1)
        df.loc[idx, "fdr"] = fdr

    # Helper: simple Storey q-values (pi0 via lambda=0.5) per group
    def _storey_qvals(pvals: np.ndarray, lam: float = 0.5) -> np.ndarray:
        p = np.asarray(pvals, dtype=float)
        m = p.size
        if m == 0:
            return p
        pi0 = min(1.0, max(0.0, float(np.mean(p > lam) / (1.0 - lam))))
        order = np.argsort(p)
        ranked = p[order]
        q = pi0 * ranked * m / (np.arange(1, m + 1))
        q = np.minimum.accumulate(q[::-1])[::-1]
        out = np.empty_like(q)
        out[order] = np.clip(q, 0, 1)
        return out

    # Bayesian tail probability FDR (if available)
    if "bayes_p" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = pd.to_numeric(sub["bayes_p"], errors="coerce").values
            if np.all(np.isnan(pvals)):
                continue
            pvals = np.where(np.isnan(pvals), 1.0, pvals)
            order = np.argsort(pvals)
            ranked = pvals[order]
            n = len(ranked)
            adj = ranked * n / (np.arange(1, n + 1))
            adj = np.minimum.accumulate(adj[::-1])[::-1]
            fdrb = np.empty_like(adj)
            fdrb[order] = np.clip(adj, 0, 1)
            df.loc[idx, "fdr_bayes"] = fdrb
            # Storey q-values on bayes_p
            df.loc[idx, "q_bayes_storey"] = _storey_qvals(pvals)

    # Calibrated isotonic p-value FDR (if available)
    if "p_calibrated_iso" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = pd.to_numeric(sub["p_calibrated_iso"], errors="coerce").values
            if np.all(np.isnan(pvals)):
                continue
            pvals = np.where(np.isnan(pvals), 1.0, pvals)
            order = np.argsort(pvals)
            ranked = pvals[order]
            n = len(ranked)
            adj = ranked * n / (np.arange(1, n + 1))
            adj = np.minimum.accumulate(adj[::-1])[::-1]
            fdrb = np.empty_like(adj)
            fdrb[order] = np.clip(adj, 0, 1)
            df.loc[idx, "iso_fdr_bh"] = fdrb
            df.loc[idx, "iso_q_storey"] = _storey_qvals(pvals)

    # If we have rank_two_sided, also compute BH-FDR on that
    if "rank_two_sided" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = pd.to_numeric(sub["rank_two_sided"], errors="coerce").values
            if np.all(np.isnan(pvals)):
                continue
            pvals = np.where(np.isnan(pvals), 1.0, pvals)
            order = np.argsort(pvals)
            ranked = pvals[order]
            n = len(ranked)
            adj = ranked * n / (np.arange(1, n + 1))
            adj = np.minimum.accumulate(adj[::-1])[::-1]
            fdrb = np.empty_like(adj)
            fdrb[order] = np.clip(adj, 0, 1)
            df.loc[idx, "fdr_rank"] = fdrb
            df.loc[idx, "q_rank_storey"] = _storey_qvals(pvals)
    return df


def lambda_gc(df: pd.DataFrame) -> pd.DataFrame:
    # Compute genomic control lambda: median(chi2) / chi2_median_1df, by test.
    rows = []
    for test, sub in df.groupby("test"):
        z = _finite_numeric_array(sub["z"])
        if z.size == 0:
            lam = np.nan
        else:
            lam = np.median(z ** 2) / _CHI2_MEDIAN_1DF
        rows.append({"test": test, "lambda_gc": lam, "n": int(sub.shape[0])})
    return pd.DataFrame(rows)


def _iso_eval(z: float, mapping: tuple[list[float], list[float]] | None) -> float | None:
    if mapping is None:
        return None
    xs, ys = mapping
    if not xs:
        return None
    from orthoglmm.nulls import apply_isotonic_calibrator
    p = apply_isotonic_calibrator(np.array([float(z)]), {"z": np.array(xs), "p": np.array(ys)})
    return float(p[0])


def main():
    p = argparse.ArgumentParser(description="Concatenate orthoglmm JSON results into tidy CSVs",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results_glob", default="OG*.json", help="Glob to JSON results to include")
    p.add_argument("--summary_csv", default="summary_main_tests.csv", help="Output CSV for main tests")
    p.add_argument("--nodes_csv", default="summary_node_tests.csv", help="Output CSV for node tests")
    p.add_argument("--metrics_csv", default="summary_metrics.csv", help="Output CSV for QC metrics (lambda GC)")
    p.add_argument("--node_calibrator", default=None, help="Optional JSON calibrator with a 'node' z->p mapping")
    p.add_argument("--calibrator", default=None, help="Optional calibrator_zbeta.json to map main-test z to calibrated p (presence/copynumber)")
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
                pres = [d.get("bayes_two_sided") for d in (cn.get("presence") or []) if isinstance(d, dict)]
                copy = [d.get("bayes_two_sided") for d in (cn.get("copynumber") or []) if isinstance(d, dict)]
                canary_map[og] = {"presence": [p for p in pres if p is not None], "copynumber": [p for p in copy if p is not None]}
            def emp_p(row):
                og = row.get("orthogroup_id")
                key = row.get("test")
                pobs = row.get("bayes_p")
                if og not in canary_map or pobs is None or np.isnan(pobs):
                    return np.nan
                if key == "gene_presence_enrichment":
                    perms = canary_map[og]["presence"]
                elif key == "gene_copynumber_enrichment":
                    perms = canary_map[og]["copynumber"]
                else:
                    return np.nan
                if not perms:
                    return np.nan
                # Empirical mid-p: proper tie handling (consistent with pipeline.py)
                lt = sum(1 for v in perms if v < pobs)
                eq = sum(1 for v in perms if v == pobs)
                return (1 + lt + 0.5 * eq) / (1 + len(perms))
            main_df["p_empirical"] = main_df.apply(emp_p, axis=1)
        except Exception:
            pass

        main_df = add_inference_stats(main_df)

        # Apply isotonic calibrator to main tests if provided (presence/copynumber)
        try:
            if args.calibrator and os.path.exists(args.calibrator):
                with open(args.calibrator, 'r') as fh:
                    cal = json.load(fh)
                pres = cal.get('presence') or {}
                copy = cal.get('copynumber') or {}
                px = list(map(float, pres.get('z', []) or [])); py = list(map(float, pres.get('p', []) or []))
                cx = list(map(float, copy.get('z', []) or [])); cy = list(map(float, copy.get('p', []) or []))
                def _iso_eval_inner(z, xs, ys):
                    try:
                        z = float(z)
                    except Exception:
                        return math.nan
                    if not xs or not math.isfinite(z):
                        return math.nan
                    from orthoglmm.nulls import apply_isotonic_calibrator
                    p = apply_isotonic_calibrator(np.array([z]), {"z": np.array(xs), "p": np.array(ys)})
                    return float(p[0])
                # If p_calibrated_iso missing or has NaN, fill from mapping
                if 'p_calibrated_iso' not in main_df.columns:
                    main_df['p_calibrated_iso'] = math.nan
                # Prefer z_beta if present, else use |z| from Wald
                zcol = 'z_beta' if 'z_beta' in main_df.columns else ('z' if 'z' in main_df.columns else None)
                if zcol is not None:
                    for test_name, xs, ys in [
                        ('gene_presence_enrichment', px, py),
                        ('gene_copynumber_enrichment', cx, cy),
                    ]:
                        mask = (main_df['test'] == test_name)
                        zvals = main_df.loc[mask, zcol].abs().astype(float)
                        filled = [ _iso_eval_inner(z, xs, ys) for z in zvals ]
                        # only overwrite where missing
                        cur = main_df.loc[mask, 'p_calibrated_iso']
                        main_df.loc[mask, 'p_calibrated_iso'] = [ c if (isinstance(c,float) and math.isfinite(c)) else f for c,f in zip(cur, filled) ]
                # FDR on calibrated p per test
                if 'p_calibrated_iso' in main_df.columns:
                    for test_name, sub in main_df.groupby('test'):
                        idx = sub.index
                        pvals = pd.to_numeric(sub['p_calibrated_iso'], errors='coerce').values
                        if np.all(np.isnan(pvals)):
                            continue
                        pvals = np.where(np.isnan(pvals), 1.0, pvals)
                        order = np.argsort(pvals)
                        ranked = pvals[order]
                        n = len(ranked)
                        adj = ranked * n / (np.arange(1, n + 1))
                        adj = np.minimum.accumulate(adj[::-1])[::-1]
                        fdrb = np.empty_like(adj)
                        fdrb[order] = np.clip(adj, 0, 1)
                        main_df.loc[idx, 'iso_fdr_bh'] = fdrb
        except Exception:
            pass
        # Gate calling: require Bayesian two-sided < 0.05 and empirical perm p < 0.1
        try:
            bayes_ok = (main_df.get("bayes_p").astype(float) < 0.05)
        except Exception:
            bayes_ok = pd.Series(False, index=main_df.index)
        try:
            emp_ok = (main_df.get("p_empirical").astype(float) < 0.1)
        except Exception:
            emp_ok = pd.Series(False, index=main_df.index)
        main_df["call_gate_strict"] = (bayes_ok & emp_ok)
        # Main-test priority score: neglog10(p_empirical or bayes_p) + 0.5*abf + 0.1*|effect|
        try:
            neglog_emp = -np.log10(np.clip(main_df.get("p_empirical", pd.Series(np.nan, index=main_df.index)).astype(float), 1e-300, 1))
            neglog_bayes = -np.log10(np.clip(main_df.get("bayes_p", pd.Series(np.nan, index=main_df.index)).astype(float), 1e-300, 1))
            neglog = neglog_emp.where(neglog_emp.notna(), neglog_bayes)
            abf = main_df.get("abf_log10", pd.Series(np.zeros(len(main_df)), index=main_df.index))
            eff_abs = np.abs(main_df["effect"].astype(float))
            main_df["priority"] = neglog + 0.5 * abf + 0.1 * eff_abs
        except Exception:
            pass
        main_df.to_csv(args.summary_csv, index=False)
    else:
        print("No main tests found.")

    if node_rows:
        nodes_df = pd.DataFrame(node_rows)
        # Add BH and Storey FDR on clade_bayes_p across all node tests
        try:
            if "clade_bayes_p" in nodes_df.columns:
                p = nodes_df["clade_bayes_p"].astype(float).fillna(1.0).values
                n = len(p)
                order = np.argsort(p)
                ranked = p[order]
                adj = ranked * n / (np.arange(1, n + 1))
                adj = np.minimum.accumulate(adj[::-1])[::-1]
                fdr = np.empty_like(adj)
                fdr[order] = np.clip(adj, 0, 1)
                nodes_df["fdr_bh"] = fdr
                # Storey q-values with lambda=0.5
                lam = 0.5
                pi0 = min(1.0, max(0.0, float(np.mean(p > lam) / (1.0 - lam))))
                q = pi0 * ranked * n / (np.arange(1, n + 1))
                q = np.minimum.accumulate(q[::-1])[::-1]
                qv = np.empty_like(q)
                qv[order] = np.clip(q, 0, 1)
                nodes_df["q_storey"] = qv

            # Approximate SE/z for nodes from CIs (fallback when clade_z_beta missing); ABF via Wakefield formula
            try:
                se_node = (nodes_df["clade_ci_high"] - nodes_df["clade_ci_low"]) / (2 * 1.96)
                z_node = nodes_df["clade_effect"] / se_node.replace(0, np.nan)
                nodes_df["z_wald"] = z_node
                # Wakefield ABF with prior sd = 2.0 (matches pipeline prior on slopes)
                W = 2.0 ** 2
                V = se_node ** 2
                r = V / (V + W)
                # log10 ABF = 0.5*log10(r) + 0.5*log10(e) * (z^2 * (1-r))
                nodes_df["abf_log10"] = 0.5 * np.log10(r) + 0.5 * (np.log(np.e) / np.log(10)) * (z_node ** 2 * (1 - r))
            except Exception:
                pass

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
                                z = abs(float(row.get("clade_effect"))) / max(float((row.get("clade_ci_high") - row.get("clade_ci_low")) / (2 * 1.96)), 1e-8)
                            except Exception:
                                z = None
                        if z is None or not np.isfinite(z):
                            return np.nan
                        val = _iso_eval(float(z), mapping)
                        return val if val is not None else np.nan
                    if mapping is not None:
                        nodes_df["clade_p_calibrated_iso"] = nodes_df.apply(_row_p, axis=1)
                        # FDR on calibrated p
                        p_emp = nodes_df["clade_p_calibrated_iso"].astype(float).fillna(1.0).values
                        order = np.argsort(p_emp)
                        ranked = p_emp[order]
                        m = len(ranked)
                        adj = ranked * m / (np.arange(1, m + 1))
                        adj = np.minimum.accumulate(adj[::-1])[::-1]
                        fdr_emp = np.empty_like(adj)
                        fdr_emp[order] = np.clip(adj, 0, 1)
                        nodes_df["iso_fdr_bh"] = fdr_emp
            except Exception:
                pass

            # Empirical node p-values using pooled node_canary_null pvals
            try:
                pooled_null: list[float] = []
                for r in recs:
                    nc = r.get("node_canary_null") or {}
                    pv = nc.get("pvals") or []
                    for v in pv:
                        try:
                            pooled_null.append(float(v))
                        except Exception:
                            pass
                if pooled_null:
                    pooled_null = [x for x in pooled_null if np.isfinite(x)]
                    if len(pooled_null) > 0 and "clade_bayes_p" in nodes_df.columns:
                        def emp_p_node(pobs: float) -> float:
                            if pobs is None or not np.isfinite(pobs):
                                return np.nan
                            c = sum(1 for v in pooled_null if v <= pobs)
                            return (1 + c) / (1 + len(pooled_null))
                        nodes_df["clade_p_empirical"] = nodes_df["clade_bayes_p"].apply(emp_p_node)
                        # BH and Storey on empirical p
                        p_emp = nodes_df["clade_p_empirical"].astype(float).fillna(1.0).values
                        order = np.argsort(p_emp)
                        ranked = p_emp[order]
                        m = len(ranked)
                        adj = ranked * m / (np.arange(1, m + 1))
                        adj = np.minimum.accumulate(adj[::-1])[::-1]
                        fdr_emp = np.empty_like(adj)
                        fdr_emp[order] = np.clip(adj, 0, 1)
                        nodes_df["emp_fdr_bh"] = fdr_emp
                        lam = 0.5
                        pi0 = min(1.0, max(0.0, float(np.mean(p_emp > lam) / (1.0 - lam))))
                        q = pi0 * ranked * m / (np.arange(1, m + 1))
                        q = np.minimum.accumulate(q[::-1])[::-1]
                        qv = np.empty_like(q)
                        qv[order] = np.clip(q, 0, 1)
                        nodes_df["emp_q_storey"] = qv
                        # Priority score for nodes: neglog10(p_empirical or bayes), + 0.5*abf, + 0.1*|effect|
                        neglog_emp = -np.log10(np.clip(nodes_df["clade_p_empirical"].astype(float), 1e-300, 1))
                        neglog_bayes = -np.log10(np.clip(nodes_df["clade_bayes_p"].astype(float), 1e-300, 1))
                        neglog = np.where(np.isfinite(neglog_emp), neglog_emp, neglog_bayes)
                        abf = nodes_df.get("abf_log10", pd.Series(np.zeros(len(nodes_df))))
                        eff_abs = np.abs(nodes_df["clade_effect"].astype(float))
                        nodes_df["priority"] = neglog + 0.5 * abf + 0.1 * eff_abs
            except Exception:
                pass
        except Exception:
            pass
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
                    lam_nodes = float(np.median(z ** 2) / _CHI2_MEDIAN_1DF)
                    extra = pd.DataFrame([{ "test": "node_tests", "lambda_gc": lam_nodes, "n": int(len(z)) }])
                    pd.concat([lambda_df, extra], ignore_index=True).to_csv(args.metrics_csv, index=False)
        except Exception:
            pass

        # Overdispersion summary (NB fits only) by test
        try:
            nb_df = main_df[(main_df["family"] == "nb") & main_df["overdisp_alpha_mean"].notna()]
            if not nb_df.empty:
                rows = []
                for test, sub in nb_df.groupby("test"):
                    vals = sub["overdisp_alpha_mean"].astype(float)
                    rows.append({
                        "test": test,
                        "mean_overdisp_alpha": float(vals.mean()),
                        "median_overdisp_alpha": float(vals.median()),
                        "n": int(vals.shape[0]),
                    })
                pd.DataFrame(rows).to_csv("summary_overdisp.csv", index=False)
        except Exception:
            pass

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
