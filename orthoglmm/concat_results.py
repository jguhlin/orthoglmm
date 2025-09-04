import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_json(path: Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        return {"orthogroup_id": path.stem, "error": str(e)}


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
    # Approximate SE from 95% CI, then Wald z and p-values
    df = df.copy()
    se = (df["ci_high"] - df["ci_low"]) / (2 * 1.96)
    df["z"] = df["effect"] / se.replace(0, np.nan)
    # two-sided p using erf via vectorization: p = 2*(1 - Phi(|z|))
    zabs = df["z"].abs().astype(float)
    erf_vec = np.vectorize(math.erf)
    df["pval"] = 2 * (1 - 0.5 * (1 + erf_vec(zabs / math.sqrt(2))))
    # Benjamini-Hochberg FDR per test type
    for test_name, sub in df.groupby("test"):
        idx = sub.index
        pvals = sub["pval"].values
        order = np.argsort(pvals)
        ranked = pvals[order]
        n = len(ranked)
        adj = ranked * n / (np.arange(1, n + 1))
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        fdr = np.empty_like(adj)
        fdr[order] = np.clip(adj, 0, 1)
        df.loc[idx, "fdr"] = fdr

    # Bayesian tail probability FDR (if available)
    if "bayes_p" in df.columns:
        for test_name, sub in df.groupby("test"):
            idx = sub.index
            pvals = sub["bayes_p"].values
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
    return df


def lambda_gc(df: pd.DataFrame) -> pd.DataFrame:
    # Compute genomic control lambda: median(chi2) / 0.456 for 1 df, by test
    rows = []
    for test, sub in df.groupby("test"):
        z2 = (sub["z"].dropna() ** 2).values
        if z2.size == 0:
            lam = np.nan
        else:
            lam = np.median(z2) / 0.456
        rows.append({"test": test, "lambda_gc": lam, "n": int(sub.shape[0])})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description="Concatenate orthoglmm JSON results into tidy CSVs",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results_glob", default="OG*.json", help="Glob to JSON results to include")
    p.add_argument("--summary_csv", default="summary_main_tests.csv", help="Output CSV for main tests")
    p.add_argument("--nodes_csv", default="summary_node_tests.csv", help="Output CSV for node tests")
    p.add_argument("--metrics_csv", default="summary_metrics.csv", help="Output CSV for QC metrics (lambda GC)")
    args = p.parse_args()

    files = [Path(x) for x in glob.glob(args.results_glob)]
    if not files:
        print("No result files found for glob:", args.results_glob)
        return

    recs = [load_json(f) for f in files]
    main_rows: list[dict] = []
    node_rows: list[dict] = []
    for r in recs:
        main_rows.extend(summarize_main_tests(r))
        node_rows.extend(summarize_node_tests(r))

    main_df = pd.DataFrame(main_rows)
    if not main_df.empty:
        main_df = add_inference_stats(main_df)
        main_df.to_csv(args.summary_csv, index=False)
    else:
        print("No main tests found.")

    if node_rows:
        pd.DataFrame(node_rows).to_csv(args.nodes_csv, index=False)

    if not main_df.empty:
        lambda_df = lambda_gc(main_df)
        lambda_df.to_csv(args.metrics_csv, index=False)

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
