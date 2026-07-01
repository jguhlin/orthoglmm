import argparse
from dataclasses import dataclass
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.concat_inference import (
    _CHI2_MEDIAN_1DF,
    _finite_numeric_array,
    add_inference_stats,
    lambda_gc,
)
from orthoglmm.concat_main import (
    _add_main_empirical_pvalues,
    _add_main_gate_and_priority,
    _apply_main_isotonic_calibrator,
    _canary_pvalue_map,
    _fill_main_iso_for_test,
    _iso_eval,
    _iso_eval_main,
    _load_main_calibrator_maps,
    _main_iso_z_column,
    _process_main_df,
    _refresh_main_iso_fdr,
)
from orthoglmm.concat_nodes import (
    _append_node_lambda,
    _process_nodes_df,
)

__all__ = [
    "_CHI2_MEDIAN_1DF",
    "_add_main_empirical_pvalues",
    "_add_main_gate_and_priority",
    "_apply_main_isotonic_calibrator",
    "_canary_pvalue_map",
    "_fill_main_iso_for_test",
    "_finite_numeric_array",
    "_iso_eval",
    "_iso_eval_main",
    "_load_main_calibrator_maps",
    "_main_iso_z_column",
    "_refresh_main_iso_fdr",
    "LEGACY_PREFIX_MAP",
    "MAIN_TEST_CONFIGS",
    "add_inference_stats",
    "build_parser",
    "lambda_gc",
    "load_json",
    "main",
    "summarize_main_tests",
    "summarize_main_tests_deterministic",
    "summarize_node_tests",
]


@dataclass(frozen=True)
class _MainTestConfig:
    key: str
    family: str | None
    ratio_key: str | None
    eff_key: str
    ci_key: str
    ci_ratio_key: str | None
    var_key: str | None


MAIN_TEST_CONFIGS = [
    _MainTestConfig(
        key="gene_presence_enrichment",
        family="logistic",
        ratio_key="odds_ratio",
        eff_key="effect_logit",
        ci_key="ci_logit",
        ci_ratio_key="ci_or",
        var_key="phylo_var_mean",
    ),
    _MainTestConfig(
        key="gene_copynumber_enrichment",
        family=None,
        ratio_key="rate_ratio",
        eff_key="effect_log_rate",
        ci_key="ci_log_rate",
        ci_ratio_key="ci_rate_ratio",
        var_key="phylo_var_mean",
    ),
    _MainTestConfig(
        key="gene_duplication_enrichment",
        family=None,
        ratio_key="rate_ratio",
        eff_key="effect_log_rate",
        ci_key="ci_log_rate",
        ci_ratio_key="ci_rate_ratio",
        var_key="phylo_var_mean",
    ),
    _MainTestConfig(
        key="gene_loss_enrichment",
        family=None,
        ratio_key="rate_ratio",
        eff_key="effect_log_rate",
        ci_key="ci_log_rate",
        ci_ratio_key="ci_rate_ratio",
        var_key="phylo_var_mean",
    ),
    _MainTestConfig(
        key="phenotype_vs_gene_random_slope",
        family="logistic",
        ratio_key=None,
        eff_key="effect_logit",
        ci_key="ci_logit",
        ci_ratio_key=None,
        var_key=None,
    ),
]

LEGACY_PREFIX_MAP = {
    "gene_presence_enrichment": "pa_enrichment",
    "gene_copynumber_enrichment": "cn_enrichment",
    "gene_duplication_enrichment": "dup_enrichment",
    "gene_loss_enrichment": "loss_enrichment",
    "phenotype_vs_gene_random_slope": "pa_rs",
}

_DETERMINISTIC_MAIN_MODELS = {"presence", "copynumber"}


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
        _append_deterministic_row(r, main_rows, node_rows)
    return main_rows, node_rows


def _append_deterministic_row(
    row: dict, main_rows: list[dict], node_rows: list[dict]
) -> None:
    og = row.get("orthogroup_id")
    model = row.get("model")
    if not og or not model:
        return
    if model in _DETERMINISTIC_MAIN_MODELS:
        main_rows.append(_deterministic_main_row(row, og, model))
        return
    if model == "node":
        node_rows.append(_deterministic_node_row(row, og))


def _deterministic_main_row(r: dict, og: str, model: str) -> dict:
    test = _deterministic_main_test(model)
    family = "bernoulli" if model == "presence" else "poisson"
    beta = r.get("beta")
    z = r.get("z_beta")
    p = r.get("p_value", r.get("wald_p"))
    return {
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


def _deterministic_main_test(model: str) -> str:
    if model == "presence":
        return "gene_presence_enrichment"
    return "gene_copynumber_enrichment"


def _deterministic_node_row(r: dict, og: str) -> dict:
    z = r.get("z_beta")
    p = r.get("p_value", r.get("wald_p"))
    return {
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


def _pair_values(values) -> tuple[object, object]:
    pair = values or [np.nan, np.nan]
    return pair[0], pair[1]


def _add_ranking_fields(row: dict, rec: dict, key: str) -> None:
    if not isinstance(rec.get("ranking"), dict):
        return
    ranking_key = _ranking_key_for_test(key)
    if ranking_key is None:
        return
    rank_block = rec["ranking"].get(ranking_key)
    if isinstance(rank_block, dict):
        row["rank_two_sided"] = rank_block.get("two_sided")
        row["rank_neglog10p"] = rank_block.get("neglog10_p")


def _ranking_key_for_test(key: str) -> str | None:
    if key == "gene_presence_enrichment":
        return "presence"
    if key == "gene_copynumber_enrichment":
        return "copynumber"
    return None


def _structured_main_row(
    rec: dict,
    og: str | None,
    config: _MainTestConfig,
) -> dict | None:
    if config.key not in rec:
        return None
    d = rec[config.key]
    ci_low, ci_high = _pair_values(d.get(config.ci_key))
    convergence = d.get("convergence") or {}
    row = {
        "orthogroup_id": og,
        "test": config.key,
        "family": d.get("family", config.family),
        "effect": d.get(config.eff_key, np.nan),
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
    if config.ratio_key:
        _add_ratio_fields(row, d, config.ratio_key, config.ci_ratio_key)
    if config.var_key:
        row["phylo_var_mean"] = d.get(config.var_key)
    _add_ranking_fields(row, rec, config.key)
    return row


def _add_ratio_fields(
    row: dict, payload: dict, ratio_key: str, ci_ratio_key: str | None
) -> None:
    ratio_ci_low, ratio_ci_high = _pair_values(payload.get(ci_ratio_key))
    row["ratio"] = payload.get(ratio_key, np.nan)
    row["ratio_ci_low"] = ratio_ci_low
    row["ratio_ci_high"] = ratio_ci_high
    row["ratio_point"] = payload.get(f"{ratio_key}_point", np.nan)


def _legacy_main_row(
    rec: dict,
    og: str | None,
    config: _MainTestConfig,
) -> dict | None:
    prefix = LEGACY_PREFIX_MAP[config.key]
    eff = rec.get(f"{prefix}_effect")
    if eff is None:
        return None
    return {
        "orthogroup_id": og,
        "test": config.key,
        "family": config.family,
        "effect": eff,
        "ci_low": rec.get(f"{prefix}_ci_low"),
        "ci_high": rec.get(f"{prefix}_ci_high"),
        "final_loss": rec.get(f"{prefix}_final_elbo"),
        "phylo_var_mean": rec.get(f"{prefix}_phylo_var"),
    }


def summarize_main_tests(rec: dict) -> list[dict]:
    og = rec.get("orthogroup_id")
    out = []
    for config in MAIN_TEST_CONFIGS:
        row = _structured_main_row(rec, og, config)
        if row is None:
            row = _legacy_main_row(rec, og, config)
        if row is not None:
            out.append(row)
    return out


def summarize_node_tests(rec: dict) -> list[dict]:
    og = rec.get("orthogroup_id")
    rows = []
    for nd in rec.get("node_tests", []) or []:
        if "error" in nd:
            continue
        rows.append(_node_test_row(nd, og))
    return rows


def _node_test_row(nd: dict, og: str | None) -> dict:
    return {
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
    if not recs:
        return [], []
    if isinstance(recs[0], list):
        return _summarize_deterministic_records(recs)
    return _summarize_structured_records(recs)


def _summarize_deterministic_records(recs: list) -> tuple[list[dict], list[dict]]:
    main_rows: list[dict] = []
    node_rows: list[dict] = []
    for rows in recs:
        if not isinstance(rows, list):
            continue
        mr, nr = summarize_main_tests_deterministic(rows)
        main_rows.extend(mr)
        node_rows.extend(nr)
    return main_rows, node_rows


def _summarize_structured_records(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    main_rows: list[dict] = []
    node_rows: list[dict] = []
    for rec in recs:
        main_rows.extend(summarize_main_tests(rec))
        node_rows.extend(summarize_node_tests(rec))
    return main_rows, node_rows


def _write_overdispersion_summary(main_df: pd.DataFrame) -> None:
    try:
        nb_df = _overdispersion_rows(main_df)
        if nb_df.empty:
            return
        rows = [
            _overdispersion_summary_row(test, sub)
            for test, sub in nb_df.groupby("test")
        ]
        pd.DataFrame(rows).to_csv("summary_overdisp.csv", index=False)
    except Exception as exc:
        warnings.warn(f"Could not write overdispersion summary: {exc}", RuntimeWarning)


def _overdispersion_rows(main_df: pd.DataFrame) -> pd.DataFrame:
    if "overdisp_alpha_mean" not in main_df.columns:
        return pd.DataFrame()
    return main_df[(main_df["family"] == "nb") & main_df["overdisp_alpha_mean"].notna()]


def _overdispersion_summary_row(test: str, sub: pd.DataFrame) -> dict:
    vals = sub["overdisp_alpha_mean"].astype(float)
    return {
        "test": test,
        "mean_overdisp_alpha": float(vals.mean()),
        "median_overdisp_alpha": float(vals.median()),
        "n": int(vals.shape[0]),
    }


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
