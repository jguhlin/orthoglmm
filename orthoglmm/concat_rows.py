"""Row summarization helpers for concat_results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


def summarize_main_tests_deterministic(
    rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Summarize deterministic ridge/GC JSON rows from run_solver_on_real_data."""

    main_rows: list[dict] = []
    node_rows: list[dict] = []
    for row in rows:
        _append_deterministic_row(row, main_rows, node_rows)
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


def _deterministic_main_row(row: dict, og: str, model: str) -> dict:
    test = _deterministic_main_test(model)
    family = "bernoulli" if model == "presence" else "poisson"
    beta = row.get("beta")
    z = row.get("z_beta")
    p = row.get("p_value", row.get("wald_p"))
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
        "sigma_phylo": row.get("sigma_phylo"),
        "n_eff": row.get("n_eff"),
        "method": row.get("method"),
        "rho_blend": row.get("rho_blend"),
        "rho_used": row.get("rho_used"),
        "ridge_lambda": row.get("ridge_lambda"),
    }


def _deterministic_main_test(model: str) -> str:
    if model == "presence":
        return "gene_presence_enrichment"
    return "gene_copynumber_enrichment"


def _deterministic_node_row(row: dict, og: str) -> dict:
    z = row.get("z_beta")
    p = row.get("p_value", row.get("wald_p"))
    return {
        "orthogroup_id": og,
        "node_id": row.get("node_id"),
        "clade_effect": row.get("beta"),
        "clade_z_beta": z,
        "clade_wald_p": p,
        "n_in_clade": row.get("n_in_clade"),
        "n_total_subset": row.get("n_total_subset"),
        "score_diff_prop": row.get("score_diff_prop"),
        "method": row.get("method"),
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
    payload = rec[config.key]
    ci_low, ci_high = _pair_values(payload.get(config.ci_key))
    convergence = payload.get("convergence") or {}
    row = {
        "orthogroup_id": og,
        "test": config.key,
        "family": payload.get("family", config.family),
        "effect": payload.get(config.eff_key, np.nan),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "convergence_stalled": convergence.get("stalled"),
        "stabilization_iter": convergence.get("stabilization_iter"),
        "final_loss": convergence.get("final_loss"),
        "post_pr_gt0": payload.get("post_pr_gt0"),
        "post_pr_lt0": payload.get("post_pr_lt0"),
        "bayes_p": payload.get("bayes_two_sided"),
        "p_calibrated_iso": payload.get("p_calibrated_isotonic"),
        "p_calibrated_iso_refined": payload.get("p_calibrated_isotonic_refined"),
        "z_beta": payload.get("stat_z_beta"),
    }
    if row["family"] == "nb":
        row["overdisp_alpha_mean"] = payload.get("overdisp_alpha_mean")
    if config.ratio_key:
        _add_ratio_fields(row, payload, config.ratio_key, config.ci_ratio_key)
    if config.var_key:
        row["phylo_var_mean"] = payload.get(config.var_key)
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
    for node in rec.get("node_tests", []) or []:
        if "error" in node:
            continue
        rows.append(_node_test_row(node, og))
    return rows


def _node_test_row(node: dict, og: str | None) -> dict:
    return {
        "orthogroup_id": og,
        "node_id": node.get("node_id"),
        "n_in_clade": node.get("n_in_clade"),
        "clade_effect": node.get("clade_effect"),
        "clade_ci_low": node.get("clade_ci_low"),
        "clade_ci_high": node.get("clade_ci_high"),
        "clade_odds_ratio": node.get("clade_odds_ratio"),
        "clade_or_ci_low": node.get("clade_or_ci_low"),
        "clade_or_ci_high": node.get("clade_or_ci_high"),
        "clade_post_pr_gt0": node.get("clade_post_pr_gt0"),
        "clade_post_pr_lt0": node.get("clade_post_pr_lt0"),
        "clade_bayes_p": node.get("clade_bayes_two_sided"),
        "stalled": (node.get("convergence") or {}).get("stalled"),
        "final_loss": node.get("clade_final_elbo"),
    }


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
        main, nodes = summarize_main_tests_deterministic(rows)
        main_rows.extend(main)
        node_rows.extend(nodes)
    return main_rows, node_rows


def _summarize_structured_records(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    main_rows: list[dict] = []
    node_rows: list[dict] = []
    for rec in recs:
        main_rows.extend(summarize_main_tests(rec))
        node_rows.extend(summarize_node_tests(rec))
    return main_rows, node_rows
