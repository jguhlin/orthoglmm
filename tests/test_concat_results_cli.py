import json
import sys

import numpy as np
import pandas as pd
import pytest

from orthoglmm import concat_results


def test_concat_results_schema_helpers_cover_flat_nb_invalid_json_and_iso(tmp_path):
    invalid = tmp_path / "OG_BAD.json"
    invalid.write_text("{not json", encoding="utf-8")
    loaded = concat_results.load_json(invalid)
    assert loaded["orthogroup_id"] == "OG_BAD"
    assert "error" in loaded

    det_rows, det_nodes = concat_results.summarize_main_tests_deterministic(
        [
            {
                "orthogroup_id": "OG1",
                "model": "presence",
                "beta": 0.5,
                "z_beta": 2.0,
                "p_value": 0.04,
                "sigma_phylo": 0.1,
                "n_eff": 10,
                "method": "ridge",
                "rho_used": 0.2,
            },
            {
                "orthogroup_id": "OG1",
                "model": "copynumber",
                "beta": -0.2,
                "z_beta": -1.5,
                "wald_p": 0.13,
            },
            {
                "orthogroup_id": "OG1",
                "model": "node",
                "node_id": "n1",
                "beta": 1.1,
                "z_beta": 2.5,
                "wald_p": 0.01,
                "n_in_clade": 4,
                "n_total_subset": 20,
                "score_diff_prop": 0.4,
            },
            {"orthogroup_id": "OG1", "model": "error"},
            {"orthogroup_id": None, "model": "presence"},
        ]
    )
    assert [row["test"] for row in det_rows] == [
        "gene_presence_enrichment",
        "gene_copynumber_enrichment",
    ]
    assert det_rows[0]["family"] == "bernoulli"
    assert det_rows[1]["family"] == "poisson"
    assert det_nodes == [
        {
            "orthogroup_id": "OG1",
            "node_id": "n1",
            "clade_effect": 1.1,
            "clade_z_beta": 2.5,
            "clade_wald_p": 0.01,
            "n_in_clade": 4,
            "n_total_subset": 20,
            "score_diff_prop": 0.4,
            "method": None,
        }
    ]

    rec = {
        "orthogroup_id": "OG2",
        "gene_copynumber_enrichment": {
            "family": "nb",
            "effect_log_rate": 0.4,
            "ci_log_rate": [0.1, 0.7],
            "ci_rate_ratio": [1.1, 2.0],
            "rate_ratio": 1.5,
            "rate_ratio_point": 1.49,
            "phylo_var_mean": 0.3,
            "post_pr_gt0": 0.9,
            "post_pr_lt0": 0.1,
            "bayes_two_sided": 0.2,
            "p_calibrated_isotonic": 0.15,
            "p_calibrated_isotonic_refined": 0.12,
            "stat_z_beta": 1.8,
            "overdisp_alpha_mean": 0.6,
            "convergence": {
                "stalled": False,
                "stabilization_iter": 7,
                "final_loss": 1.2,
            },
        },
        "gene_loss_enrichment": {
            "effect_log_rate": -0.3,
            "ci_log_rate": [-0.6, 0.0],
            "ci_rate_ratio": [0.5, 1.0],
            "rate_ratio": 0.7,
        },
        "phenotype_vs_gene_random_slope": {
            "family": "logistic",
            "effect_logit": 0.2,
            "ci_logit": [-0.1, 0.5],
        },
        "node_tests": [{"error": "bad node"}, {"node_id": "n2", "clade_effect": 0.9}],
    }
    legacy_rows = concat_results.summarize_main_tests(rec)
    by_test = {row["test"]: row for row in legacy_rows}
    assert by_test["gene_copynumber_enrichment"]["overdisp_alpha_mean"] == 0.6
    assert by_test["gene_copynumber_enrichment"]["ratio_point"] == 1.49
    assert by_test["gene_loss_enrichment"]["ratio"] == 0.7
    assert by_test["phenotype_vs_gene_random_slope"]["family"] == "logistic"
    assert concat_results.summarize_node_tests(rec) == [
        {
            "orthogroup_id": "OG2",
            "node_id": "n2",
            "n_in_clade": None,
            "clade_effect": 0.9,
            "clade_ci_low": None,
            "clade_ci_high": None,
            "clade_odds_ratio": None,
            "clade_or_ci_low": None,
            "clade_or_ci_high": None,
            "clade_post_pr_gt0": None,
            "clade_post_pr_lt0": None,
            "clade_bayes_p": None,
            "stalled": None,
            "final_loss": None,
        }
    ]

    flat_rows = concat_results.summarize_main_tests(
        {
            "orthogroup_id": "OG3",
            "pa_enrichment_effect": 0.8,
            "pa_enrichment_ci_low": 0.2,
            "pa_enrichment_ci_high": 1.4,
            "pa_enrichment_final_elbo": -4.0,
            "pa_enrichment_phylo_var": 0.5,
        }
    )
    assert flat_rows[0]["test"] == "gene_presence_enrichment"
    assert flat_rows[0]["final_loss"] == -4.0

    assert concat_results._iso_eval(1.0, None) is None
    assert concat_results._iso_eval(1.0, ([], [])) is None
    assert concat_results._iso_eval(1.0, ([0.0, 2.0], [1.0, 0.0])) == pytest.approx(0.5)


def test_concat_results_main_no_files_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "concat_results",
            "--results_glob",
            "missing*.json",
            "--summary_csv",
            "main.csv",
            "--nodes_csv",
            "nodes.csv",
            "--metrics_csv",
            "metrics.csv",
        ],
    )

    concat_results.main()

    assert "No result files found" in capsys.readouterr().out
    assert not (tmp_path / "main.csv").exists()


def test_concat_results_main_writes_calibrated_main_node_and_metric_outputs(
    tmp_path, monkeypatch
):
    rec = {
        "orthogroup_id": "OG0001",
        "gene_presence_enrichment": {
            "family": "logistic",
            "effect_logit": 1.0,
            "ci_logit": [0.5, 1.5],
            "ci_or": [1.6, 4.5],
            "odds_ratio": 2.7,
            "phylo_var_mean": 0.2,
            "post_pr_gt0": 0.99,
            "post_pr_lt0": 0.01,
            "bayes_two_sided": 0.01,
            "stat_z_beta": 3.0,
        },
        "gene_copynumber_enrichment": {
            "family": "poisson",
            "effect_log_rate": 0.6,
            "ci_log_rate": [0.2, 1.0],
            "ci_rate_ratio": [1.2, 2.7],
            "rate_ratio": 1.8,
            "phylo_var_mean": 0.1,
            "post_pr_gt0": 0.95,
            "post_pr_lt0": 0.05,
            "bayes_two_sided": 0.08,
            "stat_z_beta": 2.0,
        },
        "ranking": {
            "presence": {"two_sided": 0.02, "neglog10_p": 1.7},
            "copynumber": {"two_sided": 0.10, "neglog10_p": 1.0},
        },
        "canary_null": {
            "presence": [{"bayes_two_sided": 0.20} for _ in range(25)],
            "copynumber": [{"bayes_two_sided": 0.05}, {"bayes_two_sided": "bad"}],
        },
        "node_tests": [
            {
                "node_id": "node_1",
                "n_in_clade": 4,
                "clade_effect": 1.2,
                "clade_ci_low": 0.4,
                "clade_ci_high": 2.0,
                "clade_odds_ratio": 3.3,
                "clade_or_ci_low": 1.5,
                "clade_or_ci_high": 7.4,
                "clade_post_pr_gt0": 0.99,
                "clade_post_pr_lt0": 0.01,
                "clade_bayes_two_sided": 0.02,
                "convergence": {"stalled": False},
                "clade_final_elbo": -12.0,
            }
        ],
        "node_canary_null": {"pvals": [0.10, 0.30, "bad", -1.0, 1.2]},
    }
    (tmp_path / "OG0001.json").write_text(json.dumps(rec))
    calibrator = {
        "presence": {"z": [0.0, 3.0], "p": [1.0, 0.01]},
        "copynumber": {"z": [0.0, 2.0], "p": [1.0, 0.05]},
        "node": {"z": [0.0, 2.94], "p": [1.0, 0.02]},
    }
    cal_path = tmp_path / "calibrator.json"
    cal_path.write_text(json.dumps(calibrator))
    main_csv = tmp_path / "main.csv"
    nodes_csv = tmp_path / "nodes.csv"
    metrics_csv = tmp_path / "metrics.csv"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "concat_results",
            "--results_glob",
            "OG*.json",
            "--summary_csv",
            str(main_csv),
            "--nodes_csv",
            str(nodes_csv),
            "--metrics_csv",
            str(metrics_csv),
            "--calibrator",
            str(cal_path),
            "--node_calibrator",
            str(cal_path),
        ],
    )

    concat_results.main()

    main_df = pd.read_csv(main_csv)
    nodes_df = pd.read_csv(nodes_csv)
    metrics_df = pd.read_csv(metrics_csv)

    assert set(main_df["test"]) == {
        "gene_presence_enrichment",
        "gene_copynumber_enrichment",
    }
    assert {
        "p_empirical",
        "fdr",
        "iso_fdr_bh",
        "priority",
        "call_gate_strict",
    }.issubset(main_df.columns)
    assert bool(
        main_df.loc[
            main_df["test"].eq("gene_presence_enrichment"), "call_gate_strict"
        ].iloc[0]
    )
    assert np.isfinite(main_df["priority"]).all()

    assert nodes_df.loc[0, "node_id"] == "node_1"
    assert {
        "fdr_bh",
        "clade_p_calibrated_iso",
        "clade_p_empirical",
        "emp_fdr_bh",
        "priority",
    }.issubset(nodes_df.columns)
    assert np.isfinite(nodes_df.loc[0, "priority"])

    assert "node_tests" in set(metrics_df["test"])
    assert np.isfinite(metrics_df["lambda_gc"]).any()
