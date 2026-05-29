import json
import sys

import numpy as np
import pandas as pd

from orthoglmm import concat_results


def test_concat_results_main_writes_calibrated_main_node_and_metric_outputs(tmp_path, monkeypatch):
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

    assert set(main_df["test"]) == {"gene_presence_enrichment", "gene_copynumber_enrichment"}
    assert {"p_empirical", "fdr", "iso_fdr_bh", "priority", "call_gate_strict"}.issubset(main_df.columns)
    assert bool(main_df.loc[main_df["test"].eq("gene_presence_enrichment"), "call_gate_strict"].iloc[0])
    assert np.isfinite(main_df["priority"]).all()

    assert nodes_df.loc[0, "node_id"] == "node_1"
    assert {"fdr_bh", "clade_p_calibrated_iso", "clade_p_empirical", "emp_fdr_bh", "priority"}.issubset(nodes_df.columns)
    assert np.isfinite(nodes_df.loc[0, "priority"])

    assert "node_tests" in set(metrics_df["test"])
    assert np.isfinite(metrics_df["lambda_gc"]).any()
