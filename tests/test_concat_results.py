import warnings

import numpy as np
import pandas as pd

from orthoglmm import concat_results


def test_summarize_records_accepts_empty_input():
    assert concat_results._summarize_records([]) == ([], [])


def test_summarize_records_dispatches_deterministic_and_structured_rows():
    deterministic_rows = [
        {
            "orthogroup_id": "OG1",
            "model": "presence",
            "beta": 0.5,
            "z_beta": 2.0,
            "p_value": 0.04,
        },
        {
            "orthogroup_id": "OG1",
            "model": "node",
            "node_id": "n1",
            "beta": -0.25,
            "wald_p": 0.2,
        },
    ]

    main_rows, node_rows = concat_results._summarize_records([deterministic_rows])

    assert main_rows == [
        {
            "orthogroup_id": "OG1",
            "test": "gene_presence_enrichment",
            "family": "bernoulli",
            "effect": 0.5,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "z": 2.0,
            "wald_p": 0.04,
            "p_value": 0.04,
            "sigma_phylo": None,
            "n_eff": None,
            "method": None,
            "rho_blend": None,
            "rho_used": None,
            "ridge_lambda": None,
        }
    ]
    assert node_rows[0]["node_id"] == "n1"
    assert node_rows[0]["clade_effect"] == -0.25

    structured = {
        "orthogroup_id": "OG2",
        "gene_presence_enrichment": {
            "family": "logistic",
            "effect_logit": 1.0,
            "ci_logit": [0.5, 1.5],
            "ci_or": [1.6, 4.5],
            "odds_ratio": 2.7,
            "phylo_var_mean": 0.2,
            "post_pr_gt0": 0.99,
            "post_pr_lt0": 0.01,
            "bayes_two_sided": 0.02,
            "stat_z_beta": 2.3,
        },
        "ranking": {"presence": {"two_sided": 0.03, "neglog10_p": 1.5}},
        "node_tests": [{"node_id": "n2", "clade_effect": 0.9}],
    }

    structured_main, structured_nodes = concat_results._summarize_records([structured])

    assert structured_main[0]["test"] == "gene_presence_enrichment"
    assert structured_main[0]["ratio"] == 2.7
    assert structured_main[0]["rank_two_sided"] == 0.03
    assert structured_nodes[0]["node_id"] == "n2"


def test_legacy_and_node_summarizers_skip_missing_and_error_rows():
    rec = {
        "orthogroup_id": "OG3",
        "pa_enrichment_effect": -0.5,
        "pa_enrichment_ci_low": -1.0,
        "pa_enrichment_ci_high": -0.1,
        "pa_enrichment_final_elbo": -4.0,
        "pa_enrichment_phylo_var": 0.4,
        "node_tests": [{"error": "bad"}, {"node_id": "n3", "clade_effect": 1.2}],
    }

    main = concat_results.summarize_main_tests(rec)
    nodes = concat_results.summarize_node_tests(rec)

    assert len(main) == 1
    assert main[0]["test"] == "gene_presence_enrichment"
    assert main[0]["family"] == "logistic"
    assert main[0]["final_loss"] == -4.0
    assert nodes == [
        {
            "orthogroup_id": "OG3",
            "node_id": "n3",
            "n_in_clade": None,
            "clade_effect": 1.2,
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


def test_overdispersion_summary_rows_and_warning_path(monkeypatch):
    main_df = pd.DataFrame(
        {
            "test": ["copy", "copy", "presence"],
            "family": ["nb", "nb", "logistic"],
            "overdisp_alpha_mean": [0.2, 0.6, 1.5],
        }
    )

    rows = concat_results._overdispersion_rows(main_df)
    summary = concat_results._overdispersion_summary_row("copy", rows)

    assert rows["test"].tolist() == ["copy", "copy"]
    assert summary == {
        "test": "copy",
        "mean_overdisp_alpha": 0.4,
        "median_overdisp_alpha": 0.4,
        "n": 2,
    }
    assert concat_results._overdispersion_rows(pd.DataFrame({"test": ["x"]})).empty

    def broken_to_csv(self, *_args, **_kwargs):
        raise OSError("cannot write")

    monkeypatch.setattr(pd.DataFrame, "to_csv", broken_to_csv)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        concat_results._write_overdispersion_summary(main_df)

    assert any(
        "Could not write overdispersion summary" in str(w.message) for w in caught
    )
