import numpy as np
import pandas as pd

from orthoglmm.concat_results import add_inference_stats


def make_df():
    # Three synthetic rows for one test type with simple CIs
    # effect ~ 0.5 with CI width implying SE ~ 0.1
    rows = [
        {
            "orthogroup_id": "OG1",
            "test": "gene_presence_enrichment",
            "effect": 0.5,
            "ci_low": 0.304,
            "ci_high": 0.696,
            "bayes_p": 0.001,
        },
        {
            "orthogroup_id": "OG2",
            "test": "gene_presence_enrichment",
            "effect": 0.4,
            "ci_low": 0.204,
            "ci_high": 0.596,
            "bayes_p": 0.01,
        },
        {
            "orthogroup_id": "OG3",
            "test": "gene_presence_enrichment",
            "effect": 0.05,
            "ci_low": -0.146,
            "ci_high": 0.246,
            "bayes_p": 0.2,
        },
    ]
    return pd.DataFrame(rows)


def test_add_inference_stats_bh_and_storey():
    df = make_df()
    out = add_inference_stats(df)
    assert set(["z", "pval"]).issubset(out.columns)
    assert set(["fdr_bayes", "q_bayes_storey"]).issubset(out.columns)
    # FDR should be within [0,1]
    assert np.all((out["fdr_bayes"].values >= 0) & (out["fdr_bayes"].values <= 1))
    assert np.all(
        (out["q_bayes_storey"].values >= 0) & (out["q_bayes_storey"].values <= 1)
    )


def test_abf_and_priority_like_metric():
    df = make_df()
    out = add_inference_stats(df)
    # ABF should exist and be finite
    assert "abf_log10" in out.columns
    assert np.all(np.isfinite(out["abf_log10"].values))
