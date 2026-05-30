import importlib

import numpy as np
import pandas as pd
import pytest

from orthoglmm.statistics import bh_fdr, mannwhitneyu_greater


def _load_module():
    return importlib.import_module("scripts.classify_toolkits")


def test_clade_stats_copy_mw_matches_shared_statistic():
    mod = _load_module()
    species = ["S1", "S2", "S3", "S4"]
    counts = pd.Series([4.0, 5.0, 1.0, 2.0], index=species)
    trait = pd.Series([1, 1, 0, 0], index=species)
    meta = pd.DataFrame({"clade": ["Formicidae"] * 4}, index=species)

    row = mod._clade_stats(counts, trait, meta, "clade", "Formicidae")
    expected = mannwhitneyu_greater([4.0, 5.0], [1.0, 2.0])

    np.testing.assert_allclose(
        row["formicidae_copy_mw_p"], expected["p"], rtol=0, atol=1e-12
    )
    assert row["formicidae_present_trait"] == 2
    assert row["formicidae_present_control"] == 2


def test_assign_fdr_preserves_invalid_pvalues_as_nan():
    mod = _load_module()
    rows = [
        {"formicidae_presence_fisher_p": 0.01, "formicidae_copy_mw_p": 0.03},
        {"formicidae_presence_fisher_p": -0.2, "formicidae_copy_mw_p": np.nan},
        {"formicidae_presence_fisher_p": 1.2, "formicidae_copy_mw_p": 1.0},
    ]

    mod._assign_fdr(rows, ["Formicidae"])

    np.testing.assert_allclose(
        [rows[0]["formicidae_presence_fisher_q"]],
        bh_fdr([0.01]),
        rtol=0,
        atol=1e-12,
    )
    assert np.isnan(rows[1]["formicidae_presence_fisher_q"])
    assert np.isnan(rows[2]["formicidae_presence_fisher_q"])
    assert np.isfinite(rows[0]["formicidae_copy_mw_q"])
    assert np.isnan(rows[1]["formicidae_copy_mw_q"])


def test_count_species_subset_and_node_summary_helpers(tmp_path):
    mod = _load_module()
    counts_path = tmp_path / "counts.tsv"
    counts_path.write_text(
        "Orthogroup\tS1\tS2\tS3\nOG1\t1\t0\t2\nOG2\t0\t1\t0\n",
        encoding="utf-8",
    )
    trait = pd.Series([1, 0], index=["S1", "S3"])

    header, species = mod._resolve_count_species(counts_path, trait, None)
    assert header == ["Orthogroup", "S1", "S2", "S3"]
    assert species == ["S1", "S3"]

    _, subset_species = mod._resolve_count_species(counts_path, trait, ["S3"])
    assert subset_species == ["S3"]

    with pytest.raises(ValueError, match="no overlapping"):
        mod._resolve_count_species(counts_path, pd.Series([1], index=["MISSING"]), None)

    counts_df = mod._load_count_subset(counts_path, ["OG2"], header, species)
    assert counts_df.index.tolist() == ["OG2"]
    assert counts_df.columns.tolist() == ["S1", "S3"]

    assert mod._load_node_summary(None).empty
    missing = tmp_path / "missing_nodes.csv"
    assert mod._load_node_summary(missing).empty

    node_path = tmp_path / "nodes.csv"
    pd.DataFrame({"node_id": ["n1"], "node_fdr": [0.01]}).to_csv(node_path, index=False)
    with pytest.raises(ValueError, match="orthogroup_id"):
        mod._load_node_summary(node_path)


def test_global_and_toolkit_row_helpers():
    mod = _load_module()
    species = ["S1", "S2", "S3", "S4"]
    counts = pd.Series([5.0, 0.0, 2.0, 0.0], index=species)
    trait = pd.Series([1, 1, 0, 0], index=species)
    summary = mod._global_count_summary(counts, trait)

    assert summary["global_present_species"] == 2
    assert summary["global_mean_copy_trait"] == 2.5
    assert summary["global_mean_copy_control"] == 1.0
    assert summary["global_prop_trait"] == 0.5
    assert summary["global_prop_control"] == 0.5

    stats_df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1"],
            "test_mode": ["presence_absence"],
            "z_score": [4.0],
            "fdr": [0.01],
        }
    )
    counts_df = pd.DataFrame([counts], index=["OG1"])
    meta = pd.DataFrame({"Family": ["Formicidae"] * 4}, index=species)
    node_df = pd.DataFrame(
        {"orthogroup_id": ["OG1"], "node_label": ["n1"], "node_fdr": [0.01]}
    )

    rows = mod._build_toolkit_rows(
        ogs=["OG1", "MISSING"],
        counts_df=counts_df,
        species=species,
        trait=trait,
        meta=meta,
        stats_df=stats_df,
        clades=("Formicidae",),
        node_df=node_df,
        node_alpha=0.05,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["orthogroup_id"] == "OG1"
    assert row["global_pa_z_score"] == 4.0
    assert row["node_significant_count"] == 1
    assert row["node_labels"] == "n1"
    assert row["formicidae_n"] == 4


def test_classify_toolkits_end_to_end_uses_global_clade_and_node_evidence(tmp_path):
    mod = _load_module()
    stats_path = tmp_path / "calibrated.csv"
    counts_path = tmp_path / "counts.tsv"
    phenotype_path = tmp_path / "phenotypes.tsv"
    node_path = tmp_path / "nodes.csv"
    out_path = tmp_path / "toolkits.csv"

    pd.DataFrame(
        [
            {
                "orthogroup_id": "OG1",
                "test_mode": "presence_absence",
                "z_score": 5.0,
                "beta": 1.4,
                "wald_p": 0.001,
                "p_value_calibrated": 0.01,
                "fdr": 0.01,
                "calibration_bin": "hi",
            },
            {
                "orthogroup_id": "OG1",
                "test_mode": "copy_number",
                "z_score": 3.0,
                "beta": 0.7,
                "wald_p": 0.01,
                "p_value_calibrated": 0.04,
                "fdr": 0.04,
                "calibration_bin": "mid",
            },
            {
                "orthogroup_id": "OG2",
                "test_mode": "presence_absence",
                "z_score": 2.0,
                "beta": 0.2,
                "wald_p": 0.2,
                "p_value_calibrated": 0.2,
                "fdr": 0.2,
                "calibration_bin": "lo",
            },
        ]
    ).to_csv(stats_path, index=False)
    pd.DataFrame(
        {
            "Orthogroup": ["OG1", "OG2"],
            "S1": [5, 0],
            "S2": [5, 0],
            "S3": [0, 0],
            "S4": [0, 0],
            "S5": [4, 1],
            "S6": [4, 1],
            "S7": [0, 1],
            "S8": [0, 1],
        }
    ).to_csv(counts_path, sep="\t", index=False)
    pd.DataFrame(
        {
            "Species": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
            "Family": [
                "Formicidae",
                "Formicidae",
                "Formicidae",
                "Formicidae",
                "Apidae",
                "Apidae",
                "Apidae",
                "Apidae",
            ],
            "Eusocial_binary": [1, 1, 0, 0, 1, 1, 0, 0],
        }
    ).to_csv(phenotype_path, sep="\t", index=False)
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1"],
            "node_id": ["n1", "n2"],
            "node_fdr": [0.01, 0.02],
        }
    ).to_csv(node_path, index=False)

    out = mod.classify_toolkits(
        calibrated_stats=stats_path,
        count_matrix=counts_path,
        phenotype_file=phenotype_path,
        out_csv=out_path,
        clades=("Formicidae", "Apidae"),
        top_n=5,
        fdr_threshold=0.05,
        alpha=1.0,
        fixed_threshold=0.9,
        node_summary=node_path,
    )

    assert out_path.exists()
    assert out.shape[0] == 1
    row = out.iloc[0]
    assert row["orthogroup_id"] == "OG1"
    assert row["toolkit_tag"] == "UNIVERSAL"
    assert int(row["node_significant_count"]) == 2
    assert row["node_labels"] == "n1;n2"
    assert np.isfinite(row["formicidae_presence_fisher_q"])
    assert np.isfinite(row["apidae_copy_mw_q"])
