from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.pfam_annotation import (
    annotate_pfam_outputs,
    annotate_results_dataframe,
    build_orthofinder_feature_gene_map,
    parse_pfam_domtblout,
    parse_pfam_hmm_dat,
    protein_architectures,
    summarize_pfam_for_features,
)


def _write_orthofinder_fixture(base: Path) -> None:
    (base / "Orthogroups").mkdir(parents=True)
    (base / "Orthogroups" / "Orthogroups.tsv").write_text(
        "Orthogroup\tA\tB\n" "OG0001\tA_g1, A_g2\tB_g1\n" "OG0002\tA_x1\t\n",
        encoding="utf-8",
    )
    hog_dir = base / "Phylogenetic_Hierarchical_Orthogroups"
    hog_dir.mkdir()
    (hog_dir / "N0.tsv").write_text(
        "HOG\tOG\tA\tB\n"
        "HOG0001\tOG0001\tA_g1, A_g2\tB_g1\n"
        "HOG0002\tOG0002\tA_x1\t\n",
        encoding="utf-8",
    )


def _write_pfam_files(tmp_path: Path) -> tuple[Path, Path]:
    dat = tmp_path / "Pfam-A.hmm.dat"
    dat.write_text(
        "#=GF ID Kinase\n"
        "#=GF AC PF00001.1\n"
        "#=GF DE Protein kinase domain\n"
        "#=GF CL CL0016\n"
        "//\n"
        "#=GF ID SH3\n"
        "#=GF AC PF00002.3\n"
        "#=GF DE SH3 domain\n"
        "//\n",
        encoding="utf-8",
    )
    domtblout = tmp_path / "pfam.domtblout"
    domtblout.write_text(
        "# target name accession tlen query name accession qlen ...\n"
        "Kinase PF00001.1 100 A_g1 - 300 1e-20 80.0 0.0 1 1 1e-22 1e-20 80.0 0.0 1 90 10 100 8 105 0.98 kinase desc\n"
        "SH3 PF00002.3 60 A_g1 - 300 1e-10 50.0 0.0 1 1 1e-12 1e-10 50.0 0.0 1 50 150 210 145 215 0.95 sh3 desc\n"
        "Kinase PF00001.1 100 B_g1 - 250 1e-15 70.0 0.0 1 1 1e-17 1e-15 70.0 0.0 1 88 12 102 10 106 0.97 kinase desc\n",
        encoding="utf-8",
    )
    return domtblout, dat


def test_pfam_domtblout_and_metadata_parsers_handle_multi_domain_proteins(
    tmp_path: Path,
):
    domtblout, dat = _write_pfam_files(tmp_path)

    entries = parse_pfam_hmm_dat(dat)
    hits = parse_pfam_domtblout(domtblout)
    arch = protein_architectures(hits, entries)

    assert entries["Kinase"].description == "Protein kinase domain"
    assert entries["PF00001"].clan == "CL0016"
    assert len(hits) == 3
    assert arch["A_g1"] == "Kinase|SH3"
    assert arch["B_g1"] == "Kinase"


def test_pfam_summary_handles_no_hit_features_and_hogs(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path / "Results")
    domtblout, dat = _write_pfam_files(tmp_path)
    entries = parse_pfam_hmm_dat(dat)
    hits = parse_pfam_domtblout(domtblout)
    feature_genes = build_orthofinder_feature_gene_map(tmp_path / "Results")

    summary = summarize_pfam_for_features(
        feature_genes=feature_genes,
        hits=hits,
        entries=entries,
    ).set_index("feature_id")

    assert feature_genes["OG0001"] == {"A_g1", "A_g2", "B_g1"}
    assert feature_genes["HOG:N0:HOG0001"] == {"A_g1", "A_g2", "B_g1"}
    assert summary.loc["OG0001", "n_genes_with_pfam"] == 2
    np.testing.assert_allclose(summary.loc["OG0001", "pfam_coverage"], 2 / 3)
    assert summary.loc["OG0001", "domain_architecture_consensus"] == "Kinase"
    assert summary.loc["OG0001", "n_domain_architectures"] == 2
    assert summary.loc["OG0002", "n_genes_with_pfam"] == 0
    assert summary.loc["OG0002", "top_pfam_ids"] == ""


def test_pfam_annotation_preserves_statistical_result_columns(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path / "Results")
    domtblout, dat = _write_pfam_files(tmp_path)
    entries = parse_pfam_hmm_dat(dat)
    hits = parse_pfam_domtblout(domtblout)
    summary = summarize_pfam_for_features(
        feature_genes=build_orthofinder_feature_gene_map(tmp_path / "Results"),
        hits=hits,
        entries=entries,
    )
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG0001", "OG0002"],
            "wald_p": [0.01, 0.5],
            "p_val_calibrated": [0.02, 0.6],
            "fdr": [0.04, 0.6],
            "empirical_p": [0.02, 0.6],
            "empirical_q": [0.04, 0.6],
            "calibration_status": ["ok", "ok"],
        }
    )

    annotated = annotate_results_dataframe(df, summary)

    pd.testing.assert_series_equal(annotated["wald_p"], df["wald_p"])
    pd.testing.assert_series_equal(
        annotated["p_val_calibrated"], df["p_val_calibrated"]
    )
    pd.testing.assert_series_equal(annotated["fdr"], df["fdr"])
    pd.testing.assert_series_equal(annotated["empirical_p"], df["empirical_p"])
    pd.testing.assert_series_equal(annotated["empirical_q"], df["empirical_q"])
    pd.testing.assert_series_equal(
        annotated["calibration_status"], df["calibration_status"]
    )
    assert annotated.loc[0, "top_pfam_ids"] == "Kinase;SH3"
    assert annotated.loc[1, "pfam_coverage"] == 0.0


def test_annotate_pfam_outputs_writes_expected_files(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path / "Results")
    domtblout, dat = _write_pfam_files(tmp_path)
    results = tmp_path / "stats.csv"
    pd.DataFrame(
        {
            "feature_id": ["HOG:N0:HOG0001", "missing"],
            "wald_p": [0.01, 0.9],
        }
    ).to_csv(results, index=False)

    outputs = annotate_pfam_outputs(
        results=results,
        orthofinder=tmp_path / "Results",
        pfam_domtblout=domtblout,
        pfam_hmm_dat=dat,
        out=tmp_path / "pfam_out",
        argv=["orthoglmm-tools", "annotate-pfam"],
    )

    annotated = pd.read_csv(tmp_path / "pfam_out" / "stats.csv", keep_default_na=False)
    assert annotated["top_pfam_ids"].tolist() == ["Kinase;SH3", ""]
    assert Path(outputs["feature_summary"]).exists()
    assert Path(outputs["domain_hits"]).exists()
    assert Path(outputs["provenance"]).exists()
