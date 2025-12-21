from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from orthoglmm import tools


def test_tree_batch_rename_residualize_and_sweep_summary(tmp_path: Path) -> None:
    tree1 = tmp_path / "t1.tre"
    tree2 = tmp_path / "t2.tre"
    tree1.write_text("(A_old:0.1,B:0.2);\n", encoding="utf-8")
    tree2.write_text("(A_old:0.3,C:0.4);\n", encoding="utf-8")

    alias_map = tmp_path / "alias.csv"
    alias_map.write_text("alias,canonical\nA_old,A\n", encoding="utf-8")

    out_dir = tmp_path / "renamed"
    report = tmp_path / "rename_report.csv"
    rename_args = argparse.Namespace(
        tree_glob=str(tmp_path / "*.tre"),
        tree_list=None,
        alias_map=str(alias_map),
        alias_cols=None,
        alias_casefold=False,
        species_list=None,
        out_dir=str(out_dir),
        suffix="_renamed",
        overwrite=False,
        report=str(report),
    )
    tools.cmd_tree_batch_rename(rename_args)
    assert (out_dir / "t1_renamed.tre").exists()
    assert (out_dir / "t2_renamed.tre").exists()
    assert report.exists()

    trait_csv = tmp_path / "traits.csv"
    df = pd.DataFrame({"Species": ["A", "B", "C"], "trait": [1.0, 2.0, 3.0], "size": [10.0, 11.0, 13.0]})
    df.to_csv(trait_csv, index=False)
    resid_out = tmp_path / "traits_resid.csv"
    resid_args = argparse.Namespace(
        input_csv=str(trait_csv),
        trait_column="trait",
        covariate_columns=["size"],
        method="ols",
        log10_trait=False,
        log10_covariates=False,
        out_csv=str(resid_out),
        out_column="trait_resid",
    )
    tools.cmd_residualize_trait(resid_args)
    out_df = pd.read_csv(resid_out)
    assert "trait_resid" in out_df.columns

    stats1 = tmp_path / "stats1.csv"
    stats2 = tmp_path / "stats2.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [1.2, -0.3],
        }
    ).to_csv(stats1, index=False)
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [1.1, -0.1],
        }
    ).to_csv(stats2, index=False)

    summary_out = tmp_path / "sweep_summary.csv"
    sweep_args = argparse.Namespace(
        stats=[str(stats1), str(stats2)],
        labels=["t1", "t2"],
        id_col="orthogroup_id",
        test_col="test_mode",
        test="presence_absence",
        z_col="z_score",
        top_k=1,
        out=str(summary_out),
    )
    tools.cmd_tree_sweep_summary(sweep_args)
    assert summary_out.exists()
