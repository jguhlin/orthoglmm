from __future__ import annotations

import argparse
import json
from pathlib import Path

import dendropy
import numpy as np
import pandas as pd
import pytest

from orthoglmm import tools


def _tree_sweep_args(**overrides):
    values = {
        "out_dir": "tree_sweep",
        "overwrite": False,
        "trees": ["species.nwk"],
        "tree_list": None,
        "labels": ["run1"],
        "phenotype_file": "phenotypes.csv",
        "phenotype_column": "trait",
        "covariate_columns": ["mass"],
        "busco_column": "busco",
        "keep_missing": True,
        "bridge_scale": 5.0,
        "bridge_r2_disable": 0.95,
        "pc_k": 5,
        "gene_tree_glob": "*.nwk",
        "gene_tree_list": None,
        "count_matrix": None,
        "count_matrix_sep": None,
        "ridge_lambda": 0.05,
        "rho_blend": 0.9,
        "neff_threshold": 15.0,
        "pad_length": 128,
        "out_format": "csv",
        "run_calibrate": True,
        "n_null": 200000,
        "top_n": 2000,
        "null_batch_size": 10000,
        "skip_null_parquet": False,
        "null_mode": "pagel",
        "null_mix": None,
        "clade_blocks": 16,
        "clade_noise": 0.1,
        "seed": 0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_mapping_genus_and_tree_helper_edges(tmp_path: Path) -> None:
    assert tools._parse_cols(None) is None
    assert tools._parse_cols("left,right") == ("left", "right")
    with pytest.raises(SystemExit, match="Expected two"):
        tools._parse_cols("only_one")

    mapping = tmp_path / "mapping.csv"
    mapping.write_text("alias,canonical\nA_old,A\nb_old,B\n", encoding="utf-8")
    loaded, cols = tools._load_mapping(
        mapping,
        cols=None,
        casefold=True,
        left_candidates=("alias",),
        right_candidates=("canonical",),
    )
    assert cols == ("alias", "canonical")
    assert loaded == {"a_old": "A", "b_old": "B"}
    assert tools._apply_name_map("A_OLD", loaded, casefold=True) == "A"
    assert tools._apply_name_map("C", loaded, casefold=True) == "C"

    conflict = tmp_path / "conflict.csv"
    conflict.write_text("alias,canonical\nA_old,A\nA_old,X\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="conflicting mapping"):
        tools._load_mapping(
            conflict,
            cols=("alias", "canonical"),
            casefold=False,
            left_candidates=("alias",),
            right_candidates=("canonical",),
        )

    assert tools._infer_genus("Canis_lupus", None, ["_"], casefold=False) == "Canis"
    assert tools._infer_genus("Canis lupus", None, ["_"], casefold=False) == "Canis"
    assert (
        tools._infer_genus(
            "CANIS_LUPUS", {"canis_lupus": "Canis"}, ["_"], casefold=True
        )
        == "Canis"
    )

    tree = dendropy.Tree.get(data="(A:1,B:1);", schema="newick")
    assert tools._tree_leaf_labels(tree) == ["A", "B"]
    tools._ensure_unique_tree_labels(["A", "B"], "dupes")
    with pytest.raises(SystemExit, match="dupes"):
        tools._ensure_unique_tree_labels(["A", "A"], "dupes")


def test_cmd_prep_tree_aliases_prunes_grafts_and_reports_json(
    tmp_path: Path, capsys
) -> None:
    species_list = tmp_path / "species.txt"
    species_list.write_text(
        "\n".join(
            [
                "Canis_lupus",
                "Canis_latrans",
                "Felis_catus",
                "Felis_silvestris",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tree_path = tmp_path / "input.nwk"
    tree_path.write_text(
        "(Canis_lupus_old:1,Canis_latrans:1,Felis_catus:1,Extra_species:1);",
        encoding="utf-8",
    )
    alias_map = tmp_path / "aliases.csv"
    alias_map.write_text(
        "alias,canonical\nCanis_lupus_old,Canis_lupus\n",
        encoding="utf-8",
    )
    out_tree = tmp_path / "prepared.nwk"
    out_species = tmp_path / "prepared_species.txt"
    report = tmp_path / "prepared_report.json"

    tools.cmd_prep_tree(
        argparse.Namespace(
            species_list=str(species_list),
            tree=str(tree_path),
            out_tree=str(out_tree),
            out_species_list=str(out_species),
            alias_map=str(alias_map),
            alias_cols=None,
            alias_casefold=False,
            genus_map=None,
            genus_cols=None,
            genus_casefold=False,
            genus_sep="_",
            prune_extras=True,
            graft_missing=True,
            graft_branch_length=0.25,
            donor_policy="first",
            species_order="input",
            report=str(report),
            require_complete=True,
        )
    )

    assert out_species.read_text(encoding="utf-8").splitlines() == [
        "Canis_lupus",
        "Canis_latrans",
        "Felis_catus",
        "Felis_silvestris",
    ]
    prepared_tree = dendropy.Tree.get(
        path=str(out_tree), schema="newick", preserve_underscores=True
    )
    assert tools._tree_leaf_labels(prepared_tree) == [
        "Canis_lupus",
        "Canis_latrans",
        "Felis_catus",
        "Felis_silvestris",
    ]

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["summary"] == {
        "n_species_input": 4,
        "n_species_output": 4,
        "n_pruned": 1,
        "n_grafted": 1,
        "n_dropped": 0,
    }
    assert [row["canonical_name"] for row in payload["pruned_tips"]] == [
        "Extra_species"
    ]
    species_actions = {
        row["canonical_name"]: row["action"] for row in payload["species"]
    }
    assert species_actions["Felis_silvestris"] == "grafted"
    assert "Wrote tree" in capsys.readouterr().out


def test_cmd_prep_tree_validates_empty_and_duplicate_species(
    tmp_path: Path,
) -> None:
    empty_species = tmp_path / "empty.txt"
    empty_species.write_text("\n", encoding="utf-8")
    alias_map = tmp_path / "aliases.csv"
    alias_map.write_text("alias,canonical\nA_old,A\n", encoding="utf-8")
    base_args = {
        "species_list": str(empty_species),
        "tree": str(tmp_path / "unused.nwk"),
        "out_tree": str(tmp_path / "out.nwk"),
        "out_species_list": str(tmp_path / "species_out.txt"),
        "alias_map": str(alias_map),
        "alias_cols": None,
        "alias_casefold": False,
        "genus_map": None,
        "genus_cols": None,
        "genus_casefold": False,
        "genus_sep": "_",
        "prune_extras": True,
        "graft_missing": False,
        "graft_branch_length": None,
        "donor_policy": "first",
        "species_order": "input",
        "report": None,
        "require_complete": False,
    }

    with pytest.raises(SystemExit, match="Species list is empty"):
        tools.cmd_prep_tree(argparse.Namespace(**base_args))

    duplicate_species = tmp_path / "duplicate.txt"
    duplicate_species.write_text("A_old\nA\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicates after aliasing"):
        tools.cmd_prep_tree(
            argparse.Namespace(**{**base_args, "species_list": str(duplicate_species)})
        )


def test_cmd_tree_batch_rename_renames_prunes_reports_and_protects_outputs(
    tmp_path: Path, capsys
) -> None:
    trees_dir = tmp_path / "trees"
    trees_dir.mkdir()
    first_tree = trees_dir / "first.nwk"
    first_tree.write_text("(A_old:1,B_old:1,C:1);", encoding="utf-8")
    second_tree = trees_dir / "second.nwk"
    second_tree.write_text("(A_old:1,C:1);", encoding="utf-8")
    alias_map = tmp_path / "aliases.csv"
    alias_map.write_text("alias,canonical\nA_old,A\nB_old,B\n", encoding="utf-8")
    species_list = tmp_path / "keep.txt"
    species_list.write_text("A\nB\n", encoding="utf-8")
    out_dir = tmp_path / "renamed"
    report = tmp_path / "batch_report.csv"

    args = argparse.Namespace(
        alias_map=str(alias_map),
        alias_cols=None,
        alias_casefold=False,
        species_list=str(species_list),
        out_dir=str(out_dir),
        tree_glob=str(trees_dir / "*.nwk"),
        tree_list=None,
        suffix=".clean",
        overwrite=False,
        report=str(report),
    )
    tools.cmd_tree_batch_rename(args)

    first_out = out_dir / "first.clean.nwk"
    second_out = out_dir / "second.clean.nwk"
    assert first_out.exists()
    assert second_out.exists()
    first_labels = tools._tree_leaf_labels(
        dendropy.Tree.get(
            path=str(first_out), schema="newick", preserve_underscores=True
        )
    )
    second_labels = tools._tree_leaf_labels(
        dendropy.Tree.get(
            path=str(second_out), schema="newick", preserve_underscores=True
        )
    )
    assert first_labels == ["A", "B"]
    assert second_labels == ["A"]

    rows = pd.read_csv(report).sort_values("tree").reset_index(drop=True)
    assert rows["n_renamed"].tolist() == [2, 1]
    assert rows["n_pruned"].tolist() == [1, 1]
    assert rows["n_tips_after"].tolist() == [2, 1]
    assert "Wrote report" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="exists; use --overwrite"):
        tools.cmd_tree_batch_rename(args)


def test_tree_and_sweep_table_helper_edges(tmp_path: Path) -> None:
    t1 = tmp_path / "a.tre"
    t2 = tmp_path / "b.tre"
    t1.write_text("(A:1);", encoding="utf-8")
    t2.write_text("(B:1);", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{t2}\n{t1}\n", encoding="utf-8")

    assert tools._iter_tree_paths(None, str(tree_list)) == [t1, t2]
    assert tools._iter_tree_paths(str(tmp_path / "*.tre"), None) == [t1, t2]
    with pytest.raises(SystemExit, match="Provide --tree-glob"):
        tools._iter_tree_paths(None, None)
    with pytest.raises(SystemExit, match="No trees found"):
        tools._iter_tree_paths(str(tmp_path / "missing*.tre"), None)

    args = argparse.Namespace(
        tree_list=str(tree_list), trees=None, labels=["one", "two"]
    )
    assert tools._iter_tree_inputs(args) == [(str(t2), "one"), (str(t1), "two")]
    with pytest.raises(SystemExit, match="labels length"):
        tools._iter_tree_inputs(
            argparse.Namespace(tree_list=str(tree_list), trees=None, labels=["one"])
        )

    sweep = tmp_path / "sweep.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "test_mode": ["presence_absence", "copy_number", "presence_absence"],
            "z_score": [2.0, 1.0, np.nan],
        }
    ).to_csv(sweep, index=False)
    loaded = tools._load_sweep_table(
        sweep,
        id_col="orthogroup_id",
        test_col="test_mode",
        test_value="presence_absence",
        z_col=None,
    )
    assert loaded["orthogroup_id"].tolist() == ["OG1"]
    assert loaded["z"].tolist() == [2.0]
    with pytest.raises(SystemExit, match="missing id column"):
        tools._load_sweep_table(
            sweep, id_col="missing", test_col=None, test_value=None, z_col=None
        )

    assert np.isnan(tools._top_k_overlap(pd.Series([1.0]), pd.Series([1.0]), 0))
    assert tools._top_k_overlap(
        pd.Series([3.0, 1.0], index=["A", "B"]),
        pd.Series([2.0, 4.0], index=["A", "C"]),
        1,
    ) in {
        0.0,
        1.0,
    }


def test_tree_sweep_run_argument_builders(tmp_path: Path) -> None:
    args = _tree_sweep_args()
    run_dir = tmp_path / "run1"
    paths = tools._tree_sweep_paths(run_dir)

    assert paths == {
        "covariance": run_dir / "covariance_matrix.txt",
        "species": run_dir / "species_names.txt",
        "prep_prefix": run_dir / "prep",
        "stats": run_dir / "genome_wide_stats.csv",
        "meta": run_dir / "genome_wide_meta.json",
        "calibrated_prefix": run_dir / "calibrated",
    }

    prep_args = tools._tree_sweep_prep_args(
        args,
        species_path=paths["species"],
        cov_path=paths["covariance"],
        prep_prefix=paths["prep_prefix"],
    )
    assert prep_args.species_list == str(paths["species"])
    assert prep_args.cov_matrix == str(paths["covariance"])
    assert prep_args.phenotype_file == "phenotypes.csv"
    assert prep_args.covariate_columns == ["mass"]
    assert prep_args.out_prefix == str(paths["prep_prefix"])

    solver_args = tools._tree_sweep_solver_args(
        args,
        prep_prefix=paths["prep_prefix"],
        stats_csv=paths["stats"],
        meta_json=paths["meta"],
    )
    assert solver_args.prep_npz == str(paths["prep_prefix"]) + ".npz"
    assert solver_args.gene_tree_glob == "*.nwk"
    assert solver_args.ridge_lambda == 0.05
    assert solver_args.out_csv == str(paths["stats"])
    assert solver_args.out_meta == str(paths["meta"])

    cal_args = tools._tree_sweep_calibration_args(
        args,
        prep_prefix=paths["prep_prefix"],
        stats_csv=paths["stats"],
        tree_path="species.nwk",
        calibrated_prefix=paths["calibrated_prefix"],
    )
    assert cal_args.genome_wide == str(paths["stats"])
    assert cal_args.prep_npz == str(paths["prep_prefix"]) + ".npz"
    assert cal_args.species_tree == "species.nwk"
    assert cal_args.out_prefix == str(paths["calibrated_prefix"])


def test_tree_sweep_run_validation_and_module_loader(tmp_path: Path) -> None:
    tools._validate_tree_sweep_run_args(_tree_sweep_args(run_calibrate=True))
    with pytest.raises(SystemExit, match="Calibration requires CSV output"):
        tools._validate_tree_sweep_run_args(
            _tree_sweep_args(run_calibrate=True, out_format="parquet")
        )

    module_path = tmp_path / "tiny_module.py"
    module_path.write_text("VALUE = 42\n", encoding="utf-8")
    mod = tools._load_script_module("tiny_module_for_test", module_path)
    assert mod.VALUE == 42


def test_residualization_helpers_cover_ols_sma_and_validation() -> None:
    df = pd.DataFrame(
        {
            "trait": [1.0, 2.0, 4.0, np.nan],
            "size": [1.0, 2.0, 3.0, 4.0],
            "mass": [2.0, 1.0, 0.0, 5.0],
        }
    )
    sub, y, X = tools._prepare_residualization_inputs(
        df,
        trait_column="trait",
        covariate_columns=["size", "mass"],
        log10_trait=False,
        log10_covariates=False,
    )
    assert sub.index.tolist() == [0, 1, 2]
    assert y.tolist() == [1.0, 2.0, 4.0]
    assert X.shape == (3, 2)

    ols_resid = tools._residualize_vectors(y, X, "ols")
    design = np.column_stack([np.ones(len(y)), X])
    np.testing.assert_allclose(
        design.T @ ols_resid, np.zeros(design.shape[1]), atol=1e-12
    )

    sma_x = np.array([[1.0], [2.0], [3.0], [4.0]])
    sma_y = np.array([2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(
        tools._residualize_vectors(sma_y, sma_x, "sma"), 0.0, atol=1e-12
    )

    _, log_y, log_X = tools._prepare_residualization_inputs(
        pd.DataFrame({"trait": [10.0, 100.0], "size": [1.0, 10.0]}),
        trait_column="trait",
        covariate_columns=["size"],
        log10_trait=True,
        log10_covariates=True,
    )
    np.testing.assert_allclose(log_y, [1.0, 2.0])
    np.testing.assert_allclose(log_X[:, 0], [0.0, 1.0])

    with pytest.raises(SystemExit, match="Missing columns"):
        tools._prepare_residualization_inputs(
            df,
            trait_column="missing",
            covariate_columns=["size"],
            log10_trait=False,
            log10_covariates=False,
        )
    with pytest.raises(SystemExit, match="non-positive"):
        tools._prepare_residualization_inputs(
            pd.DataFrame({"trait": [0.0], "size": [1.0]}),
            trait_column="trait",
            covariate_columns=["size"],
            log10_trait=True,
            log10_covariates=False,
        )
    with pytest.raises(SystemExit, match="SMA requires exactly one"):
        tools._residualize_vectors(y, X, "sma")
    with pytest.raises(SystemExit, match="zero variance"):
        tools._residualize_vectors(
            np.array([1.0, 1.0, 1.0]), np.array([[1.0], [2.0], [3.0]]), "sma"
        )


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
    df = pd.DataFrame(
        {
            "Species": ["A", "B", "C"],
            "trait": [1.0, 2.0, 3.0],
            "size": [10.0, 11.0, 13.0],
        }
    )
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
