from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from orthoglmm.calibrate_results import (
    calibration_feature_paths,
    calibration_result_provenance_fields,
    calibration_status_series,
    effect_direction_series,
    model_family_series,
    optional_numeric_array_hash,
    path_hash_payload,
    result_testable_mask,
    safe_numeric_series,
    standardize_v1_result_columns,
)


def _args(tmp_path: Path, **overrides) -> SimpleNamespace:
    values = {
        "calibration_backend": "solver_permutation",
        "n_null": 100,
        "null_batch_size": 10,
        "null_mode": "iid",
        "null_mix": None,
        "rho_blend": 0.2,
        "auto_rho": False,
        "solver_null_task": None,
        "solver_null_scheme": "fixed_trait",
        "solver_null_binning": "global",
        "solver_null_ogs": 4,
        "solver_null_perms": 5,
        "solver_null_min_pool": 10,
        "solver_presence_bins": 2,
        "solver_copy_bins": 2,
        "solver_reps_per_bin": 1,
        "solver_representative_min_raw_p": 0.5,
        "add_pval_fields": True,
        "pval_adds_batch_size": 1000,
        "ridge_lambda": 0.25,
        "neff_threshold": 15.0,
        "pad_length": 0,
        "seed": 7,
        "solver_null_input": [],
        "feature_matrix": None,
        "feature_metadata": None,
        "count_matrix": None,
        "solver_meta": None,
        "gene_tree_list": None,
        "gene_tree_glob": None,
        "solver_null_n_chunks": 1,
        "solver_null_workers": 1,
        "resume": False,
        "solver_null_dedup": True,
        "trait_name": "growth",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_numeric_masks_status_and_direction_helpers():
    df = pd.DataFrame(
        {
            "z_score": [1.0, np.nan, 2.0, 0.0],
            "wald_p": [0.1, 0.2, np.nan, 0.5],
            "testable": ["yes", "no", "1", "false"],
            "effect": [1.0, -1.0, np.nan, 0.0],
        }
    )

    np.testing.assert_allclose(
        safe_numeric_series(df, "missing").to_numpy(dtype=float),
        [np.nan, np.nan, np.nan, np.nan],
        equal_nan=True,
    )
    assert result_testable_mask(df).tolist() == [True, False, True, False]
    assert effect_direction_series(
        safe_numeric_series(df, "effect"), safe_numeric_series(df, "z_score")
    ).tolist() == ["enriched", "depleted", "enriched", "neutral"]

    inferred = result_testable_mask(df.drop(columns=["testable"]))
    assert inferred.tolist() == [True, False, False, True]


def test_calibration_status_series_marks_failures_and_not_testable(tmp_path: Path):
    args = _args(tmp_path)
    df = pd.DataFrame(
        {
            "z_score": [1.0, 2.0, 3.0, np.nan],
            "wald_p": [0.1, 0.2, 0.3, np.nan],
            "p_val_calibrated": [0.2, np.nan, 0.4, np.nan],
            "calibration_null_pool_size": [10, 0, 5, 0],
            "calibration_bin": ["bin1", "bin2", "global_fallback", "unavailable"],
        }
    )

    assert calibration_status_series(args, df).tolist() == [
        "ok",
        "failed",
        "global_fallback",
        "not_testable",
    ]
    args.calibration_backend = "parametric"
    assert calibration_status_series(args, df).tolist() == ["diagnostic_only"] * 4


def test_provenance_fields_hash_arrays_and_feature_inputs(tmp_path: Path):
    feature_matrix = tmp_path / "features.tsv"
    feature_matrix.write_text("feature_id\tA\nOG1\t1\n", encoding="utf-8")
    feature_metadata = tmp_path / "features_meta.tsv"
    feature_metadata.write_text("feature_id\tfeature_type\nOG1\torthogroup\n")
    null_shard = tmp_path / "null.csv"
    null_shard.write_text("mode,z\npresence_absence,0.1\n", encoding="utf-8")
    args = _args(
        tmp_path,
        feature_matrix=str(feature_matrix),
        feature_metadata=str(feature_metadata),
        solver_null_input=[str(null_shard)],
        solver_null_n_chunks=3,
        solver_null_workers=2,
        resume=True,
    )
    prep = {
        "phenotype": np.array([1.0, 0.0, np.nan]),
        "phylo_cov": np.eye(3),
        "covariates": np.array([[0.1], [0.2], [0.3]]),
    }

    fields = calibration_result_provenance_fields(args, prep)

    assert fields["task_manifest_hash"]
    assert fields["feature_matrix_hash"]
    assert fields["tree_hash"]
    assert fields["trait_hash"]
    assert fields["covariate_hash"]
    assert fields["species_mask_hash"]
    assert fields["n_chunks"] == 3
    assert fields["worker_count"] == 2
    assert fields["resume_used"] is True
    assert optional_numeric_array_hash(None) == ""
    assert optional_numeric_array_hash(np.array([])) == "empty"
    assert path_hash_payload([feature_matrix])[0]["sha256"]
    assert path_hash_payload([tmp_path / "missing.tsv"])[0]["sha256"] is None


def test_calibration_feature_paths_follow_input_precedence(tmp_path: Path):
    feature_matrix = tmp_path / "features.tsv"
    feature_metadata = tmp_path / "features_meta.tsv"
    count_matrix = tmp_path / "counts.tsv"
    solver_meta = tmp_path / "solver_meta.tsv"
    gene_tree_list = tmp_path / "trees.txt"
    glob_tree = tmp_path / "OG1.tree"
    for path in [feature_matrix, feature_metadata, count_matrix, solver_meta, gene_tree_list, glob_tree]:
        path.write_text("x\n", encoding="utf-8")

    assert calibration_feature_paths(
        _args(
            tmp_path,
            feature_matrix=str(feature_matrix),
            feature_metadata=str(feature_metadata),
            count_matrix=str(count_matrix),
        )
    ) == [feature_matrix, feature_metadata]
    assert calibration_feature_paths(_args(tmp_path, count_matrix=str(count_matrix))) == [
        count_matrix
    ]
    assert calibration_feature_paths(_args(tmp_path, solver_meta=str(solver_meta))) == [
        solver_meta
    ]
    assert calibration_feature_paths(
        _args(tmp_path, gene_tree_list=str(gene_tree_list))
    ) == [gene_tree_list]
    assert calibration_feature_paths(
        _args(tmp_path, gene_tree_glob=str(tmp_path / "*.tree"))
    ) == [glob_tree]


def test_model_family_series_classifies_known_test_modes():
    df = pd.DataFrame(
        {
            "test_mode": [
                "presence_absence",
                "copy_number",
                "xenolog_count",
                "other",
            ]
        }
    )

    assert model_family_series(df).tolist() == [
        "bernoulli",
        "poisson",
        "poisson",
        "unknown",
    ]
    assert model_family_series(pd.DataFrame(index=[0, 1])).tolist() == [
        "unknown",
        "unknown",
    ]


def test_standardize_v1_result_columns_adds_schema_defaults(tmp_path: Path):
    args = _args(tmp_path, calibration_backend="parametric", n_null=20)
    prep = {"phenotype": np.array([1.0, 0.0, 1.0]), "phylo_cov": np.eye(3)}
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG2", "OG1"],
            "test_mode": ["copy_number", "presence_absence"],
            "beta": [-0.5, 1.0],
            "z_score": [-2.0, 3.0],
            "wald_p": [0.05, 0.01],
            "p_val_calibrated": [0.2, 0.01],
            "p_value_calibrated": [0.2, 0.01],
            "fdr": [0.2, 0.02],
            "n_eff": [10.0, 20.0],
            "solver_method": ["ridge", "firth"],
        }
    )

    out = standardize_v1_result_columns(df, args=args, prep=prep)

    assert out["feature_id"].tolist() == ["OG2", "OG1"]
    assert out["feature_type"].tolist() == ["orthogroup", "orthogroup"]
    assert out["trait"].tolist() == ["growth", "growth"]
    assert out["model_family"].tolist() == ["poisson", "bernoulli"]
    assert out["direction"].tolist() == ["depleted", "enriched"]
    assert out["n_species"].tolist() == [3, 3]
    assert out["n_trait_positive"].tolist() == [2, 2]
    assert out["n_null_replicates"].tolist() == [20, 20]
    assert out["empirical_p_floor"].tolist() == [1 / 21, 1 / 21]
    assert out["calibration_status"].tolist() == ["diagnostic_only"] * 2
    assert out["firth_status"].tolist() == ["not_applied", "firth_refit"]
    assert np.isnan(out.loc[0, "firth_p"])
    assert out.loc[1, "firth_p"] == 0.01
    assert out["rank_abs_z"].tolist() == [1, 1]
    assert out["rank_empirical_then_abs_z"].tolist() == [1, 1]
    assert out["species_mask_id"].tolist() == out["species_mask_hash"].tolist()
