import numpy as np
import importlib.util
import json
import os
from collections import Counter
from argparse import Namespace
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from hypothesis import assume, given, settings, strategies as st
from scipy import stats
from statsmodels.stats.multitest import multipletests

from orthoglmm.calibrate_artifacts import (
    build_calibrator_payload as package_build_calibrator_payload,
    calibration_output_paths as package_calibration_output_paths,
    calibration_provenance_outputs as package_calibration_provenance_outputs,
    null_archive_payload as package_null_archive_payload,
    read_result_table as package_read_result_table,
    solver_fit_provenance_outputs as package_solver_fit_provenance_outputs,
    solver_fit_provenance_path as package_solver_fit_provenance_path,
    write_calibration_artifacts as package_write_calibration_artifacts,
)
from orthoglmm.calibrate_cli import build_parser as package_build_parser
import orthoglmm.calibrate_config as package_calibrate_config
from orthoglmm.calibrate_config import (
    apply_auto_rho as package_apply_auto_rho,
    calibration_input_paths as package_calibration_input_paths,
    ensure_test_mode_column as package_ensure_test_mode_column,
    solver_fit_input_paths as package_solver_fit_input_paths,
    validate_solver_permutation_args as package_validate_solver_permutation_args,
)
from orthoglmm.calibrate_diagnostics import (
    add_calibration_diagnostics as package_add_calibration_diagnostics,
)
from orthoglmm.calibrate_pvals import (
    apply_score_empirical_fields as package_apply_score_empirical_fields,
    apply_tail_fields as package_apply_tail_fields,
    empty_pval_add_columns as package_empty_pval_add_columns,
    flatten_mode_null_pool as package_flatten_mode_null_pool,
    load_solver_null_pools_for_column as package_load_solver_null_pools_for_column,
    pool_for_calibration_row as package_pool_for_calibration_row,
    tail_extrapolated_p as package_tail_extrapolated_p,
)
from orthoglmm.calibrate_io import (
    SOLVER_NULL_COLUMNS as PACKAGE_SOLVER_NULL_COLUMNS,
    expand_paths as package_expand_paths,
    file_sha256 as package_file_sha256,
    parse_solver_null_chunk_indices as package_parse_solver_null_chunk_indices,
    resolve_solver_null_chunk_indices as package_resolve_solver_null_chunk_indices,
    solver_null_chunk_task_count as package_solver_null_chunk_task_count,
    solver_null_output_path as package_solver_null_output_path,
    task_belongs_to_solver_null_chunk as package_task_belongs_to_solver_null_chunk,
    validate_completed_solver_null_chunk as package_validate_completed_solver_null_chunk,
    validate_solver_null_chunk as package_validate_solver_null_chunk,
    write_json_atomic as package_write_json_atomic,
    write_solver_null_fit_metadata as package_write_solver_null_fit_metadata,
    write_solver_null_rows as package_write_solver_null_rows,
)
from orthoglmm.calibrate_results import (
    calibration_result_provenance_fields as package_calibration_result_provenance_fields,
    calibration_status_series as package_calibration_status_series,
    effect_direction_series as package_effect_direction_series,
    ensure_v1_calibration_columns as package_ensure_v1_calibration_columns,
    ensure_v1_firth_columns as package_ensure_v1_firth_columns,
    ensure_v1_identity_columns as package_ensure_v1_identity_columns,
    ensure_v1_rank_columns as package_ensure_v1_rank_columns,
    ensure_v1_score_columns as package_ensure_v1_score_columns,
    ensure_v1_solver_status_columns as package_ensure_v1_solver_status_columns,
    ensure_v1_trait_and_null_counts as package_ensure_v1_trait_and_null_counts,
    optional_numeric_array_hash as package_optional_numeric_array_hash,
    orthoglmm_version as package_orthoglmm_version,
    path_hash_payload as package_path_hash_payload,
    rank_by_mode as package_rank_by_mode,
    result_testable_mask as package_result_testable_mask,
    safe_numeric_series as package_safe_numeric_series,
    standardize_v1_result_columns as package_standardize_v1_result_columns,
)
from orthoglmm.calibrate_solver_fit_metadata import (
    optional_array_sha256 as package_optional_array_sha256,
    solver_null_fit_metadata as package_solver_null_fit_metadata,
    solver_null_response_signature as package_solver_null_response_signature,
)
from orthoglmm.calibrate_solver_fit_chunk import (
    write_solver_null_fit_chunk as package_write_solver_null_fit_chunk,
)
from orthoglmm.calibrate_solver_apply import (
    apply_solver_pools_to_df as package_apply_solver_pools_to_df,
    binned_solver_pool_payload as package_binned_solver_pool_payload,
    calibrate_binned_solver_rows as package_calibrate_binned_solver_rows,
    init_solver_calibration_columns as package_init_solver_calibration_columns,
    mark_not_testable_calibration as package_mark_not_testable_calibration,
    solver_pool_payload_common as package_solver_pool_payload_common,
)
from orthoglmm.calibrate_predictors import (
    iter_predictor_batches as package_iter_predictor_batches,
    load_predictor_map as package_load_predictor_map,
    stream_count_solver_metadata as package_stream_count_solver_metadata,
    stream_feature_solver_metadata as package_stream_feature_solver_metadata,
)
from orthoglmm.calibrate_solver_metadata import (
    attach_solver_raw_p_metadata as package_attach_solver_raw_p_metadata,
    build_solver_bin_metadata as package_build_solver_bin_metadata,
    edge_bin as package_edge_bin,
    feature_matrix_paths_for_args as package_feature_matrix_paths_for_args,
    feature_metadata_for_args as package_feature_metadata_for_args,
    mode_responses_for_predictor as package_mode_responses_for_predictor,
    presence_bin_id as package_presence_bin_id,
    quantile_edges as package_quantile_edges,
    select_representatives_by_bin as package_select_representatives_by_bin,
    select_solver_null_orthogroups as package_select_solver_null_orthogroups,
    select_solver_null_orthogroups_from_meta as package_select_solver_null_orthogroups_from_meta,
)
from orthoglmm.calibrate_solver_nulls import (
    clade_permutation_indices as package_clade_permutation_indices,
    generate_solver_null_batch as package_generate_solver_null_batch,
    generate_solver_response_permutation_indices as package_generate_solver_response_permutation_indices,
    is_response_null_scheme as package_is_response_null_scheme,
    permute_within_blocks as package_permute_within_blocks,
    resolve_solver_null_binning as package_resolve_solver_null_binning,
    resolve_solver_null_scheme as package_resolve_solver_null_scheme,
)
from orthoglmm.calibrate_solver_state import (
    build_solver_state as package_build_solver_state,
)
from orthoglmm.calibrate_solver_tasks import (
    collect_solver_null_pools as package_collect_solver_null_pools,
    iter_solver_null_tasks as package_iter_solver_null_tasks,
    selected_solver_og_count_for_mode as package_selected_solver_og_count_for_mode,
    solver_null_pool_container as package_solver_null_pool_container,
    solver_null_task_count as package_solver_null_task_count,
    solver_null_tasks as package_solver_null_tasks,
)
from orthoglmm.calibrate_state import (
    clade_blocks_payload as package_clade_blocks_payload,
    load_solver_null_pool_plan as package_load_solver_null_pool_plan,
    load_solver_null_pool_plan_payload as package_load_solver_null_pool_plan_payload,
    mode_uses_global_solver_pool as package_mode_uses_global_solver_pool,
    pool_key_for_solver_task as package_pool_key_for_solver_task,
    selected_ogs_for_settings_hash as package_selected_ogs_for_settings_hash,
    selected_predictor_fingerprint as package_selected_predictor_fingerprint,
    solver_apply_expected_compatibility_hashes as package_solver_apply_expected_compatibility_hashes,
    solver_apply_expected_hashes as package_solver_apply_expected_hashes,
    solver_compatibility_payload as package_solver_compatibility_payload,
    solver_settings_payload as package_solver_settings_payload,
    task_allowed_by_pool_plan as package_task_allowed_by_pool_plan,
)
from orthoglmm.solver_runner import use_pc_fallback as package_use_pc_fallback
from orthoglmm.nulls import (
    simulate_liability_threshold_nulls,
    simulate_rank_matched_nulls,
)
from orthoglmm.matrix_store import build_matrix_cache


_CALIBRATE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"
_REPO_ROOT = _CALIBRATE_PATH.parents[1]
_SUBPROCESS_ENV = os.environ.copy()
_SUBPROCESS_ENV["PYTHONPATH"] = (
    str(_REPO_ROOT) + os.pathsep + _SUBPROCESS_ENV.get("PYTHONPATH", "")
)
_SPEC = importlib.util.spec_from_file_location("calibrate_script", _CALIBRATE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
bh_fdr = _MODULE.bh_fdr
rank_top_candidates = _MODULE.rank_top_candidates
uniform_ks = _MODULE.uniform_ks
lambda_gc_tail90_from_chi2 = _MODULE.lambda_gc_tail90_from_chi2
lambda_gc_from_z = _MODULE.lambda_gc_from_z
_build_solver_bin_metadata = _MODULE._build_solver_bin_metadata
_calibrate_mode_from_pooled_null = _MODULE._calibrate_mode_from_pooled_null
_mid_p_from_abs = _MODULE._mid_p_from_abs
_select_representatives_by_bin = _MODULE._select_representatives_by_bin
_solver_state = _MODULE._solver_state
_solver_null_tasks = _MODULE._solver_null_tasks
_solver_null_task_count = _MODULE._solver_null_task_count
_solver_result_for_mode = _MODULE._solver_result_for_mode


def test_build_parser_uses_package_parser():
    assert _MODULE.build_parser is package_build_parser


def _write_tiny_solver_calibration_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A_a", "B_b", "C_c", "D_d"], dtype=str),
        phylo_cov=np.eye(4, dtype=float),
        phenotype=np.array([1.0, 0.0, 1.0, 0.0], dtype=float),
        busco=np.array([]),
        covariates=np.empty((4, 0)),
        bridge_weights=np.ones(4, dtype=float),
        pc_covariates=np.empty((4, 0)),
        n_eff=np.array([4.0], dtype=float),
    )
    gw = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1", "OG2", "OG2", "OG3", "OG3"],
            "test_mode": [
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
            ],
            "z_score": [0.2, 0.3, 0.8, 0.4, 1.0, 0.7],
            "wald_p": [0.8, 0.7, 0.4, 0.6, 0.3, 0.5],
        }
    )
    gw_path = tmp_path / "genome.csv"
    gw.to_csv(gw_path, index=False)
    count_path = tmp_path / "counts.tsv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "A_a": [1, 1, 0],
            "B_b": [0, 1, 1],
            "C_c": [0, 0, 2],
            "D_d": [0, 0, 3],
        }
    ).to_csv(count_path, sep="\t", index=False)
    return prep_path, gw_path, count_path


def _tiny_solver_calibration_common_args(
    prep_path: Path, gw_path: Path, count_path: Path
) -> list[str]:
    return [
        sys.executable,
        str(_CALIBRATE_PATH),
        "--genome-wide",
        str(gw_path),
        "--prep-npz",
        str(prep_path),
        "--calibration-backend",
        "solver_permutation",
        "--count-matrix",
        str(count_path),
        "--solver-null-scheme",
        "phylo_matched",
        "--solver-null-binning",
        "hybrid",
        "--solver-null-ogs",
        "3",
        "--solver-null-perms",
        "2",
        "--solver-null-min-pool",
        "1",
        "--solver-presence-bins",
        "3",
        "--solver-copy-bins",
        "2",
        "--solver-reps-per-bin",
        "1",
        "--rho-blend",
        "1.0",
        "--seed",
        "9",
    ]


def _sorted_solver_results(path: Path) -> pd.DataFrame:
    return (
        pd.read_csv(path)
        .sort_values(["orthogroup_id", "test_mode"])
        .reset_index(drop=True)
    )


def _assert_solver_calibration_results_equal(
    left: pd.DataFrame, right: pd.DataFrame
) -> None:
    for col in [
        "p_val_calibrated",
        "fdr",
        "calibration_null_pool_size",
    ]:
        np.testing.assert_allclose(left[col], right[col], equal_nan=True)
    assert left["calibration_bin"].tolist() == right["calibration_bin"].tolist()


def _sort_solver_null_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        ["task_index", "mode", "bin_id", "orthogroup_id", "perm_index"]
    ).reset_index(drop=True)


def test_calibration_finalization_helpers_write_outputs_and_provenance_lists(
    tmp_path: Path,
):
    args = Namespace(
        out_prefix=str(tmp_path / "cal"),
        top_n=1,
        calibration_backend="parametric",
        trait_name="trait_a",
        rho_blend=0.2,
        auto_rho=False,
        n_null=5,
        null_batch_size=2,
        null_mode="iid",
    )
    prep = {"phenotype": np.array([1.0, 0.0]), "n_eff": 2.0}
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "wald_p": [0.2, 0.01],
            "p_val_calibrated": [0.2, 0.01],
            "z_score": [1.0, 3.0],
        }
    )
    mode_payload = {
        "presence_absence": {"mode": "empirical"},
        "_meta": {"n_null": 5, "null_batch_size": 2, "null_modes": ["iid"]},
        "_parquet": {},
    }

    out_df, top, paths = _MODULE._finalize_calibration_results(
        args=args,
        prep=prep,
        df=df,
        mode_payload=mode_payload,
        lambda_raw_map={"presence_absence": 1.2},
        lambda_cal_map={"presence_absence": 0.8},
        lam_hat=0.1,
    )

    assert out_df["fdr"].tolist() == [0.2, 0.02]
    assert out_df["feature_id"].tolist() == ["OG1", "OG2"]
    assert out_df["feature_type"].tolist() == ["orthogroup", "orthogroup"]
    assert out_df["trait"].tolist() == ["trait_a", "trait_a"]
    assert out_df["model_family"].tolist() == ["bernoulli", "bernoulli"]
    assert out_df["effect"].isna().all()
    assert out_df["direction"].tolist() == ["enriched", "enriched"]
    assert out_df["empirical_p"].tolist() == [0.2, 0.01]
    assert out_df["empirical_q"].tolist() == [0.2, 0.02]
    assert out_df["n_species"].tolist() == [2, 2]
    assert out_df["n_trait_positive"].tolist() == [1, 1]
    assert out_df["n_trait_negative"].tolist() == [1, 1]
    assert out_df["n_null_replicates"].tolist() == [5, 5]
    assert out_df["calibration_mode"].tolist() == ["parametric", "parametric"]
    assert out_df["calibration_status"].tolist() == [
        "diagnostic_only",
        "diagnostic_only",
    ]
    assert out_df["convergence_status"].tolist() == ["unknown", "unknown"]
    assert out_df["signature_member_count"].tolist() == [1, 1]
    assert out_df["dedup_signature"].tolist() == [False, False]
    for col in [
        "settings_hash",
        "tree_hash",
        "trait_hash",
        "covariate_hash",
        "species_mask_hash",
        "feature_matrix_hash",
        "orthoglmm_version",
    ]:
        assert col in out_df.columns
    assert out_df["species_mask_id"].tolist() == out_df["species_mask_hash"].tolist()
    assert out_df["calibration_failed"].tolist() == [False, False]
    assert top["orthogroup_id"].tolist() == ["OG2"]
    assert Path(paths["genome_wide"]).exists()
    assert Path(paths["genome_wide_parquet"]).exists()
    assert Path(paths["top_candidates"]).exists()
    assert Path(paths["top_candidates_parquet"]).exists()
    assert Path(paths["calibrator"]).exists()
    assert Path(paths["null_archive"]).exists()
    parquet_df = pd.read_parquet(paths["genome_wide_parquet"])
    csv_df = pd.read_csv(paths["genome_wide"])
    assert list(parquet_df.columns) == list(csv_df.columns)
    assert len(parquet_df) == len(csv_df)
    np.testing.assert_allclose(
        parquet_df["p_val_calibrated"], csv_df["p_val_calibrated"]
    )
    np.testing.assert_allclose(parquet_df["fdr"], csv_df["fdr"])
    assert _MODULE._calibration_provenance_outputs is package_calibration_provenance_outputs
    assert _MODULE._calibration_provenance_outputs(paths) == [
        paths["genome_wide"],
        paths["genome_wide_parquet"],
        paths["top_candidates"],
        paths["top_candidates_parquet"],
        paths["calibrator"],
        paths["null_archive"],
    ]
    out_null = tmp_path / "null_shard.parquet"
    assert _MODULE._solver_fit_provenance_outputs is package_solver_fit_provenance_outputs
    assert _MODULE._solver_fit_provenance_path is package_solver_fit_provenance_path
    assert _MODULE._solver_fit_provenance_outputs(out_null) == [
        out_null,
        str(out_null) + ".json",
    ]


def test_solver_bin_metadata_and_tasks_support_dynamic_feature_modes(tmp_path: Path):
    assert _MODULE._presence_bin_id is package_presence_bin_id
    assert _MODULE._quantile_edges is package_quantile_edges
    assert _MODULE._edge_bin is package_edge_bin
    assert _MODULE._build_solver_bin_metadata is package_build_solver_bin_metadata
    assert (
        _MODULE._feature_matrix_paths_for_args
        is package_feature_matrix_paths_for_args
    )
    assert _MODULE._feature_metadata_for_args is package_feature_metadata_for_args
    assert (
        _MODULE._mode_responses_for_predictor is package_mode_responses_for_predictor
    )
    assert _MODULE._package_load_predictor_map is package_load_predictor_map
    assert _MODULE._package_iter_predictor_batches is package_iter_predictor_batches
    assert (
        _MODULE._package_stream_feature_solver_metadata
        is package_stream_feature_solver_metadata
    )
    assert (
        _MODULE._package_stream_count_solver_metadata
        is package_stream_count_solver_metadata
    )

    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\nDUP:OG1:1\t1\t0\t2\nXENOLOG_OG:OG2\t0\t1\t1\n"
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP:OG1:1\tduplication_event\tOG1\n"
        "XENOLOG_OG:OG2\txenolog_orthogroup\tOG2\n"
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["A", "B", "C"])
    mode_meta, bin_payload = _MODULE._build_solver_bin_metadata(
        predictor_map,
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
        args=args,
    )

    assert set(mode_meta) == {
        "duplication_presence",
        "duplication_count",
        "xenolog_presence",
        "xenolog_count",
    }
    assert bin_payload["duplication_presence"]["type"] == "fixed_prevalence"
    assert bin_payload["xenolog_count"]["type"] == "quantile_mean_count_x_zero_fraction"

    state = {
        "predictor_map": predictor_map,
        "null_phenotypes": np.array([[1.0, 0.0, 1.0]]),
        "null_response_permutation_indices": None,
        "resolved_binning": "global",
        "selected_ogs": list(predictor_map),
        "args": args,
    }
    tasks = list(_MODULE._iter_solver_null_tasks(state))

    assert [task["mode"] for task in tasks] == [
        "duplication_presence",
        "duplication_count",
        "xenolog_presence",
        "xenolog_count",
    ]
    assert _MODULE._solver_null_task_count(state) == 4


def test_feature_matrix_predictor_subset_streams_only_requested_ids(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t0\n" "OG2\t0\t2\t0\n" "OG3\t3\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "OG2\tduplication_event\tP2\n"
        "OG3\txenolog_orthogroup\tP3\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["A", "B", "C"], {"OG3"})

    assert set(predictor_map) == {"OG3"}
    np.testing.assert_array_equal(predictor_map["OG3"], np.array([3.0, 0.0, 1.0]))
    assert args._feature_metadata_by_id["OG3"]["feature_type"] == "xenolog_orthogroup"


def test_feature_matrix_predictor_subset_uses_matrix_cache(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t0\n" "OG2\t0\t2\t0\n" "OG3\t3\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "OG2\tduplication_event\tP2\n"
        "OG3\txenolog_orthogroup\tP3\n",
        encoding="utf-8",
    )
    cache = tmp_path / "features.sparse.cache"
    build_matrix_cache(
        matrix,
        cache,
        ["A", "B", "C"],
        metadata_path=metadata,
        chunksize=1,
        matrix_kind="feature",
        layout="sparse",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        matrix_cache=str(cache),
        matrix_read_batch_size=1,
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["C", "A"], {"OG3"})

    assert set(predictor_map) == {"OG3"}
    np.testing.assert_array_equal(predictor_map["OG3"], np.array([1.0, 3.0]))
    assert args._feature_metadata_by_id["OG3"]["feature_type"] == "xenolog_orthogroup"


def test_stream_feature_solver_metadata_uses_matrix_cache(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t0\n" "OG2\t0\t2\t0\n" "OG3\t3\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "OG2\tduplication_event\tP2\n"
        "OG3\txenolog_orthogroup\tP3\n",
        encoding="utf-8",
    )
    cache = tmp_path / "features.sparse.cache"
    build_matrix_cache(
        matrix,
        cache,
        ["A", "B", "C"],
        metadata_path=metadata,
        chunksize=1,
        matrix_kind="feature",
        layout="sparse",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        matrix_cache=str(cache),
        matrix_read_batch_size=1,
        solver_meta=None,
    )

    mode_meta, bin_payload, global_meta = _MODULE._stream_feature_solver_metadata(
        args,
        ["C", "A"],
        {"OG3"},
        presence_bins=2,
        copy_bins=2,
    )

    assert set(mode_meta) == {"xenolog_presence", "xenolog_count"}
    assert mode_meta["xenolog_presence"]["OG3"]["valid_representative"] is False
    assert mode_meta["xenolog_count"]["OG3"]["valid_representative"] is True
    assert bin_payload["xenolog_count"]["type"] == "quantile_mean_count_x_zero_fraction"
    assert global_meta[0]["og_id"] == "OG3"
    assert args._feature_metadata_by_id["OG3"]["feature_type"] == "xenolog_orthogroup"


def test_stream_feature_solver_metadata_matches_eager_bins(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "DUP1\t1\t0\t2\n" "XENO1\t0\t1\t1\n" "META1\t2\t2\t0\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "XENO1\txenolog_orthogroup\tOG2\n"
        "META1\tmeta_family_copy_burden\tMF1\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["A", "B", "C"])
    eager_meta, eager_payload = _MODULE._build_solver_bin_metadata(
        predictor_map,
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
        args=args,
    )
    stream_meta, stream_payload, global_meta = _MODULE._stream_feature_solver_metadata(
        args,
        ["A", "B", "C"],
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
    )

    assert stream_meta == eager_meta
    assert stream_payload == eager_payload
    assert [item["og_id"] for item in global_meta] == ["DUP1", "XENO1", "META1"]


def test_parametric_null_plan_and_stats_edge_paths():
    with pytest.raises(ValueError, match="Number of null draws"):
        _MODULE._build_plan(["pagel", "iid"], total_draws=0, batch=10, seed=1)

    plan, mode_counts = _MODULE._build_plan(
        ["iid", "clade"], total_draws=5, batch=2, seed=11
    )
    assert mode_counts == {"iid": 3, "clade": 2}
    assert [entry["size"] for entry in plan] == [2, 1, 2]

    ctx = {
        "n_species": 3,
        "block_map": np.array([0, 1, 0], dtype=int),
        "n_blocks": 2,
        "clade_noise": 0.0,
    }
    stats = _MODULE._compute_null_stats(plan, ctx)
    assert set(stats) == {"iid", "clade"}
    assert stats["iid"]["count"] == 9
    assert stats["clade"]["count"] == 6
    assert stats["iid"]["std"] > 0
    assert stats["clade"]["std"] > 0

    with pytest.raises(ValueError, match="Unsupported null mode"):
        _MODULE._generate_chunk(
            {"mode": "unsupported", "size": 1, "np_seed": 1},
            {"n_species": 2},
        )


def test_parametric_calibration_warns_when_isotonic_fallback_is_used(monkeypatch):
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [0.5, 2.0],
            "wald_p": [0.6, 0.04],
        }
    )
    prep = {
        "phenotype": np.array([0.0, 1.0]),
        "phylo_cov": np.eye(2),
        "n_eff": 2.0,
        "species_list": np.array(["A", "B"]),
    }
    args = Namespace(
        null_mode="iid",
        null_mix=None,
        n_null=1,
        null_batch_size=1,
        seed=12,
        species_tree=None,
        clade_noise=0.0,
        skip_null_parquet=True,
        out_prefix="unused",
    )

    monkeypatch.setattr(_MODULE, "estimate_pagels_lambda", lambda *_: (0.0, 0.0))
    monkeypatch.setattr(
        _MODULE,
        "_build_plan",
        lambda *_: ([{"mode": "iid", "size": 2}], {"iid": 2}),
    )
    monkeypatch.setattr(
        _MODULE,
        "_compute_null_stats",
        lambda *_: {"iid": {"mean": 0.0, "std": 1.0}},
    )
    monkeypatch.setattr(_MODULE, "_generate_chunk", lambda *_: np.array([0.1, 0.2]))

    def fail_isotonic(*_args, **_kwargs):
        raise RuntimeError("synthetic isotonic failure")

    monkeypatch.setattr(_MODULE, "isotonic_decreasing_fit", fail_isotonic)

    with pytest.warns(RuntimeWarning, match="falling back to empirical mid-p"):
        out, payload, *_ = _MODULE._parametric_calibration(df, prep, args)

    assert payload["presence_absence"]["mode"] == "empirical"
    assert np.all(np.isfinite(out["p_val_calibrated"]))


def test_solver_null_helper_edges_and_metadata(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A", "B", "C"], dtype=object),
        phenotype=np.array([1.0, 0.0, 1.0]),
        phylo_cov=np.eye(3),
        covariates=np.empty((3, 0)),
        busco=np.array([]),
        pc_covariates=np.ones((3, 1)),
        n_eff=np.array([2.0]),
    )
    prep = _MODULE._load_prep_bundle(str(prep_path))

    assert prep["species_list"] == ["A", "B", "C"]
    assert prep["covariates"] is None
    assert prep["busco"] is None
    assert prep["n_eff"] == 2.0
    assert _MODULE._use_pc_fallback is package_use_pc_fallback
    assert _MODULE._permute_within_blocks is package_permute_within_blocks
    assert _MODULE._clade_permutation_indices is package_clade_permutation_indices
    assert _MODULE._resolve_solver_null_scheme is package_resolve_solver_null_scheme
    assert _MODULE._resolve_solver_null_binning is package_resolve_solver_null_binning
    assert _MODULE._is_response_null_scheme is package_is_response_null_scheme
    assert _MODULE._generate_solver_null_batch is package_generate_solver_null_batch
    assert (
        _MODULE._generate_solver_response_permutation_indices
        is package_generate_solver_response_permutation_indices
    )
    assert _MODULE._use_pc_fallback(prep, neff_threshold=3.0)
    assert not _MODULE._use_pc_fallback(prep, neff_threshold=1.0)

    assert (
        _MODULE._resolve_solver_null_scheme("phylo_matched", np.array([0.0, 1.0, 1.0]))
        == "liability"
    )
    assert (
        _MODULE._resolve_solver_null_scheme("phylo_matched", np.array([0.1, 0.3, 0.9]))
        == "rank_match"
    )
    assert _MODULE._resolve_solver_null_scheme("iid", prep["phenotype"]) == "iid"
    assert _MODULE._resolve_solver_null_binning("auto", "liability") == "matched"
    assert _MODULE._resolve_solver_null_binning("auto", "fixed_trait_clade") == "hybrid"
    assert _MODULE._resolve_solver_null_binning("auto", "iid") == "global"
    assert _MODULE._resolve_solver_null_binning("custom", "iid") == "custom"
    assert _MODULE._is_response_null_scheme("fixed_trait_clade")
    assert not _MODULE._is_response_null_scheme("iid")

    rng = np.random.default_rng(1)
    assert _MODULE._generate_solver_null_batch(
        prep=prep,
        resolved_scheme="iid",
        n_null=0,
        lam_hat=0.0,
        clade_blocks=None,
        rng=rng,
    ).shape == (0, 3)
    iid = _MODULE._generate_solver_null_batch(
        prep=prep,
        resolved_scheme="iid",
        n_null=2,
        lam_hat=0.0,
        clade_blocks=None,
        rng=np.random.default_rng(2),
    )
    assert iid.shape == (2, 3)
    assert sorted(iid[0].tolist()) == sorted(prep["phenotype"].tolist())
    with pytest.raises(ValueError, match="solver null scheme"):
        _MODULE._generate_solver_null_batch(
            prep=prep,
            resolved_scheme="bad",
            n_null=1,
            lam_hat=0.0,
            clade_blocks=None,
            rng=np.random.default_rng(3),
        )
    with pytest.raises(ValueError, match="species-tree"):
        _MODULE._generate_solver_null_batch(
            prep=prep,
            resolved_scheme="clade",
            n_null=1,
            lam_hat=0.0,
            clade_blocks=None,
            rng=np.random.default_rng(4),
        )

    empty_idx = _MODULE._generate_solver_response_permutation_indices(
        n_species=3,
        resolved_scheme="fixed_trait_clade",
        n_null=0,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(5),
    )
    assert empty_idx.shape == (0, 3)
    idx = _MODULE._generate_solver_response_permutation_indices(
        n_species=3,
        resolved_scheme="fixed_trait_clade",
        n_null=2,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(6),
    )
    assert idx.shape == (2, 3)
    assert np.all(idx[:, 2] == 2)
    assert (
        _MODULE._generate_solver_response_permutation_indices(
            n_species=3,
            resolved_scheme="iid",
            n_null=2,
            clade_blocks=None,
            rng=np.random.default_rng(7),
        )
        is None
    )
    with pytest.raises(ValueError, match="fixed_trait_clade"):
        _MODULE._generate_solver_response_permutation_indices(
            n_species=3,
            resolved_scheme="fixed_trait_clade",
            n_null=1,
            clade_blocks=None,
            rng=np.random.default_rng(8),
        )

    assert _MODULE._presence_bin_id(-0.5, 4) == "p00"
    assert _MODULE._presence_bin_id(2.0, 4) == "p03"
    assert _MODULE._quantile_edges([np.nan, np.inf], 3) == [0.0, 1.0]
    assert _MODULE._edge_bin(np.nan, [0.0, 1.0]) == 0
    assert (
        _MODULE._select_solver_null_orthogroups_from_meta
        is package_select_solver_null_orthogroups_from_meta
    )
    assert (
        _MODULE._select_solver_null_orthogroups
        is package_select_solver_null_orthogroups
    )
    assert (
        _MODULE._attach_solver_raw_p_metadata
        is package_attach_solver_raw_p_metadata
    )
    assert (
        _MODULE._select_representatives_by_bin
        is package_select_representatives_by_bin
    )

    mode_meta, _ = _MODULE._build_solver_bin_metadata(
        {
            "OG1": (np.array([1, 0, 1]), np.array([2.0, 0.0, 1.0])),
            "OG2": (np.array([1, 1, 1]), np.array([1.0, 1.0, 1.0])),
        },
        {"OG1", "OG2"},
        presence_bins=2,
        copy_bins=2,
    )
    _MODULE._attach_solver_raw_p_metadata(
        mode_meta,
        pd.DataFrame(
            {
                "orthogroup_id": ["OG1", "OG1", "OG2"],
                "test_mode": ["presence", "copy_number", "other"],
                "wald_p": [0.2, 0.05, np.nan],
            }
        ),
    )
    assert mode_meta["presence_absence"]["OG1"]["observed_raw_p"] == 0.2
    assert mode_meta["copy_number"]["OG1"]["observed_raw_p"] == 0.05

    reps = _MODULE._select_representatives_by_bin(
        {
            "OG1": {"bin": "a", "valid_representative": True, "observed_raw_p": 0.9},
            "OG2": {"bin": "a", "valid_representative": True, "observed_raw_p": 0.01},
            "OG3": {"bin": "b", "valid_representative": False, "observed_raw_p": 0.9},
        },
        n_select=0,
        reps_per_bin=2,
        seed=1,
        min_raw_p=0.5,
    )
    assert reps == {"a": ["OG1", "OG2"]}

    assert _MODULE._selected_predictor_fingerprint is package_selected_predictor_fingerprint
    assert _MODULE._clade_blocks_payload is package_clade_blocks_payload
    fingerprint = _MODULE._selected_predictor_fingerprint(
        {"OG1": (np.array([1.0, 0.0]), np.array([2.0, 0.0]))},
        ["OG1", "MISSING", "OG1"],
    )
    assert isinstance(fingerprint, str)
    assert len(fingerprint) > 0
    assert _MODULE._clade_blocks_payload([np.array([1, 2]), np.array([3])]) == [
        [1, 2],
        [3],
    ]


def test_path_expansion_and_solver_null_chunk_helpers(tmp_path: Path):
    assert _MODULE._expand_paths is package_expand_paths
    assert _MODULE._solver_null_chunk_task_count is package_solver_null_chunk_task_count
    assert (
        _MODULE._task_belongs_to_solver_null_chunk
        is package_task_belongs_to_solver_null_chunk
    )
    assert _MODULE._validate_solver_null_chunk is package_validate_solver_null_chunk

    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    first.write_text("x\n1\n")
    second.write_text("x\n2\n")

    expanded = _MODULE._expand_paths(
        [str(tmp_path / "*.csv"), str(first), str(tmp_path / "missing.csv")]
    )
    assert expanded == [first, second]

    assert _MODULE._solver_null_chunk_task_count(10, 3, 0) == 4
    assert _MODULE._solver_null_chunk_task_count(10, 3, 2) == 3
    assert _MODULE._solver_null_chunk_task_count(2, 5, 3) == 0
    assert _MODULE._task_belongs_to_solver_null_chunk(8, 3, 2) is True
    assert _MODULE._task_belongs_to_solver_null_chunk(8, 3, 1) is False
    with pytest.raises(ValueError, match="chunk-index"):
        _MODULE._validate_solver_null_chunk(3, 3)


def test_collect_solver_null_pools_global_records_errors_without_swallowing():
    assert _MODULE._package_build_solver_state is package_build_solver_state
    assert _MODULE._package_iter_solver_null_tasks is package_iter_solver_null_tasks
    assert _MODULE._package_solver_null_tasks is package_solver_null_tasks
    assert _MODULE._package_solver_null_task_count is package_solver_null_task_count
    assert _MODULE._solver_null_pool_container is package_solver_null_pool_container
    assert (
        _MODULE._selected_solver_og_count_for_mode
        is package_selected_solver_og_count_for_mode
    )
    assert (
        _MODULE._package_collect_solver_null_pools
        is package_collect_solver_null_pools
    )

    tasks = [
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "og_id": "OG1",
            "perm_index": 0,
        },
        {"mode": "copy_number", "bin_id": "global", "og_id": "OG1", "perm_index": 0},
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "og_id": "OG2",
            "perm_index": 1,
        },
        {"mode": "copy_number", "bin_id": "global", "og_id": "BAD", "perm_index": 1},
    ]

    def solve_task(task):
        if task["og_id"] == "BAD":
            raise RuntimeError("failed")
        if task["og_id"] == "OG2":
            return np.nan
        return 1.0 if task["mode"] == "presence_absence" else -2.0

    with pytest.warns(RuntimeWarning, match="test failure; emitting NaN"):
        pools, errors = _MODULE._collect_solver_null_pools(
            tasks=tasks,
            resolved_binning="global",
            solve_task=solve_task,
            total_tasks=len(tasks),
            progress_started_at=0.0,
            failure_message="test failure",
            progress_every=0,
        )

    assert pools == {"presence_absence": [1.0], "copy_number": [-2.0]}
    assert errors == Counter({"copy_number:RuntimeError": 1})


def test_collect_solver_null_pools_matched_keeps_mode_and_bin_pools():
    tasks = [
        {"mode": "presence_absence", "bin_id": "p00", "og_id": "OG1", "perm_index": 0},
        {"mode": "presence_absence", "bin_id": "p00", "og_id": "OG2", "perm_index": 0},
        {"mode": "copy_number", "bin_id": "m00_z00", "og_id": "OG3", "perm_index": 0},
    ]

    pools, errors = _MODULE._collect_solver_null_pools(
        tasks=tasks,
        resolved_binning="matched",
        solve_task=lambda task: len(task["og_id"]),
        total_tasks=len(tasks),
        progress_started_at=0.0,
        failure_message="unused",
        progress_every=0,
    )

    assert pools == {
        "presence_absence": {"p00": [3.0, 3.0]},
        "copy_number": {"m00_z00": [3.0]},
    }
    assert errors == Counter()


def test_bh_fdr_matches_known_example():
    p = np.array([0.01, 0.03, 0.04], dtype=float)
    out = bh_fdr(p)
    expected = np.array([0.03, 0.04, 0.04], dtype=float)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


def test_bh_fdr_preserves_nan_and_monotone_order():
    p = np.array([0.2, np.nan, 0.01, 0.04], dtype=float)
    out = bh_fdr(p)

    assert np.isnan(out[1])
    assert np.all((out[[0, 2, 3]] >= 0.0) & (out[[0, 2, 3]] <= 1.0))

    finite_in = p[np.isfinite(p)]
    finite_out = out[np.isfinite(out)]
    order = np.argsort(finite_in)
    assert np.all(np.diff(finite_out[order]) >= -1e-12)


def test_bh_fdr_marks_out_of_range_p_values_invalid():
    p = np.array([-0.1, 0.01, 0.5, 1.2, np.nan], dtype=float)
    out = bh_fdr(p)
    expected_valid = multipletests(np.array([0.01, 0.5], dtype=float), method="fdr_bh")[
        1
    ]

    assert np.isnan(out[0])
    assert np.isnan(out[3])
    assert np.isnan(out[4])
    np.testing.assert_allclose(out[[1, 2]], expected_valid, rtol=0, atol=1e-12)


def test_rank_top_candidates_breaks_calibrated_p_ties_by_abs_z():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["LOW", "HIGH", "MID"],
            "test_mode": ["presence_absence", "presence_absence", "copy_number"],
            "p_val_calibrated": [1e-4, 1e-4, 1e-3],
            "z_score": [2.0, -9.0, 5.0],
        }
    )

    out = rank_top_candidates(df, top_n=1)

    assert out["orthogroup_id"].tolist() == ["HIGH"]


def test_rank_top_candidates_excludes_not_testable_rows():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["CONST", "HIT"],
            "test_mode": ["presence_absence", "presence_absence"],
            "p_val_calibrated": [0.0, 0.05],
            "z_score": [0.0, 2.0],
            "testable": [False, True],
        }
    )

    out = rank_top_candidates(df, top_n=2)

    assert out["orthogroup_id"].tolist() == ["HIT"]


@settings(max_examples=100, deadline=None)
@given(
    z_scores=st.lists(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-100.0, max_value=100.0
        ),
        min_size=1,
        max_size=100,
    )
)
def test_rank_top_candidates_orders_empirical_floor_ties_by_abs_z(z_scores):
    df = pd.DataFrame(
        {
            "orthogroup_id": [f"OG{i:04d}" for i in range(len(z_scores))],
            "test_mode": ["presence_absence"] * len(z_scores),
            "p_val_calibrated": [1e-4] * len(z_scores),
            "z_score": z_scores,
        }
    )

    out = rank_top_candidates(df, top_n=len(df))

    ranked_abs_z = out["z_score"].abs().to_numpy()
    assert np.all(np.diff(ranked_abs_z) <= 1e-12)


def test_uniform_ks_reports_distance_and_sample_size():
    stats = uniform_ks(np.array([0.25, 0.5, 0.75], dtype=float))

    assert stats["ks_n"] == 3
    assert 0.0 <= stats["ks_d"] <= 1.0
    assert 0.0 <= stats["ks_p"] <= 1.0


def test_lambda_gc_tail90_reports_finite_positive_tail_value():
    chi2_vals = np.array([0.1, 0.2, 1.0, 4.0, 9.0], dtype=float)
    value = lambda_gc_tail90_from_chi2(chi2_vals)
    expected = np.quantile(chi2_vals, 0.9) / stats.chi2.ppf(0.9, 1)

    assert np.isfinite(value)
    assert value > 0
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)


def test_lambda_gc_from_z_ignores_non_finite_values():
    z = np.array([1.0, np.nan, 2.0, np.inf], dtype=float)
    expected = np.median(np.array([1.0, 4.0])) / _MODULE._CHI2_MEDIAN_1DF

    np.testing.assert_allclose(lambda_gc_from_z(z), expected, rtol=0, atol=1e-12)
    assert np.isnan(lambda_gc_from_z(np.array([np.nan, np.inf], dtype=float)))


def test_selected_predictor_fingerprint_changes_when_values_change():
    predictor_map = {
        "OG1": (np.array([1.0, 0.0]), np.array([2.0, 0.0])),
        "OG2": (np.array([0.0, 1.0]), np.array([0.0, 3.0])),
    }
    changed = {
        "OG1": (np.array([1.0, 0.0]), np.array([2.0, 1.0])),
        "OG2": predictor_map["OG2"],
    }

    original_hash = _MODULE._selected_predictor_fingerprint(
        predictor_map, ["OG1", "OG2"]
    )
    changed_hash = _MODULE._selected_predictor_fingerprint(changed, ["OG1", "OG2"])

    assert original_hash != changed_hash


def test_calibration_output_helpers_normalize_modes_and_inputs():
    assert _MODULE._ensure_test_mode_column is package_ensure_test_mode_column
    assert _MODULE._calibration_input_paths is package_calibration_input_paths
    assert _MODULE._solver_fit_input_paths is package_solver_fit_input_paths

    no_mode = pd.DataFrame({"orthogroup_id": ["OG1"]})
    from_test = pd.DataFrame({"orthogroup_id": ["OG2"], "test": ["copy_number"]})

    assert _MODULE._ensure_test_mode_column(no_mode)["test_mode"].tolist() == [
        "presence_absence"
    ]
    assert _MODULE._ensure_test_mode_column(from_test)["test_mode"].tolist() == [
        "copy_number"
    ]

    args = Namespace(
        genome_wide="gw.csv",
        prep_npz="prep.npz",
        count_matrix=None,
        gene_tree_list=None,
        gene_tree_glob="trees/*.nwk",
        solver_null_input=["null0.csv", "null1.csv"],
    )
    assert _MODULE._calibration_input_paths(args) == [
        "gw.csv",
        "prep.npz",
        "trees/*.nwk",
        "null0.csv",
        "null1.csv",
    ]

    args.count_matrix = "counts.tsv"
    assert _MODULE._solver_fit_input_paths(args) == [
        "gw.csv",
        "prep.npz",
        "counts.tsv",
    ]


def test_add_calibration_diagnostics_adds_qc_columns_and_payload_metrics():
    assert _MODULE._add_calibration_diagnostics is package_add_calibration_diagnostics

    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "test_mode": ["presence_absence", "presence_absence", "copy_number"],
            "wald_p": [0.2, 0.05, 0.4],
            "p_val_calibrated": [0.3, 0.1, 0.5],
            "z_score": [0.5, 2.0, -0.2],
        }
    )
    mode_payload = {"presence_absence": {}, "copy_number": {}}

    out = _MODULE._add_calibration_diagnostics(
        df,
        mode_payload,
        {"presence_absence": 1.2, "copy_number": 0.8},
        {"presence_absence": 1.0, "copy_number": 0.7},
    )

    for col in [
        "p_value_raw",
        "p_value_calibrated",
        "lambda_gc_raw",
        "lambda_gc_calibrated",
        "ks_d_raw",
        "ks_d_calibrated",
        "lambda_gc_90_raw",
        "lambda_gc_90_calibrated",
    ]:
        assert col in out.columns
    assert out["p_value_raw"].tolist() == [0.2, 0.05, 0.4]
    assert mode_payload["presence_absence"]["ks_n_raw"] == 2
    assert np.isfinite(mode_payload["presence_absence"]["lambda_gc_90_calibrated"])


def test_build_calibrator_and_null_archive_payloads_for_backends():
    assert _MODULE._build_calibrator_payload is package_build_calibrator_payload
    assert _MODULE._null_archive_payload is package_null_archive_payload

    prep = {"phenotype": np.array([1.0, 0.0]), "n_eff": 2.0}
    param_args = Namespace(
        calibration_backend="parametric",
        rho_blend=0.1,
        auto_rho=False,
        n_null=50,
        null_batch_size=10,
        null_mode="pagel",
    )
    mode_payload = {
        "presence_absence": {"mode": "isotonic"},
        "_meta": {"n_null": 40, "null_batch_size": 5, "null_modes": ["iid"]},
        "_parquet": {"presence_absence": "nulls.parquet"},
    }

    cal_payload, parquet_map = _MODULE._build_calibrator_payload(
        args=param_args, prep=prep, mode_payload=mode_payload, lam_hat=0.25
    )
    archive = _MODULE._null_archive_payload(
        args=param_args, prep=prep, cal_payload=cal_payload, parquet_map=parquet_map
    )

    assert cal_payload["diagnostic_only"] is True
    assert cal_payload["presence"] == {"mode": "isotonic"}
    assert cal_payload["n_null"] == 40
    assert archive["n_null"] == 50
    assert archive["null_modes"] == ["iid"]
    assert archive["parquet"] == {"presence_absence": "nulls.parquet"}

    solver_args = Namespace(
        calibration_backend="solver_permutation",
        rho_blend=0.2,
        auto_rho=True,
        solver_null_ogs=3,
        solver_null_perms=7,
        solver_null_scheme="fixed_trait_clade",
        solver_null_binning="matched",
        solver_presence_bins=4,
        solver_copy_bins=5,
        solver_reps_per_bin=2,
        solver_representative_min_raw_p=0.1,
        n_null=999,
        null_batch_size=999,
    )
    solver_payload, solver_parquet = _MODULE._build_calibrator_payload(
        args=solver_args,
        prep=prep,
        mode_payload={"copy_number": {"mode": "empirical"}},
        lam_hat=0.5,
    )
    solver_archive = _MODULE._null_archive_payload(
        args=solver_args,
        prep=prep,
        cal_payload=solver_payload,
        parquet_map=solver_parquet,
    )

    assert solver_payload["diagnostic_only"] is False
    assert solver_payload["copynumber"] == {"mode": "empirical"}
    assert solver_payload["solver_null_perms"] == 7
    assert solver_archive["n_null"] is None
    assert solver_archive["solver_null_scheme"] == "fixed_trait_clade"


def test_auto_rho_validation_and_output_artifact_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    assert _MODULE._calibration_output_paths is package_calibration_output_paths
    assert _MODULE._read_result_table is package_read_result_table
    assert _MODULE._write_calibration_artifacts is package_write_calibration_artifacts
    assert _MODULE._apply_auto_rho is package_apply_auto_rho
    assert (
        _MODULE._validate_solver_permutation_args
        is package_validate_solver_permutation_args
    )

    args = Namespace(
        auto_rho=True,
        solver_meta=str(tmp_path / "solver_meta.json"),
        rho_blend=0.0,
        neff_threshold=12.0,
    )
    Path(args.solver_meta).write_text(json.dumps({"rho_blend": 0.35}))
    _MODULE._apply_auto_rho(args, {"phylo_cov": np.eye(3)})
    assert args.rho_blend == 0.35
    assert "read rho=0.3500" in capsys.readouterr().out

    args.solver_meta = str(tmp_path / "missing.json")
    monkeypatch.setattr(
        package_calibrate_config, "find_optimal_rho", lambda *a, **k: 0.97
    )
    _MODULE._apply_auto_rho(args, {"phylo_cov": np.eye(3)})
    assert args.rho_blend == 1.0

    args.auto_rho = False
    args.rho_blend = 0.12
    _MODULE._apply_auto_rho(args, {"phylo_cov": np.eye(3)})
    assert args.rho_blend == 0.12

    valid = Namespace(
        gene_tree_glob=None,
        gene_tree_list=None,
        count_matrix="counts.tsv",
        solver_null_perms=1,
    )
    _MODULE._validate_solver_permutation_args(valid)
    with pytest.raises(ValueError, match="requires --gene-tree"):
        _MODULE._validate_solver_permutation_args(
            Namespace(
                gene_tree_glob=None,
                gene_tree_list=None,
                count_matrix=None,
                solver_null_perms=1,
            )
        )
    with pytest.raises(ValueError, match="must be > 0"):
        _MODULE._validate_solver_permutation_args(
            Namespace(
                gene_tree_glob="*.nwk",
                gene_tree_list=None,
                count_matrix=None,
                solver_null_perms=0,
            )
        )

    out_prefix = str(tmp_path / "cal")
    paths = _MODULE._calibration_output_paths(out_prefix)
    assert paths["genome_wide"] == tmp_path / "cal_genome_wide_stats.csv"
    assert paths["null_archive"] == out_prefix + "_null_z.npy"

    artifact_args = Namespace(
        out_prefix=out_prefix,
        calibration_backend="parametric",
        rho_blend=0.2,
        auto_rho=False,
        n_null=5,
        null_batch_size=2,
        null_mode="iid",
    )
    prep = {"phenotype": np.array([1.0, 0.0]), "n_eff": 2.0}
    df = pd.DataFrame({"orthogroup_id": ["OG1"], "p_val_calibrated": [0.5]})
    top = df.copy()
    mode_payload = {
        "presence_absence": {"mode": "empirical"},
        "_meta": {"n_null": 5, "null_batch_size": 2, "null_modes": ["iid"]},
        "_parquet": {"presence_absence": None},
    }
    paths, cal_payload, parquet_map = _MODULE._write_calibration_artifacts(
        args=artifact_args,
        prep=prep,
        df=df,
        top=top,
        mode_payload=mode_payload,
        lam_hat=0.1,
    )
    assert Path(paths["genome_wide"]).exists()
    assert Path(paths["top_candidates"]).exists()
    assert Path(paths["calibrator"]).exists()
    assert Path(paths["null_archive"]).exists()
    assert cal_payload["diagnostic_only"] is True
    assert parquet_map == {"presence_absence": None}


def test_parametric_null_mode_resolution_and_guard_helpers():
    args = Namespace(null_mode="mix", null_mix=" Pagel, iid ,clade ")
    assert _MODULE._resolve_parametric_null_modes(args) == ["pagel", "iid", "clade"]

    with pytest.raises(ValueError, match="--null-mix"):
        _MODULE._resolve_parametric_null_modes(
            Namespace(null_mode="mix", null_mix=None)
        )
    with pytest.raises(ValueError, match="Unsupported null mode"):
        _MODULE._resolve_parametric_null_modes(
            Namespace(null_mode="bad", null_mix=None)
        )

    obs_sd, guard = _MODULE._parametric_guard_info(
        np.array([0.0, 3.0, 6.0], dtype=float), n_eff=10.0
    )
    assert obs_sd > 2.0
    assert guard["enabled"] is True
    assert guard["reasons"] == ["low_neff", "inflated_sd"]
    assert guard["scale_factor"] == obs_sd

    obs_sd, guard = _MODULE._parametric_guard_info(
        np.array([0.0, 0.5, 1.0], dtype=float), n_eff=30.0
    )
    assert guard == {"enabled": False, "reasons": [], "scale_factor": 1.0}


def test_parametric_clade_block_map_and_midp_count_accumulator(
    monkeypatch: pytest.MonkeyPatch,
):
    args = Namespace(species_tree="tree.nwk", clade_blocks=2)
    monkeypatch.setattr(
        _MODULE,
        "derive_clade_blocks",
        lambda *args, **kwargs: [np.array([0, 2]), np.array([1])],
    )

    block_map, n_blocks = _MODULE._parametric_clade_block_map(
        args=args,
        species_list=["A", "B", "C", "D"],
        n_species=4,
        mode_sequence=["clade"],
    )

    np.testing.assert_array_equal(block_map, np.array([0, 1, 0, 2]))
    assert n_blocks == 3

    no_map, no_blocks = _MODULE._parametric_clade_block_map(
        args=args,
        species_list=None,
        n_species=4,
        mode_sequence=["pagel"],
    )
    assert no_map is None
    assert no_blocks == 0

    with pytest.raises(ValueError, match="species_list"):
        _MODULE._parametric_clade_block_map(
            args=args,
            species_list=None,
            n_species=4,
            mode_sequence=["clade"],
        )

    gt = np.zeros(3, dtype=np.int64)
    eq = np.zeros(3, dtype=np.int64)
    abs_obs = np.array([0.5, 1.0, 2.0], dtype=float)
    chunk = np.array([-1.0, 0.5, 2.5], dtype=float)
    _MODULE._accumulate_midp_counts_from_chunk(
        gt=gt, eq=eq, abs_obs=abs_obs, chunk_scaled=chunk
    )
    np.testing.assert_array_equal(gt, np.array([2, 1, 1]))
    np.testing.assert_array_equal(eq, np.array([1, 1, 0]))


def test_liability_threshold_nulls_preserve_binary_case_count():
    observed = np.array([1, 0, 0, 1, 0], dtype=float)
    sims = simulate_liability_threshold_nulls(
        observed, np.eye(5), 0.5, 8, np.random.default_rng(3)
    )

    assert sims.shape == (8, 5)
    assert set(np.unique(sims)).issubset({0.0, 1.0})
    assert set(np.sum(sims, axis=1)) == {float(np.sum(observed))}


def test_rank_matched_nulls_preserve_observed_values():
    observed = np.array([3.0, 1.0, 2.0, 8.0], dtype=float)
    sims = simulate_rank_matched_nulls(
        observed, np.eye(4), 0.25, 6, np.random.default_rng(4)
    )

    assert sims.shape == (6, 4)
    for row in sims:
        np.testing.assert_array_equal(np.sort(row), np.sort(observed))


def test_solver_bin_metadata_and_representatives_are_seed_stable():
    predictor_map = {
        "OG1": (np.array([1, 0, 0, 0]), np.array([1, 0, 0, 0])),
        "OG2": (np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0])),
        "OG3": (np.array([1, 1, 1, 0]), np.array([0, 1, 2, 3])),
    }
    meta, payload = _build_solver_bin_metadata(
        predictor_map,
        {"OG1", "OG2", "OG3"},
        presence_bins=4,
        copy_bins=2,
    )
    selected_a = _select_representatives_by_bin(
        meta["presence_absence"], n_select=2, reps_per_bin=1, seed=7
    )
    selected_b = _select_representatives_by_bin(
        meta["presence_absence"], n_select=2, reps_per_bin=1, seed=7
    )

    assert payload["presence_absence"]["n_bins"] == 4
    assert payload["copy_number"]["n_bins"] == 2
    assert selected_a == selected_b
    assert sum(len(v) for v in selected_a.values()) <= 2


def test_representative_selection_prefers_p_neutral_ogs_with_high_p_fallback():
    mode_meta = {
        "signal": {"bin": "p01", "valid_representative": True, "observed_raw_p": 1e-8},
        "neutral": {"bin": "p01", "valid_representative": True, "observed_raw_p": 0.8},
        "weak": {"bin": "p02", "valid_representative": True, "observed_raw_p": 0.04},
        "less_weak": {
            "bin": "p02",
            "valid_representative": True,
            "observed_raw_p": 0.09,
        },
    }

    selected = _select_representatives_by_bin(
        mode_meta,
        n_select=2,
        reps_per_bin=1,
        seed=7,
        min_raw_p=0.1,
    )

    assert selected["p01"] == ["neutral"]
    assert selected["p02"] == ["less_weak"]


def test_parametric_backend_marks_output_diagnostic_only(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A_a", "B_b", "C_c"], dtype=str),
        phylo_cov=np.eye(3, dtype=float),
        phenotype=np.array([0.0, 1.0, 0.0], dtype=float),
        busco=np.array([]),
        covariates=np.empty((3, 0)),
        bridge_weights=np.ones(3, dtype=float),
        pc_covariates=np.empty((3, 0)),
        n_eff=np.array([3.0], dtype=float),
    )

    gw = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1", "OG2", "OG2"],
            "test_mode": [
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
            ],
            "z_score": [0.5, 0.3, 1.2, 0.9],
            "wald_p": [0.6, 0.7, 0.2, 0.4],
        }
    )
    gw_path = tmp_path / "genome.csv"
    gw.to_csv(gw_path, index=False)

    out_prefix = tmp_path / "cal"
    proc = subprocess.run(
        [
            sys.executable,
            str(_CALIBRATE_PATH),
            "--genome-wide",
            str(gw_path),
            "--prep-npz",
            str(prep_path),
            "--calibration-backend",
            "parametric",
            "--n-null",
            "8",
            "--null-batch-size",
            "4",
            "--out-prefix",
            str(out_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "diagnostic-only" in proc.stderr

    cal_payload = json.loads((tmp_path / "cal_calibrator.json").read_text())
    assert cal_payload["calibration_backend"] == "parametric"
    assert cal_payload["diagnostic_only"] is True

    out_df = pd.read_csv(tmp_path / "cal_genome_wide_stats.csv")
    assert "fdr" in out_df.columns
    assert "p_value_calibrated" in out_df.columns
    for col in (
        "feature_id",
        "feature_type",
        "model_family",
        "effect",
        "direction",
        "empirical_p",
        "empirical_q",
        "n_species",
        "n_trait_positive",
        "n_trait_negative",
        "n_null_replicates",
        "calibration_mode",
        "calibration_status",
        "convergence_status",
        "species_mask_id",
        "settings_hash",
        "tree_hash",
        "trait_hash",
        "dedup_signature",
    ):
        assert col in out_df.columns
    np.testing.assert_allclose(out_df["empirical_p"], out_df["p_val_calibrated"])
    np.testing.assert_allclose(out_df["empirical_q"], out_df["fdr"])
    assert set(out_df["calibration_status"]) == {"diagnostic_only"}
    assert set(out_df["n_species"]) == {3}
    for col in (
        "ks_d_raw",
        "ks_p_raw",
        "ks_n_raw",
        "ks_d_calibrated",
        "ks_p_calibrated",
        "ks_n_calibrated",
        "lambda_gc_90_raw",
        "lambda_gc_90_calibrated",
    ):
        assert col in out_df.columns
    assert set(out_df["ks_n_raw"]) == {2}
    assert set(out_df["ks_n_calibrated"]) == {2}

    mode_payload = cal_payload["modes"]["presence_absence"]
    assert "ks_d_raw" in mode_payload
    assert "ks_p_raw" in mode_payload
    assert "ks_d_calibrated" in mode_payload
    assert "ks_p_calibrated" in mode_payload
    assert "lambda_gc_90_raw" in mode_payload
    assert "lambda_gc_90_calibrated" in mode_payload


def test_solver_permutation_phylo_matched_binned_outputs_metadata(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A_a", "B_b", "C_c", "D_d"], dtype=str),
        phylo_cov=np.eye(4, dtype=float),
        phenotype=np.array([1.0, 0.0, 1.0, 0.0], dtype=float),
        busco=np.array([]),
        covariates=np.empty((4, 0)),
        bridge_weights=np.ones(4, dtype=float),
        pc_covariates=np.empty((4, 0)),
        n_eff=np.array([4.0], dtype=float),
    )
    gw = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1", "OG2", "OG2", "OG3", "OG3"],
            "test_mode": [
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
            ],
            "z_score": [0.2, 0.3, 0.8, 0.4, 1.0, 0.7],
            "wald_p": [0.8, 0.7, 0.4, 0.6, 0.3, 0.5],
        }
    )
    gw_path = tmp_path / "genome.csv"
    gw.to_csv(gw_path, index=False)
    count_path = tmp_path / "counts.tsv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "A_a": [1, 1, 0],
            "B_b": [0, 1, 1],
            "C_c": [0, 0, 2],
            "D_d": [0, 0, 3],
        }
    ).to_csv(count_path, sep="\t", index=False)

    out_prefix = tmp_path / "cal"
    proc = subprocess.run(
        [
            sys.executable,
            str(_CALIBRATE_PATH),
            "--genome-wide",
            str(gw_path),
            "--prep-npz",
            str(prep_path),
            "--calibration-backend",
            "solver_permutation",
            "--count-matrix",
            str(count_path),
            "--solver-null-scheme",
            "phylo_matched",
            "--solver-null-binning",
            "matched",
            "--solver-null-ogs",
            "3",
            "--solver-null-perms",
            "2",
            "--solver-null-min-pool",
            "1",
            "--solver-presence-bins",
            "3",
            "--solver-copy-bins",
            "2",
            "--solver-reps-per-bin",
            "1",
            "--rho-blend",
            "1.0",
            "--out-prefix",
            str(out_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    out_df = pd.read_csv(tmp_path / "cal_genome_wide_stats.csv")
    for col in (
        "calibration_bin",
        "calibration_null_pool_size",
        "calibration_null_scheme",
        "calibration_null_binning",
        "empirical_p",
        "empirical_q",
        "n_null_replicates",
        "calibration_mode",
        "calibration_status",
        "settings_hash",
        "feature_matrix_hash",
        "lambda_gc_90_raw",
        "lambda_gc_90_calibrated",
    ):
        assert col in out_df.columns
    np.testing.assert_allclose(out_df["empirical_p"], out_df["p_val_calibrated"])
    np.testing.assert_allclose(out_df["empirical_q"], out_df["fdr"])
    assert (
        out_df["n_null_replicates"].tolist()
        == out_df["calibration_null_pool_size"].tolist()
    )
    assert set(out_df["calibration_mode"]) == {"solver_permutation"}
    assert set(out_df["calibration_status"]).issubset({"ok", "global_fallback"})
    assert set(out_df["calibration_null_scheme"]) == {"liability"}
    assert set(out_df["calibration_null_binning"]) == {"matched"}

    cal_payload = json.loads((tmp_path / "cal_calibrator.json").read_text())
    assert cal_payload["solver_null_scheme"] == "phylo_matched"
    assert cal_payload["solver_null_binning"] == "matched"
    assert (
        cal_payload["modes"]["presence_absence"]["solver_null_scheme_resolved"]
        == "liability"
    )
    assert "bins" in cal_payload["modes"]["presence_absence"]


def test_solver_permutation_fit_apply_matches_full_run(tmp_path: Path):
    prep_path, gw_path, count_path = _write_tiny_solver_calibration_inputs(tmp_path)
    common = _tiny_solver_calibration_common_args(prep_path, gw_path, count_path)
    full_prefix = tmp_path / "full"
    proc = subprocess.run(
        [*common, "--out-prefix", str(full_prefix)],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    shard0 = tmp_path / "null0.csv"
    shard1 = tmp_path / "null1.csv"
    for idx, shard in enumerate([shard0, shard1]):
        proc = subprocess.run(
            [
                *common,
                "--solver-null-task",
                "fit",
                "--solver-null-n-chunks",
                "2",
                "--solver-null-chunk-index",
                str(idx),
                "--solver-null-output",
                str(shard),
                "--out-prefix",
                str(tmp_path / f"fit{idx}"),
            ],
            env=_SUBPROCESS_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert shard.exists()

    apply_prefix = tmp_path / "apply"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(tmp_path / "null*.csv"),
            "--out-prefix",
            str(apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    full_df = _sorted_solver_results(tmp_path / "full_genome_wide_stats.csv")
    apply_df = _sorted_solver_results(tmp_path / "apply_genome_wide_stats.csv")
    _assert_solver_calibration_results_equal(full_df, apply_df)
    assert set(pd.read_csv(shard0)["task_index"]).isdisjoint(
        set(pd.read_csv(shard1)["task_index"])
    )

    packed_dir = tmp_path / "packed_nulls"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-n-chunks",
            "2",
            "--solver-null-chunk-indices",
            "0-1",
            "--solver-null-workers",
            "2",
            "--solver-null-output-dir",
            str(packed_dir),
            "--out-prefix",
            str(tmp_path / "packed_fit"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (packed_dir / "chunk0.parquet").exists()
    assert (packed_dir / "chunk1.parquet").exists()
    assert (packed_dir / "manifest.json").exists()
    packed_meta = json.loads((packed_dir / "chunk0.parquet.json").read_text())
    assert packed_meta["settings_hash"]
    assert packed_meta["dedup_enabled"] is True

    packed_apply_prefix = tmp_path / "packed_apply"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(packed_dir / "chunk*.parquet"),
            "--out-prefix",
            str(packed_apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    packed_apply_df = _sorted_solver_results(
        tmp_path / "packed_apply_genome_wide_stats.csv"
    )
    _assert_solver_calibration_results_equal(full_df, packed_apply_df)

    packed_single_dir = tmp_path / "packed_single_worker_nulls"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-n-chunks",
            "2",
            "--solver-null-chunk-indices",
            "0-1",
            "--solver-null-workers",
            "1",
            "--solver-null-output-dir",
            str(packed_single_dir),
            "--out-prefix",
            str(tmp_path / "packed_single_fit"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    packed_single_apply_prefix = tmp_path / "packed_single_apply"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(packed_single_dir / "chunk*.parquet"),
            "--out-prefix",
            str(packed_single_apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    packed_single_apply_df = _sorted_solver_results(
        tmp_path / "packed_single_apply_genome_wide_stats.csv"
    )
    _assert_solver_calibration_results_equal(full_df, packed_single_apply_df)

    sequential_rows = pd.concat(
        [pd.read_csv(shard0), pd.read_csv(shard1)], ignore_index=True
    )
    packed_rows = pd.concat(
        [
            pd.read_parquet(packed_dir / "chunk0.parquet"),
            pd.read_parquet(packed_dir / "chunk1.parquet"),
        ],
        ignore_index=True,
    )
    packed_single_rows = pd.concat(
        [
            pd.read_parquet(packed_single_dir / "chunk0.parquet"),
            pd.read_parquet(packed_single_dir / "chunk1.parquet"),
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(
        _sort_solver_null_rows(sequential_rows),
        _sort_solver_null_rows(packed_rows),
        check_dtype=False,
    )
    pd.testing.assert_frame_equal(
        _sort_solver_null_rows(sequential_rows),
        _sort_solver_null_rows(packed_single_rows),
        check_dtype=False,
    )


def test_solver_permutation_add_pval_fields_fit_apply(tmp_path: Path):
    assert _MODULE._empty_pval_add_columns is package_empty_pval_add_columns
    assert _MODULE._apply_score_empirical_fields is package_apply_score_empirical_fields
    assert _MODULE._apply_tail_fields is package_apply_tail_fields
    assert (
        _MODULE._load_solver_null_pools_for_column
        is package_load_solver_null_pools_for_column
    )
    assert _MODULE._flatten_mode_null_pool is package_flatten_mode_null_pool
    assert _MODULE._pool_for_calibration_row is package_pool_for_calibration_row
    assert _MODULE._tail_extrapolated_p is package_tail_extrapolated_p

    prep_path, gw_path, count_path = _write_tiny_solver_calibration_inputs(tmp_path)
    common = [
        *_tiny_solver_calibration_common_args(prep_path, gw_path, count_path),
        "--add-pval-fields",
    ]
    shard = tmp_path / "null_adds.csv"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-output",
            str(shard),
            "--out-prefix",
            str(tmp_path / "fit_adds"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    shard_df = pd.read_csv(shard)
    assert {
        "score_z",
        "score_p_asymptotic",
        "score_p_spa",
        "score_spa_status",
        "score_spa_iterations",
    }.issubset(shard_df.columns)
    assert shard_df["score_z"].notna().any()

    apply_prefix = tmp_path / "apply_adds"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(shard),
            "--out-prefix",
            str(apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = pd.read_csv(tmp_path / "apply_adds_genome_wide_stats.csv")
    expected = {
        "score_z",
        "score_p_asymptotic",
        "score_p_empirical",
        "score_q_empirical",
        "score_empirical_status",
        "score_p_spa",
        "score_spa_status",
        "score_spa_iterations",
        "firth_status",
        "firth_p",
        "rank_abs_z",
        "rank_score_p_asymptotic",
        "rank_score_p_spa",
        "rank_score_p_empirical",
        "rank_tail_extrapolated",
        "rank_empirical_then_abs_z",
        "p_tail_extrapolated",
        "tail_fit_status",
    }
    assert expected.issubset(out.columns)
    assert out["score_status"].eq("ok").any()
    assert out["score_empirical_status"].eq("ok").any()
    assert (
        out["score_spa_status"]
        .isin(["ok", "normal_fallback_near_mean", "ok_boundary", "not_testable"])
        .any()
    )
    spa_ok = out["score_spa_status"].isin(
        ["ok", "normal_fallback_near_mean", "ok_boundary"]
    )
    assert out.loc[spa_ok, "score_p_spa"].between(0.0, 1.0).all()
    assert out["rank_empirical_then_abs_z"].notna().all()


def test_solver_null_packed_rerun_is_deterministic_and_resume_skips(
    tmp_path: Path,
):
    prep_path, gw_path, count_path = _write_tiny_solver_calibration_inputs(tmp_path)
    common = _tiny_solver_calibration_common_args(prep_path, gw_path, count_path)

    def run_fit(output_dir: Path, out_prefix: Path, *, resume: bool = False):
        command = [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-n-chunks",
            "2",
            "--solver-null-chunk-indices",
            "0-1",
            "--solver-null-workers",
            "1",
            "--solver-null-output-dir",
            str(output_dir),
            "--out-prefix",
            str(out_prefix),
        ]
        if resume:
            command.append("--resume")
        proc = subprocess.run(
            command,
            env=_SUBPROCESS_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return proc

    dir_a = tmp_path / "det_a"
    dir_b = tmp_path / "det_b"
    run_fit(dir_a, tmp_path / "det_a_fit")
    clean_manifest_a = json.loads((dir_a / "manifest.json").read_text())
    before_hashes = {
        name: _MODULE._file_sha256(dir_a / name)
        for name in [
            "chunk0.parquet",
            "chunk0.parquet.json",
            "chunk1.parquet",
            "chunk1.parquet.json",
        ]
    }
    resume_proc = run_fit(dir_a, tmp_path / "det_a_resume_fit", resume=True)
    assert "resume: skipping completed solver-null chunk 0" in resume_proc.stdout
    assert "resume: skipping completed solver-null chunk 1" in resume_proc.stdout
    assert before_hashes == {
        name: _MODULE._file_sha256(dir_a / name)
        for name in [
            "chunk0.parquet",
            "chunk0.parquet.json",
            "chunk1.parquet",
            "chunk1.parquet.json",
        ]
    }
    resume_manifest = json.loads((dir_a / "manifest.json").read_text())
    assert resume_manifest["resume"] is True

    run_fit(dir_b, tmp_path / "det_b_fit")

    def normalized_manifest(output_dir: Path) -> dict:
        payload = json.loads((output_dir / "manifest.json").read_text())
        payload["outputs"] = [Path(path).name for path in payload["outputs"]]
        return payload

    clean_manifest_a["outputs"] = [
        Path(path).name for path in clean_manifest_a["outputs"]
    ]
    assert clean_manifest_a == normalized_manifest(dir_b)
    for chunk_name in ["chunk0.parquet", "chunk1.parquet"]:
        meta_a = json.loads((dir_a / f"{chunk_name}.json").read_text())
        meta_b = json.loads((dir_b / f"{chunk_name}.json").read_text())
        assert meta_a["settings_hash"] == meta_b["settings_hash"]
        assert meta_a["task_count_chunk"] == meta_b["task_count_chunk"]
        assert meta_a["finite_z"] == meta_b["finite_z"]
        assert meta_a["dedup_enabled"] == meta_b["dedup_enabled"]
        assert meta_a["unique_signatures"] == meta_b["unique_signatures"]
        assert meta_a["expanded_rows"] == meta_b["expanded_rows"]
        assert meta_a["output_hash_sha256"] == meta_b["output_hash_sha256"]
        assert _MODULE._file_sha256(dir_a / chunk_name) == _MODULE._file_sha256(
            dir_b / chunk_name
        )
        pd.testing.assert_frame_equal(
            _sort_solver_null_rows(pd.read_parquet(dir_a / chunk_name)),
            _sort_solver_null_rows(pd.read_parquet(dir_b / chunk_name)),
        )


def test_cached_solver_design_reuses_identical_phenotype_design():
    prep = {
        "phenotype": np.array([0.0, 1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(4),
        "busco": np.array([0.9, 0.8, 0.95, 0.85]),
        "covariates": None,
        "pc_covariates": None,
        "n_eff": 4.0,
    }
    _MODULE._SOLVER_DESIGN_CACHE.clear()
    first = _MODULE._cached_solver_design(
        prep=prep,
        phenotype=prep["phenotype"],
        neff_threshold=15.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    second = _MODULE._cached_solver_design(
        prep=prep,
        phenotype=prep["phenotype"].copy(),
        neff_threshold=15.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    assert len(_MODULE._SOLVER_DESIGN_CACHE) == 1
    assert first[0] is second[0]
    assert first[1] is second[1]
    assert first[2] is second[2]


def test_solver_result_for_mode_forwards_exact_solver_options(monkeypatch):
    captured = {}

    def fake_solve_glmm_robust(_x, _y, _P, **kwargs):
        captured.update(kwargs)
        return {"z_beta": 1.0, "method": "fake"}

    monkeypatch.setattr(_MODULE, "solve_glmm_robust", fake_solve_glmm_robust)
    prep = {
        "species_list": ["A", "B", "C", "D"],
        "phenotype": np.array([1.0, 0.0, 1.0, 0.0]),
        "phylo_cov": np.eye(4),
        "busco": None,
        "covariates": None,
        "pc_covariates": None,
    }

    _solver_result_for_mode(
        prep=prep,
        phenotype=np.array([1.0, 0.0, 1.0, 0.0]),
        response=np.array([0.0, 1.0, 0.0, 1.0]),
        family="bernoulli",
        ridge_lambda=0.2,
        neff_threshold=12.0,
        rho_blend=0.0,
        pad_length=4,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
        solver_backend="exact_pql",
        max_pql_dim=88,
        pql_iterations=2,
        solver_maxiter=111,
        firth_policy="auto",
        firth_max_iter=19,
        firth_tol=3e-4,
    )

    opts = captured["options"]
    assert captured["solver_backend"] == "exact_pql"
    assert opts.max_pql_dim == 88
    assert opts.pql_iterations == 2
    assert opts.maxiter == 111
    assert opts.firth_policy == "auto"
    assert opts.firth_max_iter == 19
    assert opts.firth_tol == 3e-4


def test_solver_null_chunk_helpers_partition_tasks():
    assert _MODULE._solver_null_chunk_task_count(10, 3, 0) == 4
    assert _MODULE._solver_null_chunk_task_count(10, 3, 1) == 3
    assert _MODULE._solver_null_chunk_task_count(10, 3, 2) == 3
    assert _MODULE._solver_null_chunk_task_count(2, 4, 3) == 0

    assigned = {
        chunk: [
            task
            for task in range(10)
            if _MODULE._task_belongs_to_solver_null_chunk(task, 3, chunk)
        ]
        for chunk in range(3)
    }
    assert assigned == {0: [0, 3, 6, 9], 1: [1, 4, 7], 2: [2, 5, 8]}

    with pytest.raises(ValueError, match="solver-null-chunk-index"):
        _MODULE._solver_null_chunk_task_count(10, 3, 3)


def test_solver_null_chunk_index_parser_and_packed_output_paths(tmp_path: Path):
    assert (
        _MODULE._parse_solver_null_chunk_indices
        is package_parse_solver_null_chunk_indices
    )
    assert (
        _MODULE._resolve_solver_null_chunk_indices
        is package_resolve_solver_null_chunk_indices
    )
    assert _MODULE._solver_null_output_path is package_solver_null_output_path

    assert _MODULE._parse_solver_null_chunk_indices("0,1,5-7,1") == [
        0,
        1,
        5,
        6,
        7,
    ]
    for spec in ["", "1-", "-1", "3-2", "a", "0,,1"]:
        with pytest.raises(ValueError, match="solver-null-chunk-indices"):
            _MODULE._parse_solver_null_chunk_indices(spec)

    args = Namespace(
        solver_null_n_chunks=10,
        solver_null_chunk_index=2,
        solver_null_chunk_indices=None,
        solver_null_output_dir=None,
        solver_null_output=None,
        out_prefix=str(tmp_path / "cal"),
    )
    assert _MODULE._resolve_solver_null_chunk_indices(args) == [2]
    args.solver_null_chunk_indices = "0,3-4"
    assert _MODULE._resolve_solver_null_chunk_indices(args) == [0, 3, 4]
    args.solver_null_chunk_indices = "10"
    with pytest.raises(ValueError, match="solver-null-chunk-index"):
        _MODULE._resolve_solver_null_chunk_indices(args)

    args.solver_null_output_dir = str(tmp_path / "chunks")
    args.solver_null_output = None
    assert (
        _MODULE._solver_null_output_path(args, 5)
        == tmp_path / "chunks" / "chunk5.parquet"
    )


def test_solver_null_shard_io_helpers_write_rows_and_metadata(tmp_path: Path):
    assert _MODULE._SOLVER_NULL_COLUMNS is PACKAGE_SOLVER_NULL_COLUMNS
    assert (
        _MODULE._package_write_solver_null_fit_chunk
        is package_write_solver_null_fit_chunk
    )
    assert _MODULE._write_solver_null_rows is package_write_solver_null_rows
    assert (
        _MODULE._write_solver_null_fit_metadata
        is package_write_solver_null_fit_metadata
    )
    assert _MODULE._solver_null_fit_metadata is package_solver_null_fit_metadata
    assert _MODULE._optional_array_sha256 is package_optional_array_sha256
    assert (
        _MODULE._solver_null_response_signature
        is package_solver_null_response_signature
    )

    args = Namespace(solver_null_output=None, out_prefix=str(tmp_path / "cal"))
    assert (
        _MODULE._solver_null_output_path(args, 2)
        == tmp_path / "cal_null_chunk2.parquet"
    )

    explicit = Namespace(
        solver_null_output=str(tmp_path / "custom.csv"), out_prefix="x"
    )
    assert _MODULE._solver_null_output_path(explicit, 0) == tmp_path / "custom.csv"

    rows = [
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "orthogroup_id": "OG1",
            "perm_index": 0,
            "task_index": 1,
            "z": 1.2,
            "settings_hash": "hash1",
        }
    ]
    out_csv = tmp_path / "nested" / "nulls.csv"
    out_df = _MODULE._write_solver_null_rows(rows, out_csv)

    assert out_df.columns.tolist() == _MODULE._SOLVER_NULL_COLUMNS
    assert pd.read_csv(out_csv)["z"].tolist() == [1.2]

    metadata = _MODULE._solver_null_fit_metadata(
        state={"settings_hash": "hash1", "settings_payload": {"x": 1}},
        total_task_count=10,
        selected_task_count=4,
        finite_z=1,
        finite_by_mode=Counter({"presence_absence": 1}),
        nonfinite_by_mode=Counter({"copy_number": 2}),
        error_by_mode=Counter({"copy_number": 1}),
        selected_by_mode=Counter({"presence_absence": 4}),
        selected_by_bin=Counter({"presence_absence:global": 4}),
    )
    meta_path = _MODULE._write_solver_null_fit_metadata(out_csv, metadata)
    loaded_meta = json.loads(meta_path.read_text())

    assert loaded_meta["settings_hash"] == "hash1"
    assert loaded_meta["task_count_total"] == 10
    assert loaded_meta["finite_by_mode"] == {"presence_absence": 1}


def test_solver_null_atomic_write_does_not_publish_failed_partial(
    tmp_path: Path, monkeypatch
):
    out_csv = tmp_path / "nulls.csv"
    original_to_csv = pd.DataFrame.to_csv

    def fail_to_csv(self, path, *args, **kwargs):
        original_to_csv(self, path, *args, **kwargs)
        raise RuntimeError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_to_csv)
    with pytest.raises(RuntimeError, match="synthetic write failure"):
        _MODULE._write_solver_null_rows(
            [{"mode": "presence_absence", "bin_id": "global", "z": 1.0}],
            out_csv,
            atomic=True,
        )

    assert not out_csv.exists()
    assert list(tmp_path.glob(".nulls.csv.*.tmp")) == []


def test_solver_null_resume_validates_metadata_and_settings_hash(tmp_path: Path):
    assert _MODULE._file_sha256 is package_file_sha256
    assert _MODULE._write_json_atomic is package_write_json_atomic
    assert (
        _MODULE._validate_completed_solver_null_chunk
        is package_validate_completed_solver_null_chunk
    )

    output = tmp_path / "chunk0.csv"
    state = {"settings_hash": "hash1", "settings_payload": {"x": 1}}
    rows = [
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "orthogroup_id": "OG1",
            "perm_index": 0,
            "task_index": 0,
            "z": 0.5,
            "settings_hash": "hash1",
            "signature_id": "sig1",
            "signature_member_count": 1,
        }
    ]
    _MODULE._write_solver_null_rows(rows, output, atomic=True)
    metadata = _MODULE._solver_null_fit_metadata(
        state=state,
        total_task_count=1,
        selected_task_count=1,
        finite_z=1,
        finite_by_mode=Counter({"presence_absence": 1}),
        nonfinite_by_mode=Counter(),
        error_by_mode=Counter(),
        selected_by_mode=Counter({"presence_absence": 1}),
        selected_by_bin=Counter({"presence_absence:global": 1}),
        chunk_index=0,
        n_chunks=1,
        output_hash=_MODULE._file_sha256(output),
    )
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)

    assert _MODULE._validate_completed_solver_null_chunk(
        output=output, state=state, n_chunks=1, chunk_index=0
    )

    meta_path = output.with_suffix(output.suffix + ".json")
    meta_path.unlink()
    assert not _MODULE._validate_completed_solver_null_chunk(
        output=output, state=state, n_chunks=1, chunk_index=0
    )

    meta_path.write_text("{not-json")
    with pytest.raises(ValueError, match="Invalid solver-null metadata JSON"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )

    metadata["settings_hash"] = "hash1"
    metadata["output_hash_sha256"] = "wrong"
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)
    with pytest.raises(ValueError, match="output hash mismatch"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )

    metadata["output_hash_sha256"] = None
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)
    pd.DataFrame({"mode": ["presence_absence"], "settings_hash": ["hash1"]}).to_csv(
        output, index=False
    )
    with pytest.raises(ValueError, match="required columns"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )

    _MODULE._write_solver_null_rows(rows, output, atomic=True)
    metadata["settings_hash"] = "stale"
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)
    with pytest.raises(ValueError, match="settings hash"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )


def test_solver_null_dedup_enabled_disabled_expanded_outputs_match(
    tmp_path: Path, monkeypatch
):
    prep = {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
        "covariates": None,
        "pc_covariates": None,
        "busco": None,
    }
    common_args = dict(
        resume=False,
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=1.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    args = Namespace(**common_args, solver_null_dedup=True)
    state = {
        "settings_hash": "hash1",
        "settings_payload": {"x": 1},
        "resolved_binning": "global",
        "selected_ogs": ["OG1", "OG2", "OG3"],
        "predictor_map": {
            "OG1": (np.array([1.0, 0.0, 1.0]), np.array([2.0, 0.0, 2.0])),
            "OG2": (np.array([1.0, 0.0, 1.0]), np.array([2.0, 0.0, 2.0])),
            "OG3": (
                np.array([1.0, 0.0, 1.000001]),
                np.array([2.0, 0.0, 2.000001]),
            ),
        },
        "null_phenotypes": np.array([[1.0, 0.0, 1.0]]),
        "null_response_permutation_indices": None,
        "pad_length": 3,
        "args": args,
    }
    calls = []

    def fake_solve(_prep, _args, _state, response, family, _null_pheno):
        calls.append((tuple(np.asarray(response, float)), family))
        return float(np.sum(np.asarray(response, float))) + (
            0.5 if family == "poisson" else 0.0
        )

    monkeypatch.setattr(_MODULE, "_solve_z_for_fit", fake_solve)
    output = tmp_path / "dedup_enabled.csv"
    _MODULE._write_solver_null_fit_chunk(
        prep=prep,
        args=args,
        state=state,
        total_task_count=6,
        n_chunks=1,
        chunk_index=0,
        output=output,
    )

    out = pd.read_csv(output)
    assert len(calls) == 4
    assert len(out) == 6

    dedup_meta = json.loads(output.with_suffix(output.suffix + ".json").read_text())
    assert dedup_meta["dedup_enabled"] is True
    assert dedup_meta["unique_signatures"] == 4
    assert dedup_meta["expanded_rows"] == 6
    assert dedup_meta["dedup_ratio"] == pytest.approx(4 / 6)

    by_signature = out.groupby("signature_id").agg(
        member_count=("signature_member_count", "first"),
        n_rows=("orthogroup_id", "size"),
        n_orthogroups=("orthogroup_id", "nunique"),
    )
    assert sorted(by_signature["member_count"].tolist()) == [1, 1, 2, 2]
    assert sorted(by_signature["n_rows"].tolist()) == [1, 1, 2, 2]
    assert sorted(by_signature["n_orthogroups"].tolist()) == [1, 1, 2, 2]

    calls.clear()
    no_dedup_args = Namespace(**common_args, solver_null_dedup=False)
    no_dedup_output = tmp_path / "dedup_disabled.csv"
    _MODULE._write_solver_null_fit_chunk(
        prep=prep,
        args=no_dedup_args,
        state={**state, "args": no_dedup_args},
        total_task_count=6,
        n_chunks=1,
        chunk_index=0,
        output=no_dedup_output,
    )
    no_dedup_out = pd.read_csv(no_dedup_output)
    assert len(calls) == 6
    no_dedup_meta = json.loads(
        no_dedup_output.with_suffix(no_dedup_output.suffix + ".json").read_text()
    )
    assert no_dedup_meta["dedup_enabled"] is False
    assert no_dedup_meta["unique_signatures"] == 6
    assert no_dedup_meta["expanded_rows"] == 6
    pd.testing.assert_frame_equal(
        _sort_solver_null_rows(
            out.drop(columns=["signature_id", "signature_member_count"])
        ),
        _sort_solver_null_rows(
            no_dedup_out.drop(columns=["signature_id", "signature_member_count"])
        ),
        check_dtype=False,
    )

    near_task = {
        "mode": "presence_absence",
        "bin_id": "global",
        "response": np.array([1.0, 0.0, 1.000001]),
        "family": "bernoulli",
        "null_pheno": np.array([1.0, 0.0, 1.0]),
    }
    base_task = {
        **near_task,
        "response": np.array([1.0, 0.0, 1.0]),
    }
    assert _MODULE._solver_null_response_signature(
        prep=prep, args=args, state=state, task=base_task
    ) != _MODULE._solver_null_response_signature(
        prep=prep, args=args, state=state, task=near_task
    )


def test_load_solver_null_pools_validates_shards(tmp_path: Path):
    valid = tmp_path / "valid.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence", "presence_absence", "copy_number"],
            "bin_id": ["global", "global", "b1"],
            "z": [1.0, np.nan, -2.0],
            "settings_hash": ["abc", "abc", "abc"],
        }
    ).to_csv(valid, index=False)

    pools = _MODULE._load_solver_null_pools([valid], {"abc", "legacy"})

    assert pools["presence_absence"]["global"] == [1.0]
    assert pools["copy_number"]["b1"] == [-2.0]

    missing = tmp_path / "missing.csv"
    pd.DataFrame({"mode": ["presence_absence"], "settings_hash": ["abc"]}).to_csv(
        missing, index=False
    )
    with pytest.raises(ValueError, match="required columns"):
        _MODULE._load_solver_null_pools([missing], "abc")

    mixed_valid = tmp_path / "mixed_valid.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence", "copy_number"],
            "bin_id": ["global", "b1"],
            "z": [0.25, -0.25],
            "settings_hash": ["abc", "legacy"],
        }
    ).to_csv(mixed_valid, index=False)
    pools = _MODULE._load_solver_null_pools([mixed_valid], ["abc", "legacy"])
    assert pools["presence_absence"]["global"] == [0.25]
    assert pools["copy_number"]["b1"] == [-0.25]

    compatible = tmp_path / "compatible.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence"],
            "bin_id": ["global"],
            "z": [1.5],
            "settings_hash": ["adaptive-stage"],
            "compatibility_hash": ["compat"],
        }
    ).to_csv(compatible, index=False)
    pools = _MODULE._load_solver_null_pools(
        [compatible], "pilot-stage", expected_compatibility_hash="compat"
    )
    assert pools["presence_absence"]["global"] == [1.5]

    mismatch = tmp_path / "mismatch.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence"],
            "bin_id": ["global"],
            "z": [1.0],
            "settings_hash": ["wrong"],
        }
    ).to_csv(mismatch, index=False)
    with pytest.raises(ValueError, match="settings hash mismatch"):
        _MODULE._load_solver_null_pools([mismatch], "abc")

    with pytest.raises(ValueError, match="solver-null-input is required"):
        _MODULE._load_solver_null_pools([], "abc")


def test_solver_pool_apply_helpers_global_payload_and_columns():
    assert _MODULE._init_solver_calibration_columns is package_init_solver_calibration_columns
    assert _MODULE._mark_not_testable_calibration is package_mark_not_testable_calibration
    assert _MODULE._solver_pool_payload_common is package_solver_pool_payload_common
    assert _MODULE._calibrate_binned_solver_rows is package_calibrate_binned_solver_rows
    assert _MODULE._binned_solver_pool_payload is package_binned_solver_pool_payload
    assert _MODULE._package_apply_solver_pools_to_df is package_apply_solver_pools_to_df

    df = pd.DataFrame({"orthogroup_id": ["OG1"], "test_mode": ["presence_absence"]})
    state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG1", "OG2"],
    }
    initialized = _MODULE._init_solver_calibration_columns(df, state)

    assert initialized["calibration_null_scheme"].tolist() == ["liability"]
    assert initialized["calibration_null_binning"].tolist() == ["global"]
    assert initialized["calibration_null_pool_size"].tolist() == [0]

    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="phylo_matched",
        solver_null_perms=5,
    )
    obs_z = np.array([0.2, 1.0], dtype=float)
    p_cal, payload, lambda_raw, lambda_cal = _MODULE._calibrate_global_solver_pool(
        obs_z,
        np.array([-1.0, 0.0, 1.0], dtype=float),
        args=args,
        state=state,
        mode_name="presence_absence",
    )

    assert np.all(np.isfinite(p_cal))
    assert payload["solver_null_ogs"] == 2
    assert payload["solver_null_scheme_resolved"] == "liability"
    assert payload["solver_null_perms"] == 5
    np.testing.assert_allclose(payload["lambda_gc"], lambda_raw, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        payload["lambda_gc_calibrated"], lambda_cal, rtol=0, atol=1e-12
    )


def test_binned_solver_pool_helpers_handle_bin_pool_fallback_and_unavailable():
    sub = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "z_score": [0.2, 1.0, 2.0],
        }
    )
    mode_meta = {
        "presence_absence": {
            "OG1": {"bin": "b1"},
            "OG2": {"bin": "b2"},
        }
    }
    bin_pools = {"presence_absence": {"b1": [0.0, 0.5], "b2": [1.5]}}

    (
        p_cal,
        row_bins,
        row_pool_sizes,
        fallback_count,
        unavailable_count,
        global_pool,
    ) = _MODULE._calibrate_binned_solver_rows(
        sub,
        mode_name="presence_absence",
        mode_meta=mode_meta,
        bin_pools=bin_pools,
        min_pool=2,
    )

    assert row_bins == [
        "presence_absence:b1",
        "presence_absence:b2:global_fallback",
        "unavailable",
    ]
    assert row_pool_sizes == [2, 3, 0]
    assert fallback_count == 1
    assert unavailable_count == 1
    assert global_pool.tolist() == [0.0, 0.5, 1.5]
    assert np.isfinite(p_cal[0])
    assert np.isfinite(p_cal[1])
    assert np.isnan(p_cal[2])

    args = Namespace(
        solver_null_scheme="phylo_matched",
        solver_null_perms=4,
        solver_reps_per_bin=2,
        solver_representative_min_raw_p=0.25,
    )
    state = {"resolved_scheme": "liability", "resolved_binning": "matched"}
    payload = _MODULE._binned_solver_pool_payload(
        args=args,
        state=state,
        mode_name="presence_absence",
        selected_by_mode={"presence_absence": {"b1": ["OG1"], "b2": ["OG2"]}},
        bin_payload={"presence_absence": {"edges": [0.0, 1.0]}},
        bin_pools=bin_pools,
        global_pool=global_pool,
        fallback_count=fallback_count,
        unavailable_count=unavailable_count,
        lambda_gc=1.5,
        lambda_gc_cal=0.9,
    )

    assert payload["mode"] == "solver_permutation_binned_empirical"
    assert payload["solver_null_ogs"] == 2
    assert payload["global_fallback_rows"] == 1
    assert payload["unavailable_rows"] == 1
    assert payload["bins"]["b1"]["representative_ogs"] == ["OG1"]
    assert payload["bins"]["b2"]["null_pool_size"] == 1
    assert payload["lambda_gc_calibrated"] == 0.9


def test_apply_solver_pools_to_df_global_and_matched_paths():
    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="phylo_matched",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
    )
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [0.2, 1.0],
        }
    )
    global_state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG1"],
        "lam_hat": 0.4,
    }

    out, payload, raw, cal, lam = _MODULE._apply_solver_pools_to_df(
        df,
        args,
        global_state,
        {"presence_absence": {"global": [0.0, 0.5, 1.5]}},
    )

    assert out["calibration_bin"].tolist() == ["global", "global"]
    assert out["calibration_null_pool_size"].tolist() == [3, 3]
    assert payload["presence_absence"]["solver_null_ogs"] == 1
    assert set(raw) == {"presence_absence"}
    assert set(cal) == {"presence_absence"}
    assert lam == 0.4

    matched_state = {
        "resolved_scheme": "liability",
        "resolved_binning": "matched",
        "lam_hat": 0.7,
        "mode_meta": {
            "presence_absence": {
                "OG1": {"bin": "b1"},
                "OG2": {"bin": "b2"},
            }
        },
        "bin_payload": {"presence_absence": {"edges": [0.0, 1.0]}},
        "selected_by_mode": {"presence_absence": {"b1": ["OG1"]}},
    }
    out, payload, _raw, _cal, lam = _MODULE._apply_solver_pools_to_df(
        df,
        args,
        matched_state,
        {"presence_absence": {"b1": [0.0, 0.5], "b2": [1.5]}},
    )

    assert out["calibration_bin"].tolist() == [
        "presence_absence:b1",
        "presence_absence:b2",
    ]
    assert payload["presence_absence"]["solver_null_binning"] == "matched"
    assert lam == 0.7


def test_apply_solver_pools_to_df_neutralizes_not_testable_rows():
    assert _MODULE._result_testable_mask is package_result_testable_mask
    assert _MODULE._standardize_v1_result_columns is package_standardize_v1_result_columns
    assert _MODULE._safe_numeric_series is package_safe_numeric_series
    assert _MODULE._effect_direction_series is package_effect_direction_series
    assert (
        _MODULE._calibration_result_provenance_fields
        is package_calibration_result_provenance_fields
    )
    assert _MODULE._calibration_status_series is package_calibration_status_series
    assert _MODULE._ensure_v1_identity_columns is package_ensure_v1_identity_columns
    assert (
        _MODULE._ensure_v1_trait_and_null_counts
        is package_ensure_v1_trait_and_null_counts
    )
    assert (
        _MODULE._ensure_v1_calibration_columns
        is package_ensure_v1_calibration_columns
    )
    assert (
        _MODULE._ensure_v1_solver_status_columns
        is package_ensure_v1_solver_status_columns
    )
    assert _MODULE._ensure_v1_firth_columns is package_ensure_v1_firth_columns
    assert _MODULE._ensure_v1_score_columns is package_ensure_v1_score_columns
    assert _MODULE._rank_by_mode is package_rank_by_mode
    assert _MODULE._ensure_v1_rank_columns is package_ensure_v1_rank_columns
    assert _MODULE._optional_numeric_array_hash is package_optional_numeric_array_hash
    assert _MODULE._path_hash_payload is package_path_hash_payload
    assert _MODULE._orthoglmm_version is package_orthoglmm_version

    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="phylo_matched",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
        calibration_backend="solver_permutation",
        top_n=10,
    )
    prep = {"phenotype": np.array([0.0, 1.0])}
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG_const", "OG_hit", "OG_mid"],
            "test_mode": ["presence_absence"] * 3,
            "z_score": [0.0, 2.0, 0.5],
            "wald_p": [1.0, 0.01, 0.4],
            "testable": [False, True, True],
            "solver_failed": [False, False, False],
        }
    )
    state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG_hit"],
        "lam_hat": 0.4,
    }

    out, payload, raw, cal, lam = _MODULE._apply_solver_pools_to_df(
        df,
        args,
        state,
        {"presence_absence": {"global": [-2.0, 0.0, 2.0]}},
    )
    diagnosed = _MODULE._add_calibration_diagnostics(out, payload, raw, cal)
    diagnosed["fdr"] = _MODULE.bh_fdr_testable_neutral(
        diagnosed["p_val_calibrated"].to_numpy(),
        _MODULE._result_testable_mask(diagnosed).to_numpy(),
    )
    final = _MODULE._standardize_v1_result_columns(diagnosed, args=args, prep=prep)
    top = rank_top_candidates(final, args.top_n)

    const = final.loc[final["orthogroup_id"].eq("OG_const")].iloc[0]
    assert const["p_val_calibrated"] == 1.0
    assert const["empirical_p"] == 1.0
    assert const["fdr"] == 1.0
    assert const["empirical_q"] == 1.0
    assert const["calibration_status"] == "not_testable"
    assert const["calibration_failed"] == False
    assert const["solver_failed"] == False
    assert payload["presence_absence"]["not_testable_rows"] == 1
    assert "OG_const" not in set(top["orthogroup_id"])

    testable = final["orthogroup_id"].isin(["OG_hit", "OG_mid"])
    expected = bh_fdr(final.loc[testable, "p_val_calibrated"].to_numpy())
    np.testing.assert_allclose(final.loc[testable, "fdr"], expected, rtol=0, atol=1e-12)


def test_apply_solver_pools_to_df_hybrid_uses_mode_specific_binning():
    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="fixed_trait_clade",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
    )
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG1", "OG2"],
            "test_mode": [
                "presence_absence",
                "presence_absence",
                "copy_number",
                "copy_number",
            ],
            "z_score": [0.2, 1.0, 0.3, 1.2],
        }
    )
    state = {
        "resolved_scheme": "fixed_trait_clade",
        "resolved_binning": "hybrid",
        "lam_hat": 0.2,
        "mode_meta": {
            "presence_absence": {
                "OG1": {"bin": "p1"},
                "OG2": {"bin": "p2"},
            },
            "copy_number": {
                "OG1": {"bin": "c1"},
                "OG2": {"bin": "c2"},
            },
        },
        "bin_payload": {
            "presence_absence": {"edges": [0.0, 1.0]},
            "copy_number": {"edges": [0.0, 1.0]},
        },
        "selected_by_mode": {
            "presence_absence": {"p1": ["OG1"], "p2": ["OG2"]},
            "copy_number": {"c1": ["OG1"], "c2": ["OG2"]},
        },
    }
    pools = {
        "presence_absence": {"p1": [0.0, 0.5], "p2": [1.5]},
        "copy_number": {"c1": [0.0, 0.4], "c2": [0.8]},
    }

    out, payload, raw, cal, lam = _MODULE._apply_solver_pools_to_df(
        df, args, state, pools
    )

    assert out["calibration_bin"].tolist() == [
        "presence_absence:p1",
        "presence_absence:p2",
        "copy_number:global",
        "copy_number:global",
    ]
    assert out["calibration_null_pool_size"].tolist() == [2, 1, 3, 3]
    assert payload["presence_absence"]["mode_null_binning"] == "matched"
    assert payload["copy_number"]["mode_null_binning"] == "global"
    assert payload["copy_number"]["source_bins"] == {"c1": 2, "c2": 1}
    assert payload["copy_number"]["solver_null_ogs"] == 2
    assert set(raw) == {"presence_absence", "copy_number"}
    assert set(cal) == {"presence_absence", "copy_number"}
    assert lam == 0.2


def _explicit_mid_p_from_abs(z_value: float, null_pool: list[float]) -> float:
    abs_z = abs(float(z_value))
    abs_pool = [abs(float(z)) for z in null_pool]
    greater = sum(z > abs_z for z in abs_pool)
    equal = sum(z == abs_z for z in abs_pool)
    return (1.0 + greater + 0.5 * equal) / (1.0 + len(abs_pool))


@given(
    z_presence_1=st.floats(-5, 5, allow_nan=False, allow_infinity=False),
    z_presence_2=st.floats(-5, 5, allow_nan=False, allow_infinity=False),
    z_copy_1=st.floats(-5, 5, allow_nan=False, allow_infinity=False),
    z_copy_2=st.floats(-5, 5, allow_nan=False, allow_infinity=False),
    presence_pool_1=st.lists(
        st.floats(-5, 5, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
    ),
    presence_pool_2=st.lists(
        st.floats(-5, 5, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
    ),
    copy_pool_1=st.lists(
        st.floats(-5, 5, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
    ),
    copy_pool_2=st.lists(
        st.floats(-5, 5, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
    ),
)
@settings(max_examples=60, deadline=None)
def test_hybrid_solver_pool_apply_matches_explicit_midp_formula(
    z_presence_1,
    z_presence_2,
    z_copy_1,
    z_copy_2,
    presence_pool_1,
    presence_pool_2,
    copy_pool_1,
    copy_pool_2,
):
    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="fixed_trait_clade",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
    )
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG1", "OG2"],
            "test_mode": [
                "presence_absence",
                "presence_absence",
                "copy_number",
                "copy_number",
            ],
            "z_score": [z_presence_1, z_presence_2, z_copy_1, z_copy_2],
        }
    )
    state = {
        "resolved_scheme": "fixed_trait_clade",
        "resolved_binning": "hybrid",
        "lam_hat": 0.2,
        "mode_meta": {
            "presence_absence": {
                "OG1": {"bin": "p1"},
                "OG2": {"bin": "p2"},
            },
            "copy_number": {
                "OG1": {"bin": "c1"},
                "OG2": {"bin": "c2"},
            },
        },
        "bin_payload": {"presence_absence": {}, "copy_number": {}},
        "selected_by_mode": {
            "presence_absence": {"p1": ["OG1"], "p2": ["OG2"]},
            "copy_number": {"c1": ["OG1"], "c2": ["OG2"]},
        },
    }
    pools = {
        "presence_absence": {"p1": presence_pool_1, "p2": presence_pool_2},
        "copy_number": {"c1": copy_pool_1, "c2": copy_pool_2},
    }

    out, payload, _raw, _cal, _lam = _MODULE._apply_solver_pools_to_df(
        df, args, state, pools
    )

    expected = [
        _explicit_mid_p_from_abs(z_presence_1, presence_pool_1),
        _explicit_mid_p_from_abs(z_presence_2, presence_pool_2),
        _explicit_mid_p_from_abs(z_copy_1, [*copy_pool_1, *copy_pool_2]),
        _explicit_mid_p_from_abs(z_copy_2, [*copy_pool_1, *copy_pool_2]),
    ]
    np.testing.assert_allclose(out["p_val_calibrated"].to_numpy(float), expected)
    assert out["calibration_bin"].tolist() == [
        "presence_absence:p1",
        "presence_absence:p2",
        "copy_number:global",
        "copy_number:global",
    ]
    assert out["calibration_null_pool_size"].tolist() == [
        len(presence_pool_1),
        len(presence_pool_2),
        len(copy_pool_1) + len(copy_pool_2),
        len(copy_pool_1) + len(copy_pool_2),
    ]
    assert payload["presence_absence"]["mode_null_binning"] == "matched"
    assert payload["copy_number"]["mode_null_binning"] == "global"


def test_solver_settings_payload_hash_inputs_global_and_matched():
    assert _MODULE._solver_settings_payload is package_solver_settings_payload
    assert (
        _MODULE._solver_compatibility_payload
        is package_solver_compatibility_payload
    )
    assert (
        _MODULE._selected_ogs_for_settings_hash
        is package_selected_ogs_for_settings_hash
    )

    predictor_map = {
        "OG1": (np.array([1.0, 0.0]), np.array([1.0, 0.0])),
        "OG2": (np.array([0.0, 1.0]), np.array([0.0, 2.0])),
    }
    args = Namespace(
        solver_null_scheme="phylo_matched",
        solver_null_binning="matched",
        solver_null_ogs=2,
        solver_null_perms=3,
        solver_presence_bins=4,
        solver_copy_bins=2,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.1,
        clade_blocks=2,
        seed=11,
        rho_blend=0.5,
        ridge_lambda=1e-4,
        neff_threshold=15.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    global_state = {
        "resolved_binning": "global",
        "pad_length": 2,
        "selected_ogs": ["OG1"],
    }
    matched_state = {
        "resolved_binning": "matched",
        "pad_length": 2,
        "selected_by_mode": {
            "presence_absence": {"p00": ["OG1"]},
            "copy_number": {"m00_z00": ["OG2"]},
        },
    }

    global_payload = _MODULE._solver_settings_payload(
        args=args,
        state=global_state,
        predictor_map=predictor_map,
        clade_blocks=[np.array([0, 1])],
        resolved_scheme="liability",
        resolved_binning="global",
    )
    matched_payload = _MODULE._solver_settings_payload(
        args=args,
        state=matched_state,
        predictor_map=predictor_map,
        clade_blocks=[np.array([0, 1])],
        resolved_scheme="liability",
        resolved_binning="matched",
    )

    assert _MODULE._selected_ogs_for_settings_hash(global_state) == ["OG1"]
    assert _MODULE._selected_ogs_for_settings_hash(matched_state) == ["OG1", "OG2"]
    assert global_payload["selected_ogs"] == ["OG1"]
    assert global_payload["selected_by_mode"] is None
    assert matched_payload["selected_ogs"] is None
    assert matched_payload["selected_by_mode"] == matched_state["selected_by_mode"]
    assert global_payload["clade_blocks"] == [[0, 1]]
    assert (
        global_payload["selected_predictor_fingerprint"]
        != matched_payload["selected_predictor_fingerprint"]
    )


def test_solver_apply_expected_hashes_accepts_legacy_matched_for_hybrid():
    assert _MODULE._solver_apply_expected_hashes is package_solver_apply_expected_hashes
    assert (
        _MODULE._solver_apply_expected_compatibility_hashes
        is package_solver_apply_expected_compatibility_hashes
    )

    predictor_map = {
        "OG1": (np.array([1.0, 0.0]), np.array([1.0, 0.0])),
        "OG2": (np.array([0.0, 1.0]), np.array([0.0, 2.0])),
    }
    args = Namespace(
        solver_null_scheme="fixed_trait_clade",
        solver_null_binning="hybrid",
        solver_null_ogs=2,
        solver_null_perms=3,
        solver_presence_bins=4,
        solver_copy_bins=2,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.1,
        clade_blocks=2,
        seed=11,
        rho_blend=0.5,
        ridge_lambda=1e-4,
        neff_threshold=15.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    state = {
        "resolved_scheme": "fixed_trait_clade",
        "resolved_binning": "hybrid",
        "pad_length": 2,
        "predictor_map": predictor_map,
        "clade_blocks": [np.array([0, 1])],
        "selected_by_mode": {
            "presence_absence": {"p00": ["OG1"]},
            "copy_number": {"m00_z00": ["OG2"]},
        },
    }
    state["settings_payload"] = _MODULE._solver_settings_payload(
        args=args,
        state=state,
        predictor_map=predictor_map,
        clade_blocks=state["clade_blocks"],
        resolved_scheme="fixed_trait_clade",
        resolved_binning="hybrid",
    )
    state["settings_hash"] = _MODULE.hash_jsonable(state["settings_payload"])

    matched_args = Namespace(**vars(args))
    matched_args.solver_null_binning = "matched"
    matched_state = dict(state)
    matched_state["resolved_binning"] = "matched"
    matched_hash = _MODULE.hash_jsonable(
        _MODULE._solver_settings_payload(
            args=matched_args,
            state=matched_state,
            predictor_map=predictor_map,
            clade_blocks=state["clade_blocks"],
            resolved_scheme="fixed_trait_clade",
            resolved_binning="matched",
        )
    )

    hashes = _MODULE._solver_apply_expected_hashes(args, state)

    assert str(state["settings_hash"]) in hashes
    assert str(matched_hash) in hashes
    assert len(hashes) == 2


def test_solver_apply_expected_hashes_add_pval_fields_accepts_legacy_hashes():
    assert _MODULE._solver_apply_expected_hashes is package_solver_apply_expected_hashes

    predictor_map = {
        "OG1": (np.array([1.0, 0.0]), np.array([1.0, 0.0])),
        "OG2": (np.array([0.0, 1.0]), np.array([0.0, 2.0])),
    }
    args = Namespace(
        solver_null_scheme="fixed_trait_clade",
        solver_null_binning="hybrid",
        solver_null_ogs=2,
        solver_null_perms=3,
        solver_presence_bins=4,
        solver_copy_bins=2,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.1,
        add_pval_fields=True,
        pval_adds_batch_size=20000,
        clade_blocks=2,
        seed=11,
        rho_blend=0.5,
        ridge_lambda=1e-4,
        neff_threshold=15.0,
        solver_backend="auto",
        max_pql_dim=512,
        pql_iterations=3,
        solver_maxiter=1000,
        firth_policy="always",
        firth_max_iter=25,
        firth_tol=1e-5,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    state = {
        "resolved_scheme": "fixed_trait_clade",
        "resolved_binning": "hybrid",
        "pad_length": 2,
        "predictor_map": predictor_map,
        "clade_blocks": [np.array([0, 1])],
        "selected_by_mode": {
            "presence_absence": {"p00": ["OG1"]},
            "copy_number": {"m00_z00": ["OG2"]},
        },
    }
    state["settings_payload"] = _MODULE._solver_settings_payload(
        args=args,
        state=state,
        predictor_map=predictor_map,
        clade_blocks=state["clade_blocks"],
        resolved_scheme="fixed_trait_clade",
        resolved_binning="hybrid",
    )
    state["settings_hash"] = _MODULE.hash_jsonable(state["settings_payload"])

    hashes = _MODULE._solver_apply_expected_hashes(args, state)

    legacy_args = Namespace(**vars(args))
    legacy_args.add_pval_fields = False
    legacy_args.pval_adds_batch_size = None
    legacy_hash = _MODULE.hash_jsonable(
        _MODULE._solver_settings_payload(
            args=legacy_args,
            state=state,
            predictor_map=predictor_map,
            clade_blocks=state["clade_blocks"],
            resolved_scheme="fixed_trait_clade",
            resolved_binning="hybrid",
        )
    )
    assert str(state["settings_hash"]) in hashes
    assert str(legacy_hash) in hashes
    assert len(hashes) == 4


def test_solver_null_pool_plan_helpers_are_package_helpers(tmp_path: Path):
    assert (
        _MODULE._load_solver_null_pool_plan_payload
        is package_load_solver_null_pool_plan_payload
    )
    assert _MODULE._load_solver_null_pool_plan is package_load_solver_null_pool_plan
    assert _MODULE._pool_key_for_solver_task is package_pool_key_for_solver_task
    assert _MODULE._task_allowed_by_pool_plan is package_task_allowed_by_pool_plan
    assert _MODULE._mode_uses_global_solver_pool is package_mode_uses_global_solver_pool

    plan_path = tmp_path / "pool_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "null_seed_offset": 3,
                "pools": {
                    "presence_absence:p1": {"additional_perms": 2},
                    "copy_number:global": 4,
                    "copy_number:skip": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    assert _MODULE._load_solver_null_pool_plan_payload(plan_path)[
        "null_seed_offset"
    ] == 3
    assert _MODULE._load_solver_null_pool_plan(plan_path) == {
        "presence_absence:p1": 2,
        "copy_number:global": 4,
    }

    state = {
        "resolved_binning": "hybrid",
        "solver_null_pool_plan": {
            "presence_absence:p1": 1,
            "copy_number:global": 2,
        },
    }
    presence_task = {"mode": "presence_absence", "bin_id": "p1", "perm_index": 0}
    copy_task = {"mode": "copy_number", "bin_id": "c9", "perm_index": 1}
    assert _MODULE._pool_key_for_solver_task(state, presence_task) == (
        "presence_absence:p1"
    )
    assert _MODULE._pool_key_for_solver_task(state, copy_task) == (
        "copy_number:global"
    )
    assert _MODULE._task_allowed_by_pool_plan(state, presence_task) is True
    assert _MODULE._task_allowed_by_pool_plan(state, copy_task) is True
    copy_task["perm_index"] = 2
    assert _MODULE._task_allowed_by_pool_plan(state, copy_task) is False


def test_fixed_trait_clade_tasks_keep_phenotype_and_shuffle_response_within_blocks(
    tmp_path: Path,
):
    prep_path = tmp_path / "prep.npz"
    phenotype = np.array([1.0, 1.0, 0.0, 0.0], dtype=float)
    np.savez(
        prep_path,
        species_list=np.array(["A_a", "B_b", "C_c", "D_d"], dtype=str),
        phylo_cov=np.eye(4, dtype=float),
        phenotype=phenotype,
        busco=np.array([]),
        covariates=np.empty((4, 0)),
        bridge_weights=np.ones(4, dtype=float),
        pc_covariates=np.empty((4, 0)),
        n_eff=np.array([4.0], dtype=float),
    )
    gw = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1"],
            "test_mode": ["presence_absence", "copy_number"],
            "z_score": [0.2, 0.3],
            "wald_p": [0.8, 0.7],
        }
    )
    count_path = tmp_path / "counts.tsv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1"],
            "A_a": [1],
            "B_b": [0],
            "C_c": [2],
            "D_d": [3],
        }
    ).to_csv(count_path, sep="\t", index=False)
    species_tree = tmp_path / "species.nwk"
    species_tree.write_text("((A_a:1,B_b:1):1,(C_c:1,D_d:1):1);\n")

    args = _MODULE.build_parser().parse_args(
        [
            "--genome-wide",
            str(tmp_path / "unused.csv"),
            "--prep-npz",
            str(prep_path),
            "--calibration-backend",
            "solver_permutation",
            "--count-matrix",
            str(count_path),
            "--solver-null-scheme",
            "fixed_trait_clade",
            "--solver-null-ogs",
            "1",
            "--solver-null-perms",
            "4",
            "--species-tree",
            str(species_tree),
            "--clade-blocks",
            "2",
        ]
    )
    prep = _MODULE._load_prep_bundle(str(prep_path))
    state = _solver_state(gw, prep, args, include_nulls=True)
    tasks = _solver_null_tasks(state)

    assert state["resolved_scheme"] == "fixed_trait_clade"
    assert _solver_null_task_count(state) == len(tasks)
    assert len(tasks) == 8
    assert all(np.array_equal(task["null_pheno"], phenotype) for task in tasks)

    original_presence = np.array([1.0, 0.0, 1.0, 1.0], dtype=float)
    original_copy = np.array([1.0, 0.0, 2.0, 3.0], dtype=float)
    saw_changed_response = False
    for task in tasks:
        response = np.asarray(task["response"], dtype=float)
        original = (
            original_presence if task["mode"] == "presence_absence" else original_copy
        )
        np.testing.assert_array_equal(
            np.sort(response[[0, 1]]), np.sort(original[[0, 1]])
        )
        np.testing.assert_array_equal(
            np.sort(response[[2, 3]]), np.sort(original[[2, 3]])
        )
        saw_changed_response = saw_changed_response or not np.array_equal(
            response, original
        )
    assert saw_changed_response


def test_pooled_null_calibration_is_monotone_when_pool_is_large():
    obs_z = np.array([0.1, 0.5, 1.0, 2.0], dtype=float)
    null_z = np.array(
        [-1.5, -0.4, 0.2, 0.3, 0.8, 1.7, -2.1, 0.0, 0.6, -0.9], dtype=float
    )

    p_cal, payload = _calibrate_mode_from_pooled_null(obs_z, null_z, min_pool=4)

    assert payload["mode"] == "solver_permutation_pooled_isotonic"
    assert int(payload["null_pool_size"]) == len(null_z)
    assert np.all(np.isfinite(p_cal))
    assert np.all((p_cal > 0) & (p_cal <= 1))
    assert np.all(np.diff(p_cal[np.argsort(np.abs(obs_z))]) <= 1e-12)


def test_pooled_null_calibration_falls_back_to_empirical_when_pool_is_sparse():
    obs_z = np.array([0.1, 0.5, 1.0], dtype=float)
    null_z = np.array([-0.2, 0.3, 0.4], dtype=float)

    p_cal, payload = _calibrate_mode_from_pooled_null(obs_z, null_z, min_pool=10)

    assert payload["mode"] == "solver_permutation_pooled_empirical"
    assert payload["z"] == []
    assert payload["p"] == []
    assert np.all(np.isfinite(p_cal))


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0),
        min_size=1,
        max_size=200,
    )
)
def test_bh_fdr_matches_statsmodels_on_finite_inputs(pvals):
    p = np.array(pvals, dtype=float)
    out = bh_fdr(p)
    expected = multipletests(p, method="fdr_bh")[1]
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(
                allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0
            ),
            st.just(float("nan")),
        ),
        min_size=1,
        max_size=200,
    )
)
def test_bh_fdr_preserves_nan_mask_and_matches_statsmodels_on_finite_subset(pvals):
    p = np.array(pvals, dtype=float)
    out = bh_fdr(p)
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)

    assert np.array_equal(np.isnan(out), ~valid)
    if np.any(valid):
        expected = multipletests(p[valid], method="fdr_bh")[1]
        np.testing.assert_allclose(out[valid], expected, rtol=0, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(
    obs_vals=st.lists(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-10.0, max_value=10.0
        ),
        min_size=1,
        max_size=50,
    ),
    null_vals=st.lists(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-10.0, max_value=10.0
        ),
        min_size=1,
        max_size=50,
    ),
)
def test_pooled_null_empirical_fallback_matches_midp(obs_vals, null_vals):
    obs_z = np.array(obs_vals, dtype=float)
    null_z = np.array(null_vals, dtype=float)

    p_cal, payload = _calibrate_mode_from_pooled_null(
        obs_z, null_z, min_pool=len(null_z) + 1
    )
    expected = np.array([_mid_p_from_abs(z, null_z) for z in obs_z], dtype=float)

    assert payload["mode"] == "solver_permutation_pooled_empirical"
    np.testing.assert_allclose(p_cal, expected, rtol=0, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(
    obs_vals=st.lists(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-10.0, max_value=10.0
        ),
        min_size=3,
        max_size=60,
    ),
    null_vals=st.lists(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-10.0, max_value=10.0
        ),
        min_size=5,
        max_size=120,
    ),
    min_pool=st.integers(min_value=1, max_value=5),
)
def test_pooled_null_isotonic_path_is_bounded_and_monotone(
    obs_vals, null_vals, min_pool
):
    obs_z = np.array(obs_vals, dtype=float)
    null_z = np.array(null_vals, dtype=float)
    assume(np.unique(np.abs(obs_z)).size >= 2)
    assume(len(null_z) >= min_pool)

    p_cal, payload = _calibrate_mode_from_pooled_null(obs_z, null_z, min_pool=min_pool)

    assert payload["mode"] == "solver_permutation_pooled_isotonic"
    assert np.all(np.isfinite(p_cal))
    assert np.all((p_cal > 0.0) & (p_cal <= 1.0))

    order = np.argsort(np.abs(obs_z))
    assert np.all(np.diff(p_cal[order]) <= 1e-12)
