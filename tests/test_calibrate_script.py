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
