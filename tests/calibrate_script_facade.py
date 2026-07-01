# ruff: noqa: F401
import importlib.util
import json
import os
import subprocess
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orthoglmm.calibrate_cli import build_parser as package_build_parser
from orthoglmm.calibrate_io import (
    SOLVER_NULL_COLUMNS as PACKAGE_SOLVER_NULL_COLUMNS,
    file_sha256 as package_file_sha256,
    parse_solver_null_chunk_indices as package_parse_solver_null_chunk_indices,
    resolve_solver_null_chunk_indices as package_resolve_solver_null_chunk_indices,
    solver_null_output_path as package_solver_null_output_path,
    validate_completed_solver_null_chunk as package_validate_completed_solver_null_chunk,
    write_json_atomic as package_write_json_atomic,
    write_solver_null_fit_metadata as package_write_solver_null_fit_metadata,
    write_solver_null_rows as package_write_solver_null_rows,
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
from orthoglmm.calibrate_solver_apply import (
    apply_solver_pools_to_df as package_apply_solver_pools_to_df,
    binned_solver_pool_payload as package_binned_solver_pool_payload,
    calibrate_binned_solver_rows as package_calibrate_binned_solver_rows,
    init_solver_calibration_columns as package_init_solver_calibration_columns,
    mark_not_testable_calibration as package_mark_not_testable_calibration,
    solver_pool_payload_common as package_solver_pool_payload_common,
)
from orthoglmm.calibrate_solver_fit_chunk import (
    write_solver_null_fit_chunk as package_write_solver_null_fit_chunk,
)
from orthoglmm.calibrate_solver_fit_metadata import (
    optional_array_sha256 as package_optional_array_sha256,
    solver_null_fit_metadata as package_solver_null_fit_metadata,
    solver_null_response_signature as package_solver_null_response_signature,
)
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
_build_solver_bin_metadata = _MODULE._build_solver_bin_metadata
_select_representatives_by_bin = _MODULE._select_representatives_by_bin
_solver_result_for_mode = _MODULE._solver_result_for_mode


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
    gw_path = tmp_path / "genome.csv"
    pd.DataFrame(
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
    ).to_csv(gw_path, index=False)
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


def _write_tiny_parametric_calibration_inputs(tmp_path: Path) -> tuple[Path, Path]:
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
    gw_path = tmp_path / "genome.csv"
    pd.DataFrame(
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
    ).to_csv(gw_path, index=False)
    return prep_path, gw_path


def _tiny_solver_calibration_common_args(
    prep_path: Path,
    gw_path: Path,
    count_path: Path,
    *,
    solver_null_binning: str = "hybrid",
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
        solver_null_binning,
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


__all__ = [name for name in globals() if not name.startswith("__")]
