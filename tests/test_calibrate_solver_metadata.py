import pytest
from argparse import Namespace
import json

import numpy as np
import pandas as pd

from orthoglmm.calibrate_solver_metadata import (
    attach_solver_raw_p_metadata,
    build_solver_bin_metadata,
    edge_bin,
    feature_matrix_paths_for_args,
    mode_responses_for_predictor,
    presence_bin_id,
    quantile_edges,
    select_representatives_by_bin,
    select_solver_null_orthogroups,
    select_solver_null_orthogroups_from_meta,
)


def test_basic_bin_helpers_handle_edges_and_empty_values():
    assert presence_bin_id(0.0, 3) == "p00"
    assert presence_bin_id(1.0, 3) == "p02"
    assert quantile_edges([], 3) == [0.0, 1.0]
    assert edge_bin(5.0, [1.0]) == 0
    assert edge_bin(2.5, [0.0, 2.0, 4.0]) == 1


def test_mode_responses_for_predictor_supports_tuple_and_feature_metadata():
    tuple_modes = mode_responses_for_predictor(
        "OG1", (np.array([1, 0]), np.array([2, 0]))
    )
    assert set(tuple_modes) == {"presence_absence", "copy_number"}
    assert tuple_modes["presence_absence"][1] == "bernoulli"

    args = Namespace(
        _feature_metadata_by_id={
            "DUP:OG1:1": {"feature_type": "duplication_event"}
        }
    )
    dynamic_modes = mode_responses_for_predictor(
        "DUP:OG1:1", np.array([1, 0, 2]), args
    )
    assert set(dynamic_modes) == {"duplication_presence", "duplication_count"}


def test_build_solver_bin_metadata_assigns_presence_and_count_bins():
    mode_meta, bin_payload = build_solver_bin_metadata(
        {
            "OG1": (np.array([1, 0, 1]), np.array([0.0, 2.0, 4.0])),
            "OG2": (np.array([0, 0, 0]), np.array([1.0, 1.0, 1.0])),
        },
        {"OG1", "OG2"},
        presence_bins=2,
        copy_bins=2,
    )

    assert mode_meta["presence_absence"]["OG1"]["bin"] == "p01"
    assert mode_meta["presence_absence"]["OG2"]["valid_representative"] is False
    assert mode_meta["copy_number"]["OG1"]["valid_representative"] is True
    assert mode_meta["copy_number"]["OG2"]["valid_representative"] is False
    assert bin_payload["presence_absence"]["type"] == "fixed_prevalence"
    assert bin_payload["copy_number"]["type"] == "quantile_mean_count_x_zero_fraction"


def test_feature_matrix_paths_for_args_prefers_explicit_paths_over_solver_meta(tmp_path):
    solver_meta = tmp_path / "solver_meta.json"
    solver_meta.write_text(
        json.dumps(
            {"feature_matrix": "meta_features.tsv", "feature_metadata": "meta.tsv"}
        ),
        encoding="utf-8",
    )

    explicit = Namespace(
        feature_matrix="explicit_features.tsv",
        feature_metadata=None,
        solver_meta=str(solver_meta),
    )
    assert feature_matrix_paths_for_args(explicit) == (
        "explicit_features.tsv",
        "meta.tsv",
    )


def test_attach_raw_p_metadata_canonicalizes_modes_and_uses_minimum_p():
    mode_meta = {
        "presence_absence": {"OG1": {}},
        "copy_number": {"OG1": {}, "OG2": {}},
    }

    attach_solver_raw_p_metadata(
        mode_meta,
        pd.DataFrame(
            {
                "orthogroup_id": ["OG1", "OG1", "OG1", "OG2"],
                "test_mode": ["presence", "copy", "copy_number", "copynumber"],
                "wald_p": [0.2, 0.09, 0.05, np.nan],
            }
        ),
    )

    assert mode_meta["presence_absence"]["OG1"]["observed_raw_p"] == 0.2
    assert mode_meta["copy_number"]["OG1"]["observed_raw_p"] == 0.05
    assert np.isnan(mode_meta["copy_number"]["OG2"]["observed_raw_p"])


def test_select_representatives_prioritizes_neutral_then_fallback_by_raw_p():
    reps = select_representatives_by_bin(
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


def test_select_solver_null_orthogroups_from_meta_is_deterministic_and_stratified():
    meta = [
        {"og_id": "OG1", "n_present": 1, "prevalence": 0.1},
        {"og_id": "OG2", "n_present": 2, "prevalence": 0.2},
        {"og_id": "OG3", "n_present": 8, "prevalence": 0.8},
        {"og_id": "OG4", "n_present": 9, "prevalence": 0.9},
    ]

    first = select_solver_null_orthogroups_from_meta(meta, n_select=2, seed=42)
    second = select_solver_null_orthogroups_from_meta(meta, n_select=2, seed=42)

    assert first == second
    assert len(first) == 2
    assert set(first).issubset({item["og_id"] for item in meta})


def test_select_solver_null_orthogroups_builds_meta_from_predictors():
    selected = select_solver_null_orthogroups(
        {
            "OG1": (np.array([1, 0, 0]), np.array([1, 0, 0])),
            "OG2": (np.array([0, 0, 0]), np.array([0, 0, 0])),
            "OG3": (np.array([1, 1, 0]), np.array([2, 1, 0])),
        },
        {"OG1", "OG2", "OG3"},
        n_select=0,
        seed=11,
    )

    assert selected == ["OG1", "OG3"]


@pytest.mark.parametrize("contents", ["{broken", "[]"])
def test_calibration_paths_reject_invalid_solver_metadata(tmp_path, contents):
    from orthoglmm.calibrate_config import apply_auto_rho, validate_solver_permutation_args

    path = tmp_path / "solver_meta.json"
    args = Namespace(solver_meta=str(path), auto_rho=True, gene_tree_glob=None,
                     gene_tree_list=None, count_matrix=None, solver_null_perms=1)
    assert feature_matrix_paths_for_args(args) == (None, None)
    with pytest.raises(ValueError, match="requires --gene-tree"):
        validate_solver_permutation_args(args)
    path.write_text(contents)
    for check in (feature_matrix_paths_for_args, validate_solver_permutation_args,
                  lambda args: apply_auto_rho(args, {})):
        with pytest.raises(ValueError, match="solver_meta.json"):
            check(args)
    path.write_text('{"feature_matrix": "features.tsv"}')
    validate_solver_permutation_args(args)
    with pytest.raises(ValueError, match="solver_meta.json.*rho_blend"):
        apply_auto_rho(args, {})
