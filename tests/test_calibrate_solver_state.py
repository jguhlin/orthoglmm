from __future__ import annotations

from argparse import Namespace

import numpy as np
import pandas as pd

from orthoglmm.calibrate_solver_state import build_solver_state


def _args(**overrides):
    values = {
        "add_pval_fields": False,
        "bridge_r2_disable": 0.9,
        "bridge_scale": 1.0,
        "clade_blocks": 0,
        "count_matrix": None,
        "feature_matrix": None,
        "firth_max_iter": 25,
        "firth_policy": "always",
        "firth_tol": 1e-5,
        "matrix_cache": None,
        "max_pql_dim": 512,
        "neff_threshold": 10.0,
        "pad_length": 0,
        "pql_iterations": 3,
        "rho_blend": 0.2,
        "ridge_lambda": 0.1,
        "seed": 7,
        "solver_backend": "auto",
        "solver_copy_bins": 2,
        "solver_maxiter": 1000,
        "solver_null_binning": "global",
        "solver_null_ogs": 0,
        "solver_null_perms": 3,
        "solver_null_pool_plan": None,
        "solver_null_scheme": "iid",
        "solver_presence_bins": 3,
        "solver_representative_min_raw_p": 0.0,
        "solver_reps_per_bin": 2,
        "species_tree": None,
    }
    values.update(overrides)
    return Namespace(**values)


def _prep():
    return {
        "species_list": ["A", "B", "C"],
        "phenotype": np.array([0.0, 1.0, 2.0]),
        "phylo_cov": np.eye(3),
    }


def _predictors():
    return {
        "OG1": (np.array([1.0, 0.0, 1.0]), np.array([2.0, 0.0, 1.0])),
        "OG2": (np.array([0.0, 1.0, 1.0]), np.array([0.0, 3.0, 1.0])),
    }


def _unused_stream(*_args, **_kwargs):
    raise AssertionError("stream callback should not be used")


def test_build_solver_state_global_uses_predictor_map_and_generates_nulls():
    df = pd.DataFrame({"orthogroup_id": ["OG1", "OG2"]})
    loaded = []

    def load_predictors(_args, species_list, selected_ids=None):
        loaded.append((tuple(species_list), selected_ids))
        return dict(_predictors())

    state = build_solver_state(
        df,
        _prep(),
        _args(),
        include_nulls=True,
        feature_matrix_paths_for_args=lambda _args: (None, None),
        stream_feature_solver_metadata=_unused_stream,
        stream_count_solver_metadata=_unused_stream,
        load_predictor_map=load_predictors,
    )

    assert loaded == [(("A", "B", "C"), None)]
    assert state["selected_ogs"] == ["OG1", "OG2"]
    assert state["resolved_scheme"] == "iid"
    assert state["resolved_binning"] == "global"
    assert np.asarray(state["null_phenotypes"]).shape == (3, 3)
    assert state["settings_hash"]
    assert state["compatibility_hash"]


def test_build_solver_state_matched_stream_loads_only_selected_representatives():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "wald_p": [0.8, 0.2],
        }
    )
    mode_meta = {
        "presence_absence": {
            "OG1": {"bin": "p00", "valid_representative": True},
            "OG2": {"bin": "p01", "valid_representative": True},
        }
    }
    loaded_ids = []

    def stream_metadata(_args, species_list, candidate_ids, **kwargs):
        assert species_list == ["A", "B", "C"]
        assert candidate_ids == {"OG1", "OG2"}
        assert kwargs == {"presence_bins": 3, "copy_bins": 2}
        return mode_meta, {"presence_absence": {"type": "fixed"}}, []

    def load_predictors(_args, _species_list, selected_ids=None):
        loaded_ids.append(set(selected_ids or []))
        predictors = _predictors()
        return {og_id: predictors[og_id] for og_id in selected_ids}

    state = build_solver_state(
        df,
        _prep(),
        _args(
            feature_matrix="features.parquet",
            solver_null_binning="matched",
            solver_null_ogs=1,
        ),
        include_nulls=False,
        feature_matrix_paths_for_args=lambda _args: ("features.parquet", None),
        stream_feature_solver_metadata=stream_metadata,
        stream_count_solver_metadata=_unused_stream,
        load_predictor_map=load_predictors,
    )

    selected_ids = {
        og_id
        for by_bin in state["selected_by_mode"].values()
        for ogs in by_bin.values()
        for og_id in ogs
    }
    assert loaded_ids == [selected_ids]
    assert len(selected_ids) == 1
    assert set(state["predictor_map"]) == selected_ids
    assert state["mode_meta"]["presence_absence"]["OG1"]["observed_raw_p"] == 0.8
    assert state["null_phenotypes"] is None
