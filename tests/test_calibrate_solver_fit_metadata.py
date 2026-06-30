from __future__ import annotations

from argparse import Namespace
from collections import Counter

import numpy as np

from orthoglmm.calibrate_solver_fit_metadata import (
    optional_array_sha256,
    solver_null_fit_metadata,
    solver_null_response_signature,
)


def test_solver_null_fit_metadata_serializes_counters_and_optional_fields():
    metadata = solver_null_fit_metadata(
        state={
            "settings_hash": "settings-hash",
            "compatibility_hash": "compat-hash",
            "settings_payload": {"a": 1},
            "compatibility_payload": {"b": 2},
        },
        total_task_count=10,
        selected_task_count=4,
        finite_z=3,
        finite_by_mode=Counter({"presence_absence": 2}),
        nonfinite_by_mode=Counter({"copy_number": 1}),
        error_by_mode=Counter({"copy_number:RuntimeError": 1}),
        selected_by_mode=Counter({"presence_absence": 3}),
        selected_by_bin=Counter({"presence_absence:global": 3}),
        chunk_index=1,
        n_chunks=3,
        worker_info={"worker": 1},
        dedup_enabled=True,
        unique_signatures=2,
        expanded_rows=6,
        dedup_ratio=1.0 / 3.0,
        output_hash="abc123",
    )

    assert metadata["settings_hash"] == "settings-hash"
    assert metadata["compatibility_hash"] == "compat-hash"
    assert metadata["task_count_total"] == 10
    assert metadata["task_count_chunk"] == 4
    assert metadata["finite_by_mode"] == {"presence_absence": 2}
    assert metadata["nonfinite_by_mode"] == {"copy_number": 1}
    assert metadata["error_by_mode"] == {"copy_number:RuntimeError": 1}
    assert metadata["dedup_enabled"] is True
    assert metadata["dedup_ratio"] == 1.0 / 3.0
    assert metadata["output_hash_sha256"] == "abc123"


def test_optional_array_sha256_distinguishes_none_empty_and_content():
    assert optional_array_sha256(None) is None
    assert optional_array_sha256(np.array([])) == "empty"
    assert optional_array_sha256(np.array([1.0, 2.0])) == optional_array_sha256(
        np.array([1.0, 2.0])
    )
    assert optional_array_sha256(np.array([1.0, 2.0])) != optional_array_sha256(
        np.array([1.0, 2.1])
    )


def _signature_args(**overrides):
    values = {
        "bridge_scale": 1.0,
        "bridge_r2_disable": 0.9,
        "ridge_lambda": 0.1,
        "neff_threshold": 10.0,
        "rho_blend": 0.2,
        "solver_backend": "auto",
        "max_pql_dim": 512,
        "pql_iterations": 3,
        "solver_maxiter": 1000,
        "firth_policy": "always",
        "firth_max_iter": 25,
        "firth_tol": 1e-5,
    }
    values.update(overrides)
    return Namespace(**values)


def test_solver_null_response_signature_tracks_response_and_solver_settings():
    prep = {
        "phylo_cov": np.eye(3),
        "covariates": None,
        "pc_covariates": np.empty((3, 0)),
        "busco": None,
    }
    state = {"settings_hash": "hash1", "pad_length": 3}
    task = {
        "mode": "presence_absence",
        "family": "bernoulli",
        "bin_id": "global",
        "response": np.array([1.0, 0.0, 1.0]),
        "null_pheno": np.array([0.0, 1.0, 0.0]),
    }

    base = solver_null_response_signature(
        prep=prep, args=_signature_args(), state=state, task=task
    )
    same = solver_null_response_signature(
        prep=prep, args=_signature_args(), state=state, task={**task}
    )
    changed_response = solver_null_response_signature(
        prep=prep,
        args=_signature_args(),
        state=state,
        task={**task, "response": np.array([1.0, 0.0, 1.000001])},
    )
    changed_solver = solver_null_response_signature(
        prep=prep, args=_signature_args(ridge_lambda=0.2), state=state, task=task
    )

    assert base == same
    assert base != changed_response
    assert base != changed_solver
