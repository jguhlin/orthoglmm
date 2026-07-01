from __future__ import annotations

import json
from argparse import Namespace

import numpy as np
import pytest

from orthoglmm.calibrate_state import (
    SolverSettingsContext,
    load_solver_null_pool_plan,
    mode_uses_global_solver_pool,
    pool_key_for_solver_task,
    solver_apply_expected_hashes,
    solver_compatibility_payload,
    solver_execution_settings,
    solver_settings_payload,
    task_allowed_by_pool_plan,
)
from orthoglmm.provenance import hash_jsonable


def _args(**overrides):
    values = {
        "add_pval_fields": False,
        "bridge_r2_disable": 0.95,
        "bridge_scale": 5.0,
        "clade_blocks": 2,
        "firth_max_iter": 25,
        "firth_policy": "always",
        "firth_tol": 1e-5,
        "max_pql_dim": 512,
        "neff_threshold": 15.0,
        "pql_iterations": 3,
        "rho_blend": 0.5,
        "ridge_lambda": 1e-4,
        "seed": 11,
        "solver_backend": "auto",
        "solver_copy_bins": 2,
        "solver_maxiter": 1000,
        "solver_null_binning": "hybrid",
        "solver_null_ogs": 2,
        "solver_null_perms": 3,
        "solver_null_scheme": "fixed_trait_clade",
        "solver_presence_bins": 4,
        "solver_representative_min_raw_p": 0.1,
        "solver_reps_per_bin": 1,
    }
    values.update(overrides)
    return Namespace(**values)


def _predictor_map():
    return {
        "OG1": (np.array([1.0, 0.0]), np.array([1.0, 0.0])),
        "OG2": (np.array([0.0, 1.0]), np.array([0.0, 2.0])),
    }


def _hybrid_state():
    return {
        "clade_blocks": [np.array([0, 1])],
        "pad_length": 2,
        "predictor_map": _predictor_map(),
        "resolved_binning": "hybrid",
        "resolved_scheme": "fixed_trait_clade",
        "selected_by_mode": {
            "presence_absence": {"p00": ["OG1"]},
            "copy_number": {"m00_z00": ["OG2"]},
        },
    }


def _settings_context(args, state, resolved_binning: str) -> SolverSettingsContext:
    return SolverSettingsContext(
        args=args,
        state=state,
        predictor_map=state["predictor_map"],
        clade_blocks=state["clade_blocks"],
        resolved_scheme=state["resolved_scheme"],
        resolved_binning=resolved_binning,
    )


def test_solver_settings_payload_context_matches_legacy_keywords():
    args = _args(solver_null_binning="global")
    state = {
        "pad_length": 2,
        "predictor_map": _predictor_map(),
        "resolved_binning": "global",
        "resolved_scheme": "fixed_trait_clade",
        "selected_ogs": ["OG1"],
    }
    context = SolverSettingsContext(
        args=args,
        state=state,
        predictor_map=state["predictor_map"],
        clade_blocks=[np.array([0, 1])],
        resolved_scheme="fixed_trait_clade",
        resolved_binning="global",
    )

    from_context = solver_settings_payload(context)
    from_keywords = solver_settings_payload(
        args=args,
        state=state,
        predictor_map=state["predictor_map"],
        clade_blocks=[np.array([0, 1])],
        resolved_scheme="fixed_trait_clade",
        resolved_binning="global",
    )

    assert from_context == from_keywords
    assert from_context["selected_ogs"] == ["OG1"]
    assert from_context["selected_by_mode"] is None
    assert from_context["clade_blocks"] == [[0, 1]]
    assert from_context["selected_predictor_fingerprint"]


def test_solver_execution_settings_are_shared_with_settings_payload():
    args = _args()
    state = _hybrid_state()

    payload = solver_settings_payload(_settings_context(args, state, "hybrid"))
    settings = solver_execution_settings(args, state)

    assert settings == {key: payload[key] for key in settings}


def test_solver_settings_payload_rejects_mixed_or_incomplete_call_styles():
    args = _args()
    state = _hybrid_state()
    context = _settings_context(args, state, "hybrid")

    with pytest.raises(TypeError, match="either a SolverSettingsContext"):
        solver_settings_payload(context, args=args)

    with pytest.raises(TypeError, match="Missing solver settings fields"):
        solver_settings_payload(args=args, state=state)

    with pytest.raises(TypeError, match="Unexpected solver settings fields"):
        solver_settings_payload(
            args=args,
            state=state,
            predictor_map=state["predictor_map"],
            clade_blocks=state["clade_blocks"],
            resolved_scheme="fixed_trait_clade",
            resolved_binning="hybrid",
            unexpected=True,
        )


def test_solver_apply_expected_hashes_includes_hybrid_legacy_and_matched_payloads():
    args = _args(add_pval_fields=True)
    state = _hybrid_state()
    state["settings_payload"] = solver_settings_payload(
        _settings_context(args, state, "hybrid")
    )
    state["settings_hash"] = hash_jsonable(state["settings_payload"])

    hashes = solver_apply_expected_hashes(args, state)

    legacy_args = _args(add_pval_fields=False)
    matched_args = _args(add_pval_fields=True, solver_null_binning="matched")
    legacy_matched_args = _args(add_pval_fields=False, solver_null_binning="matched")
    matched_state = dict(state, resolved_binning="matched")
    expected_hashes = {
        state["settings_hash"],
        hash_jsonable(
            solver_settings_payload(_settings_context(legacy_args, state, "hybrid"))
        ),
        hash_jsonable(
            solver_settings_payload(
                _settings_context(matched_args, matched_state, "matched")
            )
        ),
        hash_jsonable(
            solver_settings_payload(
                _settings_context(legacy_matched_args, matched_state, "matched")
            )
        ),
    }

    assert hashes == {str(value) for value in expected_hashes}


def test_solver_compatibility_payload_drops_only_shard_specific_fields():
    payload = solver_settings_payload(_settings_context(_args(), _hybrid_state(), "hybrid"))

    compatible = solver_compatibility_payload(payload)

    assert compatible["compatibility_version"] == 1
    assert compatible["resolved_binning"] == "hybrid"
    assert compatible["selected_predictor_fingerprint"]
    for key in [
        "add_pval_fields",
        "seed",
        "solver_null_perms",
        "solver_null_pool_plan_hash",
    ]:
        assert key not in compatible


def test_solver_null_pool_plan_filters_positive_requests(tmp_path):
    plan_path = tmp_path / "pool-plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "pools": {
                    "copy_number:global": {"additional_perms": 4},
                    "presence_absence:p00": {"perms": 2},
                    "presence_absence:p01": 0,
                }
            }
        ),
        encoding="utf-8",
    )

    assert load_solver_null_pool_plan(plan_path) == {
        "copy_number:global": 4,
        "presence_absence:p00": 2,
    }


def test_solver_pool_plan_keys_match_hybrid_binning_rules():
    state = {
        "resolved_binning": "hybrid",
        "solver_null_pool_plan": {
            "copy_number:global": 1,
            "presence_absence:p00": 2,
        },
    }

    assert mode_uses_global_solver_pool("hybrid", "copy_number")
    assert not mode_uses_global_solver_pool("hybrid", "presence_absence")
    assert (
        pool_key_for_solver_task(
            state, {"mode": "copy_number", "bin_id": "m00_z00", "perm_index": 0}
        )
        == "copy_number:global"
    )
    assert task_allowed_by_pool_plan(
        state, {"mode": "presence_absence", "bin_id": "p00", "perm_index": 1}
    )
    assert not task_allowed_by_pool_plan(
        state, {"mode": "presence_absence", "bin_id": "p00", "perm_index": 2}
    )
