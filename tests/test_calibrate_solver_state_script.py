"""Solver-state calibration script tests split from test_calibrate_script."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import assume, given, settings, strategies as st
from statsmodels.stats.multitest import multipletests

from calibrate_script_facade import _MODULE
from orthoglmm.calibrate_state import (
    load_solver_null_pool_plan as package_load_solver_null_pool_plan,
    load_solver_null_pool_plan_payload as package_load_solver_null_pool_plan_payload,
    mode_uses_global_solver_pool as package_mode_uses_global_solver_pool,
    pool_key_for_solver_task as package_pool_key_for_solver_task,
    selected_ogs_for_settings_hash as package_selected_ogs_for_settings_hash,
    solver_apply_expected_compatibility_hashes as package_solver_apply_expected_compatibility_hashes,
    solver_apply_expected_hashes as package_solver_apply_expected_hashes,
    solver_compatibility_payload as package_solver_compatibility_payload,
    solver_settings_payload as package_solver_settings_payload,
    task_allowed_by_pool_plan as package_task_allowed_by_pool_plan,
)
from orthoglmm.statistics import bh_fdr

_calibrate_mode_from_pooled_null = _MODULE._calibrate_mode_from_pooled_null
_mid_p_from_abs = _MODULE._mid_p_from_abs
_solver_null_task_count = _MODULE._solver_null_task_count
_solver_null_tasks = _MODULE._solver_null_tasks
_solver_state = _MODULE._solver_state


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
    assert _MODULE._solver_compatibility_payload is package_solver_compatibility_payload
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
    assert (
        _MODULE._load_solver_null_pool_plan_payload(plan_path)["null_seed_offset"] == 3
    )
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
    assert _MODULE._pool_key_for_solver_task(state, copy_task) == ("copy_number:global")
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
