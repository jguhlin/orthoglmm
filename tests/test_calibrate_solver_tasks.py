from collections import Counter

import numpy as np
import pytest

from orthoglmm.calibrate_solver_tasks import (
    collect_solver_null_pools,
    iter_solver_null_tasks,
    selected_solver_og_count_for_mode,
    solver_null_task_count,
    solver_null_tasks,
)


def _mode_responses(_og_id, predictor, _args):
    return predictor


def _allow_all(_state, _task):
    return True


def test_iter_solver_null_tasks_global_expands_modes_and_permutations():
    state = {
        "predictor_map": {
            "OG1": {
                "presence_absence": (np.array([1.0, 0.0]), "binomial"),
                "copy_number": (np.array([2.0, 0.0]), "poisson"),
            }
        },
        "null_phenotypes": np.array([[0.0, 1.0], [1.0, 0.0]]),
        "null_response_permutation_indices": None,
        "resolved_binning": "global",
        "selected_ogs": ["OG1"],
        "args": None,
    }

    tasks = list(
        iter_solver_null_tasks(
            state,
            mode_responses_for_predictor=_mode_responses,
            task_allowed_by_pool_plan=_allow_all,
        )
    )

    assert [(task["mode"], task["perm_index"]) for task in tasks] == [
        ("presence_absence", 0),
        ("copy_number", 0),
        ("presence_absence", 1),
        ("copy_number", 1),
    ]
    assert solver_null_task_count(
        state,
        mode_responses_for_predictor=_mode_responses,
        task_allowed_by_pool_plan=_allow_all,
    ) == len(tasks)


def test_iter_solver_null_tasks_matched_filters_mode_and_applies_response_permutation():
    state = {
        "predictor_map": {
            "OG1": {
                "presence_absence": (np.array([1.0, 0.0, 1.0]), "binomial"),
                "copy_number": (np.array([1.0, 2.0, 3.0]), "poisson"),
            }
        },
        "null_phenotypes": np.array([[0.0, 1.0, 0.0]]),
        "null_response_permutation_indices": np.array([[2, 0, 1]]),
        "resolved_binning": "matched",
        "selected_by_mode": {"copy_number": {"binA": ["OG1"]}},
        "args": None,
    }

    tasks = solver_null_tasks(
        state,
        mode_responses_for_predictor=_mode_responses,
        task_allowed_by_pool_plan=_allow_all,
    )

    assert len(tasks) == 1
    assert tasks[0]["mode"] == "copy_number"
    assert tasks[0]["bin_id"] == "binA"
    np.testing.assert_allclose(tasks[0]["response"], [3.0, 1.0, 2.0])
    assert selected_solver_og_count_for_mode(state, "copy_number") == 1


def test_solver_null_task_count_uses_pool_plan_filter_when_present():
    state = {
        "predictor_map": {
            "OG1": {"presence_absence": (np.array([1.0, 0.0]), "binomial")}
        },
        "null_phenotypes": np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        "null_response_permutation_indices": None,
        "resolved_binning": "global",
        "selected_ogs": ["OG1"],
        "solver_null_pool_plan": {"presence_absence:global": 2},
        "args": None,
    }

    def allow_first_two(_state, task):
        return int(task["perm_index"]) < 2

    assert solver_null_task_count(
        state,
        mode_responses_for_predictor=_mode_responses,
        task_allowed_by_pool_plan=allow_first_two,
    ) == 2


def test_collect_solver_null_pools_records_errors_without_swallowing():
    tasks = [
        {"mode": "presence_absence", "bin_id": "global", "og_id": "OG1"},
        {"mode": "presence_absence", "bin_id": "global", "og_id": "BAD"},
        {"mode": "copy_number", "bin_id": "global", "og_id": "OG2"},
    ]

    def solve(task):
        if task["og_id"] == "BAD":
            raise RuntimeError("failed")
        return 1.0 if task["mode"] == "presence_absence" else np.nan

    with pytest.warns(RuntimeWarning, match="solver failed; emitting NaN"):
        pools, errors = collect_solver_null_pools(
            tasks=tasks,
            resolved_binning="global",
            solve_task=solve,
            total_tasks=len(tasks),
            progress_started_at=0.0,
            failure_message="solver failed",
            memory_status=lambda: "rss=0MB",
            progress_every=0,
        )

    assert pools == {"presence_absence": [1.0]}
    assert errors == Counter({"presence_absence:RuntimeError": 1})


def test_collect_solver_null_pools_preserves_matched_bins():
    tasks = [
        {"mode": "presence_absence", "bin_id": "p1", "og_id": "OG1"},
        {"mode": "presence_absence", "bin_id": "p2", "og_id": "OG2"},
        {"mode": "copy_number", "bin_id": "c1", "og_id": "OG3"},
    ]

    pools, errors = collect_solver_null_pools(
        tasks=tasks,
        resolved_binning="matched",
        solve_task=lambda task: len(str(task["og_id"])),
        total_tasks=len(tasks),
        progress_started_at=0.0,
        failure_message="unused",
        memory_status=lambda: "rss=0MB",
        progress_every=0,
    )

    assert pools == {
        "presence_absence": {"p1": [3.0], "p2": [3.0]},
        "copy_number": {"c1": [3.0]},
    }
    assert errors == Counter()
