"""Solver-null task generation and null-pool collection helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
import time
import warnings

import numpy as np


Task = dict[str, object]
ModeResponseFn = Callable[[str, object, object], dict[str, tuple[object, str]]]
TaskAllowedFn = Callable[[dict, Task], bool]
MemoryStatusFn = Callable[[], str]
SolveTaskFn = Callable[[Task], float]


def iter_solver_null_tasks(
    state: dict,
    *,
    mode_responses_for_predictor: ModeResponseFn,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> Iterator[Task]:
    predictor_map = state["predictor_map"]
    null_phenotypes = state["null_phenotypes"]
    if null_phenotypes is None:
        raise ValueError("Null phenotypes were not generated")
    null_response_permutation_indices = state.get("null_response_permutation_indices")
    if state["resolved_binning"] == "global":
        yield from _iter_global_solver_null_tasks(
            state=state,
            predictor_map=predictor_map,
            null_phenotypes=null_phenotypes,
            null_response_permutation_indices=null_response_permutation_indices,
            mode_responses_for_predictor=mode_responses_for_predictor,
            task_allowed_by_pool_plan=task_allowed_by_pool_plan,
        )
        return

    yield from _iter_binned_solver_null_tasks(
        state=state,
        predictor_map=predictor_map,
        null_phenotypes=null_phenotypes,
        null_response_permutation_indices=null_response_permutation_indices,
        mode_responses_for_predictor=mode_responses_for_predictor,
        task_allowed_by_pool_plan=task_allowed_by_pool_plan,
    )


def _iter_global_solver_null_tasks(
    *,
    state: dict,
    predictor_map: dict,
    null_phenotypes: object,
    null_response_permutation_indices: object,
    mode_responses_for_predictor: ModeResponseFn,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> Iterator[Task]:
    for og_id in state["selected_ogs"]:
        predictor = predictor_map.get(og_id)
        if predictor is None:
            continue
        responses = mode_responses_for_predictor(og_id, predictor, state.get("args"))
        yield from _tasks_for_responses(
            state=state,
            responses=responses,
            og_id=og_id,
            bin_id="global",
            null_phenotypes=null_phenotypes,
            null_response_permutation_indices=null_response_permutation_indices,
            task_allowed_by_pool_plan=task_allowed_by_pool_plan,
        )


def _iter_binned_solver_null_tasks(
    *,
    state: dict,
    predictor_map: dict,
    null_phenotypes: object,
    null_response_permutation_indices: object,
    mode_responses_for_predictor: ModeResponseFn,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> Iterator[Task]:
    for mode_name, by_bin in state["selected_by_mode"].items():
        for bin_id, og_ids in by_bin.items():
            yield from _iter_binned_og_tasks(
                state=state,
                predictor_map=predictor_map,
                mode_name=mode_name,
                bin_id=bin_id,
                og_ids=og_ids,
                null_phenotypes=null_phenotypes,
                null_response_permutation_indices=null_response_permutation_indices,
                mode_responses_for_predictor=mode_responses_for_predictor,
                task_allowed_by_pool_plan=task_allowed_by_pool_plan,
            )


def _iter_binned_og_tasks(
    *,
    state: dict,
    predictor_map: dict,
    mode_name: str,
    bin_id: object,
    og_ids: list[str],
    null_phenotypes: object,
    null_response_permutation_indices: object,
    mode_responses_for_predictor: ModeResponseFn,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> Iterator[Task]:
    for og_id in og_ids:
        predictor = predictor_map.get(og_id)
        if predictor is None:
            continue
        responses = mode_responses_for_predictor(og_id, predictor, state.get("args"))
        if mode_name not in responses:
            continue
        yield from _tasks_for_responses(
            state=state,
            responses={mode_name: responses[mode_name]},
            og_id=og_id,
            bin_id=str(bin_id),
            null_phenotypes=null_phenotypes,
            null_response_permutation_indices=null_response_permutation_indices,
            task_allowed_by_pool_plan=task_allowed_by_pool_plan,
        )


def _tasks_for_responses(
    *,
    state: dict,
    responses: dict[str, tuple[object, str]],
    og_id: str,
    bin_id: str,
    null_phenotypes: object,
    null_response_permutation_indices: object,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> Iterator[Task]:
    for perm_index, null_pheno in enumerate(null_phenotypes):
        perm_idx = _response_permutation_index(
            null_response_permutation_indices, perm_index
        )
        for mode_name, (response, family) in responses.items():
            task = {
                "mode": mode_name,
                "bin_id": bin_id,
                "og_id": og_id,
                "perm_index": perm_index,
                "response": _permuted_response(response, perm_idx),
                "family": family,
                "null_pheno": null_pheno,
            }
            if task_allowed_by_pool_plan(state, task):
                yield task


def _response_permutation_index(
    null_response_permutation_indices: object, perm_index: int
) -> object | None:
    if null_response_permutation_indices is None:
        return None
    return null_response_permutation_indices[perm_index]


def _permuted_response(response: object, perm_idx: object | None) -> object:
    if perm_idx is None:
        return response
    return response[perm_idx]


def solver_null_tasks(
    state: dict,
    *,
    mode_responses_for_predictor: ModeResponseFn,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> list[Task]:
    return list(
        iter_solver_null_tasks(
            state,
            mode_responses_for_predictor=mode_responses_for_predictor,
            task_allowed_by_pool_plan=task_allowed_by_pool_plan,
        )
    )


def solver_null_task_count(
    state: dict,
    *,
    mode_responses_for_predictor: ModeResponseFn,
    task_allowed_by_pool_plan: TaskAllowedFn,
) -> int:
    if state.get("solver_null_pool_plan"):
        return sum(
            1
            for _task in iter_solver_null_tasks(
                state,
                mode_responses_for_predictor=mode_responses_for_predictor,
                task_allowed_by_pool_plan=task_allowed_by_pool_plan,
            )
        )
    predictor_map = state["predictor_map"]
    null_phenotypes = state["null_phenotypes"]
    if null_phenotypes is None:
        raise ValueError("Null phenotypes were not generated")
    n_perms = int(np.asarray(null_phenotypes).shape[0])
    if state["resolved_binning"] == "global":
        total_modes = 0
        for og_id in state["selected_ogs"]:
            predictor = predictor_map.get(og_id)
            if predictor is not None:
                total_modes += len(
                    mode_responses_for_predictor(og_id, predictor, state.get("args"))
                )
        return total_modes * n_perms
    return n_perms * sum(
        1
        for by_bin in state["selected_by_mode"].values()
        for og_ids in by_bin.values()
        for og_id in og_ids
        if predictor_map.get(og_id) is not None
    )


def solver_null_pool_container(resolved_binning: str) -> dict:
    return {}


def selected_solver_og_count_for_mode(state: dict, mode_name: str) -> int:
    if state.get("resolved_binning") == "global":
        return int(len(state.get("selected_ogs", [])))
    return int(
        sum(
            len(v)
            for v in state.get("selected_by_mode", {}).get(str(mode_name), {}).values()
        )
    )


def collect_solver_null_pools(
    *,
    tasks: Iterable[Task],
    resolved_binning: str,
    solve_task: SolveTaskFn,
    total_tasks: int,
    progress_started_at: float,
    failure_message: str,
    memory_status: MemoryStatusFn,
    progress_every: int = 50,
) -> tuple[dict, Counter]:
    """Solve null tasks into global or matched-bin null pools."""

    pools = solver_null_pool_container(resolved_binning)
    solve_errors = Counter()
    solves_done = 0
    for task in tasks:
        mode_name = task["mode"]
        try:
            z_val = solve_task(task)
            if np.isfinite(z_val):
                _append_z_to_pool(pools, resolved_binning, task, float(z_val))
        except Exception as exc:
            _record_solve_error(
                solve_errors, task, exc=exc, failure_message=failure_message
            )
        solves_done += 1
        if progress_every > 0 and solves_done % progress_every == 0:
            _print_solver_progress(
                solves_done=solves_done,
                total_tasks=total_tasks,
                progress_started_at=progress_started_at,
                memory_status=memory_status,
            )
    return pools, solve_errors


def _append_z_to_pool(
    pools: dict, resolved_binning: str, task: Task, z_val: float
) -> None:
    mode_name = task["mode"]
    if resolved_binning == "global":
        pools.setdefault(mode_name, []).append(z_val)
    else:
        pool = pools.setdefault(mode_name, {}).setdefault(str(task["bin_id"]), [])
        pool.append(z_val)


def _record_solve_error(
    solve_errors: Counter, task: Task, *, exc: Exception, failure_message: str
) -> None:
    mode_name = task["mode"]
    err_key = f"{mode_name}:{type(exc).__name__}"
    solve_errors[err_key] += 1
    if sum(solve_errors.values()) <= 3:
        details = (
            f"og_id={task.get('og_id')}, "
            f"bin_id={task.get('bin_id')}, "
            f"perm_index={task.get('perm_index')}, "
            f"mode={mode_name}, "
            f"error={type(exc).__name__}: {exc}"
        )
        warnings.warn(
            f"{failure_message}; emitting NaN and continuing: {details}",
            RuntimeWarning,
            stacklevel=2,
        )


def _print_solver_progress(
    *,
    solves_done: int,
    total_tasks: int,
    progress_started_at: float,
    memory_status: MemoryStatusFn,
) -> None:
    elapsed = time.time() - progress_started_at
    rate = solves_done / max(elapsed, 1e-6)
    eta = (total_tasks - solves_done) / max(rate, 1e-6)
    print(
        f"[calibrate] solves {solves_done}/{total_tasks} "
        f"({elapsed:.0f}s elapsed, {rate:.2f}/s, ETA {eta/60:.1f}min, {memory_status()})",
        flush=True,
    )
