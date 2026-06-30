"""Execution helper for solver-null fit chunks."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path
import queue
import threading
import time
import warnings

import numpy as np

from orthoglmm.calibrate_io import (
    file_sha256,
    write_solver_null_fit_metadata,
    write_solver_null_rows,
)
from orthoglmm.calibrate_solver_fit_metadata import (
    solver_null_fit_metadata,
    solver_null_response_signature,
)


SolveZForFitFn = Callable[[dict, argparse.Namespace, dict, object, object, object], float]
SolverResultForModeFn = Callable[..., dict]
MemoryStatusFn = Callable[[], str]


def write_solver_null_fit_chunk(
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    total_task_count: int,
    n_chunks: int,
    chunk_index: int,
    output: Path,
    selected_tasks: list[tuple[int, dict[str, object]]],
    solve_z_for_fit: SolveZForFitFn,
    solver_result_for_mode: SolverResultForModeFn,
    memory_status: MemoryStatusFn,
    worker_info: dict[str, object] | None = None,
) -> Path:
    rows = []
    t0 = time.time()
    selected_task_count = len(selected_tasks)
    finite_by_mode: Counter[str] = Counter()
    nonfinite_by_mode: Counter[str] = Counter()
    error_by_mode: Counter[str] = Counter()
    selected_by_mode: Counter[str] = Counter()
    selected_by_bin: Counter[str] = Counter()
    dedup_enabled = bool(getattr(args, "solver_null_dedup", True))

    signature_by_pos, signature_counts = _solver_null_chunk_signatures(
        prep=prep,
        args=args,
        state=state,
        selected_tasks=selected_tasks,
        selected_by_mode=selected_by_mode,
        selected_by_bin=selected_by_bin,
        dedup_enabled=dedup_enabled,
    )
    log_writer = _AsyncLogWriter()
    log_writer.emit(
        f"[calibrate] solver_permutation fit chunk {chunk_index}/{n_chunks}: "
        f"{selected_task_count} of {total_task_count} null-solver tasks"
    )

    z_by_signature: dict[str, float] = {}
    score_by_signature: dict[str, tuple[float, float, float, str, int]] = {}
    solves_done = 0
    for pos, (task_index, task) in enumerate(selected_tasks):
        mode_key = str(task["mode"])
        sig = signature_by_pos[pos]
        member_count = int(signature_counts[sig]) if dedup_enabled else 1
        if dedup_enabled and sig in z_by_signature:
            z_val, score_values = _cached_solver_null_values(
                sig, z_by_signature, score_by_signature
            )
            (
                score_z_val,
                score_p_val,
                score_spa_val,
                score_spa_status,
                score_spa_iterations,
            ) = score_values
        else:
            z_val, score_values = _solve_solver_null_task(
                prep=prep,
                args=args,
                state=state,
                task=task,
                mode_key=mode_key,
                solve_z_for_fit=solve_z_for_fit,
                solver_result_for_mode=solver_result_for_mode,
                add_score_fields=bool(getattr(args, "add_pval_fields", False)),
                error_by_mode=error_by_mode,
                emit=log_writer.emit,
            )
            (
                score_z_val,
                score_p_val,
                score_spa_val,
                score_spa_status,
                score_spa_iterations,
            ) = score_values
            if dedup_enabled:
                z_by_signature[sig] = float(z_val)
                score_by_signature[sig] = score_values
            solves_done += 1

        if np.isfinite(z_val):
            finite_by_mode[mode_key] += 1
            rows.append(
                _solver_null_output_row(
                    task_index=task_index,
                    task=task,
                    z_val=z_val,
                    score_z_val=score_z_val,
                    score_p_val=score_p_val,
                    score_spa_val=score_spa_val,
                    score_spa_status=score_spa_status,
                    score_spa_iterations=score_spa_iterations,
                    state=state,
                    signature=sig if dedup_enabled else None,
                    member_count=member_count,
                )
            )
        else:
            nonfinite_by_mode[mode_key] += 1
        _emit_progress_if_due(
            solves_done=solves_done,
            selected_task_count=selected_task_count,
            pos=pos,
            started_at=t0,
            memory_status=memory_status,
            emit=log_writer.emit,
        )

    log_writer.close()
    write_solver_null_rows(rows, output, atomic=True)
    output_hash = file_sha256(output)
    unique_signatures = (
        int(len(signature_counts)) if dedup_enabled else int(selected_task_count)
    )
    dedup_ratio = (
        float(unique_signatures / selected_task_count)
        if selected_task_count > 0
        else float("nan")
    )
    write_solver_null_fit_metadata(
        output,
        solver_null_fit_metadata(
            state=state,
            total_task_count=total_task_count,
            selected_task_count=selected_task_count,
            finite_z=len(rows),
            finite_by_mode=finite_by_mode,
            nonfinite_by_mode=nonfinite_by_mode,
            error_by_mode=error_by_mode,
            selected_by_mode=selected_by_mode,
            selected_by_bin=selected_by_bin,
            chunk_index=chunk_index,
            n_chunks=n_chunks,
            worker_info=worker_info,
            dedup_enabled=dedup_enabled,
            unique_signatures=unique_signatures,
            expanded_rows=len(rows),
            dedup_ratio=dedup_ratio,
            output_hash=output_hash,
        ),
        atomic=True,
    )
    print(f"Wrote {output} ({len(rows)} finite null z rows)")
    return output


def _solver_null_chunk_signatures(
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    selected_tasks: list[tuple[int, dict[str, object]]],
    selected_by_mode: Counter[str],
    selected_by_bin: Counter[str],
    dedup_enabled: bool,
) -> tuple[list[str], Counter[str]]:
    signature_by_pos: list[str] = []
    signature_counts: Counter[str] = Counter()
    for _, task in selected_tasks:
        mode_key = str(task["mode"])
        bin_key = f"{mode_key}:{task['bin_id']}"
        selected_by_mode[mode_key] += 1
        selected_by_bin[bin_key] += 1
        sig = (
            solver_null_response_signature(
                prep=prep, args=args, state=state, task=task
            )
            if dedup_enabled
            else ""
        )
        signature_by_pos.append(sig)
        if dedup_enabled:
            signature_counts[sig] += 1
    return signature_by_pos, signature_counts


class _AsyncLogWriter:
    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=512)
        self._thread = threading.Thread(target=self._write_logs, daemon=True)
        self._thread.start()

    def emit(self, msg: str) -> None:
        try:
            self._queue.put_nowait(msg)
        except queue.Full:
            pass

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=10)

    def _write_logs(self) -> None:
        while True:
            msg = self._queue.get()
            if msg is None:
                break
            try:
                print(msg, flush=True)
            except Exception as exc:
                warnings.warn(
                    f"Could not write calibration progress log message: {exc}",
                    RuntimeWarning,
                )


def _cached_solver_null_values(
    sig: str,
    z_by_signature: dict[str, float],
    score_by_signature: dict[str, tuple[float, float, float, str, int]],
) -> tuple[float, tuple[float, float, float, str, int]]:
    return z_by_signature[sig], score_by_signature.get(
        sig, (float("nan"), float("nan"), float("nan"), "not_computed", 0)
    )


def _solve_solver_null_task(
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    task: dict[str, object],
    mode_key: str,
    solve_z_for_fit: SolveZForFitFn,
    solver_result_for_mode: SolverResultForModeFn,
    add_score_fields: bool,
    error_by_mode: Counter[str],
    emit: Callable[[str], None],
) -> tuple[float, tuple[float, float, float, str, int]]:
    z_val = _solve_null_z(
        prep=prep,
        args=args,
        state=state,
        task=task,
        mode_key=mode_key,
        solve_z_for_fit=solve_z_for_fit,
        error_by_mode=error_by_mode,
        emit=emit,
    )
    score_values = (float("nan"), float("nan"), float("nan"), "not_computed", 0)
    if add_score_fields:
        score_values = _solve_null_score_values(
            prep=prep,
            args=args,
            state=state,
            task=task,
            mode_key=mode_key,
            solver_result_for_mode=solver_result_for_mode,
            error_by_mode=error_by_mode,
            emit=emit,
        )
    return z_val, score_values


def _solve_null_z(
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    task: dict[str, object],
    mode_key: str,
    solve_z_for_fit: SolveZForFitFn,
    error_by_mode: Counter[str],
    emit: Callable[[str], None],
) -> float:
    try:
        return solve_z_for_fit(
            prep,
            args,
            state,
            task["response"],
            task["family"],
            task["null_pheno"],
        )
    except Exception as exc:
        error_by_mode[mode_key] += 1
        if error_by_mode[mode_key] <= 3:
            emit(_solver_warning_message("solve", mode_key, task, exc))
        return float("nan")


def _solve_null_score_values(
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    task: dict[str, object],
    mode_key: str,
    solver_result_for_mode: SolverResultForModeFn,
    error_by_mode: Counter[str],
    emit: Callable[[str], None],
) -> tuple[float, float, float, str, int]:
    try:
        score_res = solver_result_for_mode(
            prep=prep,
            phenotype=task["null_pheno"],
            response=task["response"],
            family=task["family"],
            ridge_lambda=args.ridge_lambda,
            neff_threshold=args.neff_threshold,
            rho_blend=args.rho_blend,
            pad_length=int(state["pad_length"]),
            bridge_scale=args.bridge_scale,
            bridge_r2_disable=args.bridge_r2_disable,
            solver_backend="reverse_score",
            max_pql_dim=getattr(args, "max_pql_dim", 512),
            pql_iterations=getattr(args, "pql_iterations", 3),
            solver_maxiter=getattr(args, "solver_maxiter", 1000),
            firth_policy=getattr(args, "firth_policy", "always"),
            firth_max_iter=getattr(args, "firth_max_iter", 25),
            firth_tol=getattr(args, "firth_tol", 1e-5),
        )
        return (
            float(score_res.get("z_beta", float("nan"))),
            float(score_res.get("p_value", float("nan"))),
            float(score_res.get("score_p_spa", float("nan"))),
            str(score_res.get("score_spa_status", "not_computed")),
            int(score_res.get("score_spa_iterations", 0) or 0),
        )
    except Exception as exc:
        if error_by_mode[mode_key] <= 3:
            emit(_solver_warning_message("score", mode_key, task, exc))
        return (float("nan"), float("nan"), float("nan"), "not_computed", 0)


def _solver_warning_message(
    kind: str, mode_key: str, task: dict[str, object], exc: Exception
) -> str:
    return (
        f"[calibrate] {kind} warning mode={mode_key} bin={task['bin_id']} "
        f"og={task['og_id']} perm={task['perm_index']}: "
        f"{type(exc).__name__}: {exc}"
    )


def _solver_null_output_row(
    *,
    task_index: int,
    task: dict[str, object],
    z_val: float,
    score_z_val: float,
    score_p_val: float,
    score_spa_val: float,
    score_spa_status: str,
    score_spa_iterations: int,
    state: dict,
    signature: str | None,
    member_count: int,
) -> dict[str, object]:
    return {
        "mode": task["mode"],
        "bin_id": task["bin_id"],
        "orthogroup_id": task["og_id"],
        "perm_index": int(task["perm_index"]),
        "task_index": int(task_index),
        "z": float(z_val),
        "score_z": float(score_z_val),
        "score_p_asymptotic": float(score_p_val),
        "score_p_spa": float(score_spa_val),
        "score_spa_status": score_spa_status,
        "score_spa_iterations": int(score_spa_iterations),
        "settings_hash": state["settings_hash"],
        "compatibility_hash": state.get("compatibility_hash"),
        "signature_id": signature,
        "signature_member_count": member_count,
    }


def _emit_progress_if_due(
    *,
    solves_done: int,
    selected_task_count: int,
    pos: int,
    started_at: float,
    memory_status: MemoryStatusFn,
    emit: Callable[[str], None],
) -> None:
    if solves_done <= 0 or solves_done % 50 != 0:
        return
    elapsed = time.time() - started_at
    rate = solves_done / max(elapsed, 1e-6)
    eta = (max(selected_task_count - pos - 1, 0)) / max(rate, 1e-6)
    emit(
        f"[calibrate] fit solves {solves_done}/{selected_task_count} "
        f"({elapsed:.0f}s elapsed, {rate:.2f}/s, ETA {eta/60:.1f}min, {memory_status()})"
    )
