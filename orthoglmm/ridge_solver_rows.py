"""Row-iteration helpers for ridge solver matrix inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Callable

import numpy as np

from orthoglmm.feature_matrix import mode_specs_for_feature
from orthoglmm.pipeline_io import matrix_to_predictors
from orthoglmm.solver_config import is_screen_backend
from orthoglmm.solver_io import (
    AsyncProgressLogger,
    StreamingResultWriter,
    load_resume_rows,
    write_checkpoint,
)
from orthoglmm.solver_output import solver_result_row
from orthoglmm.solver_runner import (
    solve_for_feature_row,
    solve_for_predictors,
    solver_covariates_and_weights,
    use_pc_fallback,
)
from orthoglmm.solver_screen import solve_reverse_score_batch
from orthoglmm.solver_utils import assemble_design_matrix


FeatureSolveFunc = Callable[..., list[dict]]
PredictorSolveFunc = Callable[..., list[dict]]


def maybe_write_checkpoint(
    *,
    rows: list[dict],
    checkpoint_path: Path | None,
    checkpoint_every: int,
    checkpoint_written: int,
    progress_logger: AsyncProgressLogger,
) -> int:
    """Write a checkpoint when enough new rows have accumulated."""

    if checkpoint_path is None:
        return checkpoint_written
    if len(rows) - checkpoint_written < checkpoint_every:
        return checkpoint_written
    write_checkpoint(rows, checkpoint_path)
    progress_logger.put(f"[solver] checkpoint -> {checkpoint_path} ({len(rows)} rows)")
    return len(rows)


def solve_count_matrix_rows(
    *,
    family_ids: list[str],
    counts: np.ndarray,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    solve_func: PredictorSolveFunc = solve_for_predictors,
    progress_logger: AsyncProgressLogger | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve all count-matrix rows, handling resume, progress, and checkpoints."""

    all_rows, done_ogs, checkpoint_written = load_resume_rows(args, checkpoint_path)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        n_families = len(family_ids)
        for og_index, (fam_id, row) in enumerate(zip(family_ids, counts)):
            if fam_id in done_ogs:
                continue
            og_start = clock()
            predictors = matrix_to_predictors(row)
            all_rows.extend(
                solve_func(
                    orthogroup_id=fam_id,
                    predictors=predictors,
                    prep=prep,
                    ridge_lambda=args.ridge_lambda,
                    neff_threshold=args.neff_threshold,
                    rho=rho,
                    pad_length=args.pad_length,
                    predictor_source="matrix",
                    solver_backend=getattr(args, "solver_backend", "auto"),
                    max_pql_dim=getattr(args, "max_pql_dim", 512),
                    pql_iterations=getattr(args, "pql_iterations", 3),
                    solver_maxiter=getattr(args, "solver_maxiter", 1000),
                    firth_policy=getattr(args, "firth_policy", "always"),
                    firth_max_iter=getattr(args, "firth_max_iter", 25),
                    firth_tol=getattr(args, "firth_tol", 1e-5),
                )
            )
            elapsed = clock() - og_start
            total = clock() - loop_start
            logger.put(
                f"[solver] OG {og_index + 1}/{n_families} {fam_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def solve_feature_matrix_rows(
    *,
    feature_ids: list[str],
    counts: np.ndarray,
    metadata_by_id: dict[str, dict],
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    progress_logger: AsyncProgressLogger | None = None,
    clock=time.time,
    solve_feature_func: FeatureSolveFunc = solve_for_feature_row,
) -> list[dict]:
    """Solve all normalized feature rows, handling resume and checkpoints."""

    if is_screen_backend(getattr(args, "solver_backend", "auto")):
        return solve_feature_matrix_row_iter_screen(
            feature_rows=(
                type(
                    "FeatureCompatRow",
                    (),
                    {
                        "feature_id": feature_id,
                        "counts": row,
                        "metadata": metadata_by_id.get(str(feature_id), {}),
                        "row_index": index,
                    },
                )
                for index, (feature_id, row) in enumerate(zip(feature_ids, counts))
            ),
            n_features=len(feature_ids),
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            progress_logger=progress_logger,
            output_writer=None,
            clock=clock,
        )

    all_rows, done_ogs, checkpoint_written = load_resume_rows(args, checkpoint_path)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        n_features = len(feature_ids)
        for feature_index, (feature_id, row) in enumerate(zip(feature_ids, counts)):
            if feature_id in done_ogs:
                continue
            feature_start = clock()
            all_rows.extend(
                solve_feature_func(
                    feature_id=feature_id,
                    counts_row=row,
                    feature_metadata=metadata_by_id.get(str(feature_id), {}),
                    prep=prep,
                    ridge_lambda=args.ridge_lambda,
                    neff_threshold=args.neff_threshold,
                    rho=rho,
                    pad_length=args.pad_length,
                    predictor_source="feature_matrix",
                    solver_backend=getattr(args, "solver_backend", "auto"),
                    max_pql_dim=getattr(args, "max_pql_dim", 512),
                    pql_iterations=getattr(args, "pql_iterations", 3),
                    solver_maxiter=getattr(args, "solver_maxiter", 1000),
                    firth_policy=getattr(args, "firth_policy", "always"),
                    firth_max_iter=getattr(args, "firth_max_iter", 25),
                    firth_tol=getattr(args, "firth_tol", 1e-5),
                )
            )
            elapsed = clock() - feature_start
            total = clock() - loop_start
            logger.put(
                f"[solver] feature {feature_index + 1}/{n_features} {feature_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def solve_feature_matrix_row_iter(
    *,
    feature_rows,
    n_features: int,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
    clock=time.time,
    solve_feature_func: FeatureSolveFunc = solve_for_feature_row,
) -> list[dict]:
    """Solve streamed normalized feature rows, handling resume and checkpoints."""

    if is_screen_backend(getattr(args, "solver_backend", "auto")):
        return solve_feature_matrix_row_iter_screen(
            feature_rows=feature_rows,
            n_features=n_features,
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            progress_logger=progress_logger,
            output_writer=output_writer,
            clock=clock,
        )

    all_rows, done_ogs, checkpoint_written = load_resume_rows(args, checkpoint_path)
    if output_writer is not None and all_rows:
        output_writer.append(all_rows)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        for feature in feature_rows:
            feature_id = str(feature.feature_id)
            if feature_id in done_ogs:
                continue
            feature_start = clock()
            solved_rows = solve_feature_func(
                feature_id=feature_id,
                counts_row=feature.counts,
                feature_metadata=feature.metadata,
                prep=prep,
                ridge_lambda=args.ridge_lambda,
                neff_threshold=args.neff_threshold,
                rho=rho,
                pad_length=args.pad_length,
                predictor_source="feature_matrix",
                solver_backend=getattr(args, "solver_backend", "auto"),
                max_pql_dim=getattr(args, "max_pql_dim", 512),
                pql_iterations=getattr(args, "pql_iterations", 3),
                solver_maxiter=getattr(args, "solver_maxiter", 1000),
                firth_policy=getattr(args, "firth_policy", "always"),
                firth_max_iter=getattr(args, "firth_max_iter", 25),
                firth_tol=getattr(args, "firth_tol", 1e-5),
            )
            append_streamed_solver_rows(
                all_rows,
                solved_rows,
                output_writer=output_writer,
                checkpoint_path=checkpoint_path,
            )
            elapsed = clock() - feature_start
            total = clock() - loop_start
            logger.put(
                f"[solver] feature {feature.row_index + 1}/{n_features} {feature_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def screen_batch_bounds(batch) -> tuple[int, int, str, str]:
    first_index = int(getattr(batch[0], "row_index", 0)) + 1
    last_index = int(getattr(batch[-1], "row_index", first_index - 1)) + 1
    return first_index, last_index, str(batch[0].feature_id), str(batch[-1].feature_id)


def screen_batch_tasks(batch) -> list[tuple[str, str, np.ndarray, str, dict]]:
    tasks: list[tuple[str, str, np.ndarray, str, dict]] = []
    for feature in batch:
        feature_id = str(feature.feature_id)
        metadata = dict(feature.metadata or {})
        feature_type = str(metadata.get("feature_type", "orthogroup"))
        for test_mode, y_vec, family in mode_specs_for_feature(
            feature.counts, feature_type
        ):
            tasks.append((feature_id, test_mode, y_vec, family, metadata))
    return tasks


def solve_screen_batch_tasks(
    tasks: list[tuple[str, str, np.ndarray, str, dict]],
    *,
    x_pheno: np.ndarray,
    covs: np.ndarray | None,
    weights_used: np.ndarray | None,
    prep: dict,
    args: argparse.Namespace,
    use_pc: bool,
) -> list[dict]:
    responses = np.vstack([np.asarray(task[2], dtype=float) for task in tasks])
    families = [task[3] for task in tasks]
    results = solve_reverse_score_batch(
        x_pheno,
        responses,
        covariates=covs,
        sample_weight=weights_used,
        ridge_lambda=args.ridge_lambda,
        feature_families=families,
    )
    solved_rows = []
    for (feature_id, test_mode, y_vec, family, metadata), result in zip(tasks, results):
        solved_rows.append(
            solver_result_row(
                orthogroup_id=feature_id,
                test_mode=test_mode,
                predictor_source="feature_matrix",
                use_pc=use_pc,
                weights_used=weights_used,
                res_w=result,
                res_uw=result,
                feature_metadata=metadata,
                response=y_vec,
                phenotype=prep["phenotype"],
                family=family,
                neff_threshold=args.neff_threshold,
            )
        )
    return solved_rows


def append_streamed_solver_rows(
    all_rows: list[dict],
    solved_rows: list[dict],
    *,
    output_writer: StreamingResultWriter | None,
    checkpoint_path: Path | None,
) -> None:
    if output_writer is not None:
        output_writer.append(solved_rows)
        if checkpoint_path is not None:
            all_rows.extend(solved_rows)
    else:
        all_rows.extend(solved_rows)


def solve_feature_matrix_row_iter_screen(
    *,
    feature_rows,
    n_features: int,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve streamed feature rows with vectorized reverse-score batches."""

    del rho  # The reverse-score screen does not use phylogenetic rho blending.

    all_rows, done_ogs, checkpoint_written = load_resume_rows(args, checkpoint_path)
    if output_writer is not None and all_rows:
        output_writer.append(all_rows)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    use_pc = use_pc_fallback(
        prep,
        args.neff_threshold,
        solver_backend=getattr(args, "solver_backend", "auto"),
        max_pql_dim=getattr(args, "max_pql_dim", 512),
    )
    extra_covs, weights_used = solver_covariates_and_weights(
        prep, use_pc, getattr(args, "solver_backend", "auto")
    )
    x_pheno, covs = assemble_design_matrix(
        prep["phenotype"],
        busco_completeness=prep.get("busco"),
        extra_covariates=extra_covs,
    )
    batch_size = max(1, int(getattr(args, "screen_batch_size", 200) or 200))
    batch = []

    def flush_batch() -> None:
        nonlocal checkpoint_written, batch
        if not batch:
            return
        batch_start = clock()
        first_index, last_index, first_id, last_id = screen_batch_bounds(batch)
        tasks = screen_batch_tasks(batch)
        if not tasks:
            batch = []
            return

        solved_rows = solve_screen_batch_tasks(
            tasks,
            x_pheno=x_pheno,
            covs=covs,
            weights_used=weights_used,
            prep=prep,
            args=args,
            use_pc=use_pc,
        )
        append_streamed_solver_rows(
            all_rows,
            solved_rows,
            output_writer=output_writer,
            checkpoint_path=checkpoint_path,
        )
        elapsed = clock() - batch_start
        total = clock() - loop_start
        logger.put(
            f"[solver] screen batch features {first_index}-{last_index}/{n_features} "
            f"{first_id}..{last_id}: {len(tasks)} tests in {elapsed:.2f}s "
            f"(total {total:.1f}s)"
        )
        checkpoint_written = maybe_write_checkpoint(
            rows=all_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_every=args.checkpoint_every,
            checkpoint_written=checkpoint_written,
            progress_logger=logger,
        )
        batch = []

    try:
        for feature in feature_rows:
            feature_id = str(feature.feature_id)
            if feature_id in done_ogs:
                continue
            batch.append(feature)
            if len(batch) >= batch_size:
                flush_batch()
        flush_batch()
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def solve_count_matrix_row_iter(
    *,
    matrix_rows,
    n_families: int,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    solve_func: PredictorSolveFunc = solve_for_predictors,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve streamed count-matrix rows, handling resume and checkpoints."""

    all_rows, done_ogs, checkpoint_written = load_resume_rows(args, checkpoint_path)
    if output_writer is not None and all_rows:
        output_writer.append(all_rows)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        for matrix_row in matrix_rows:
            fam_id = str(matrix_row.row_id)
            if fam_id in done_ogs:
                continue
            og_start = clock()
            predictors = matrix_to_predictors(matrix_row.counts)
            solved_rows = solve_func(
                orthogroup_id=fam_id,
                predictors=predictors,
                prep=prep,
                ridge_lambda=args.ridge_lambda,
                neff_threshold=args.neff_threshold,
                rho=rho,
                pad_length=args.pad_length,
                predictor_source="matrix",
                solver_backend=getattr(args, "solver_backend", "auto"),
                max_pql_dim=getattr(args, "max_pql_dim", 512),
                pql_iterations=getattr(args, "pql_iterations", 3),
                solver_maxiter=getattr(args, "solver_maxiter", 1000),
                firth_policy=getattr(args, "firth_policy", "always"),
                firth_max_iter=getattr(args, "firth_max_iter", 25),
                firth_tol=getattr(args, "firth_tol", 1e-5),
            )
            append_streamed_solver_rows(
                all_rows,
                solved_rows,
                output_writer=output_writer,
                checkpoint_path=checkpoint_path,
            )
            elapsed = clock() - og_start
            total = clock() - loop_start
            logger.put(
                f"[solver] OG {matrix_row.row_index + 1}/{n_families} {fam_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows
