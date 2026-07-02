"""Run the JAX ridge solver across gene trees for a single trait.

Input: prep NPZ bundle from prepare_data.py and a glob of gene trees.
Output: genome-wide stats CSV with raw z/beta/SE per test_mode (presence, copynumber).
"""

from __future__ import annotations

# ruff: noqa: F401

import argparse
from pathlib import Path
import json
import sys
import time

import numpy as np
import dendropy
import pandas as pd

from orthoglmm.pipeline_io import (
    load_count_matrix,
    load_prep_bundle,
    validate_prep_bundle,
)
from orthoglmm.feature_matrix import (
    count_feature_matrix_rows,
    feature_chunk_bounds,
    iter_feature_matrix_rows,
    load_feature_bundle,
    mode_specs_for_feature,
    write_feature_bundle,
)
from orthoglmm.matrix_store import MatrixStore, build_matrix_cache
from orthoglmm.orthofinder_features import load_orthofinder_features
from orthoglmm.predictors import generate_predictors_from_tree
from orthoglmm.provenance import write_provenance
from orthoglmm.runtime import process_runtime_summary
from orthoglmm.solver_cli import build_parser
from orthoglmm.solver_config import (
    build_solver_meta,
    solver_input_paths,
    tree_paths_from_args,
)
from orthoglmm.ridge_solver_rows import (
    append_streamed_solver_rows as _append_streamed_solver_rows,
    maybe_write_checkpoint as _maybe_write_checkpoint,
    screen_batch_bounds as _screen_batch_bounds,
    screen_batch_tasks as _screen_batch_tasks,
    solve_count_matrix_row_iter as _solve_count_matrix_row_iter,
    solve_count_matrix_rows as _solve_count_matrix_rows,
    solve_feature_matrix_row_iter as _solve_feature_matrix_row_iter,
    solve_feature_matrix_row_iter_screen as _solve_feature_matrix_row_iter_screen,
    solve_feature_matrix_rows as _solve_feature_matrix_rows,
    solve_screen_batch_tasks as _solve_screen_batch_tasks,
)
from orthoglmm.solver_runner import (
    EXACT_RESPONSE_RESULT_CACHE as _EXACT_RESPONSE_RESULT_CACHE,
    exact_response_cache_key as _exact_response_cache_key,
    solve_for_feature_row as _solve_for_feature_row,
    solve_for_predictors as _solve_for_predictors,
    solve_response_pair as _solve_response_pair,
    solver_covariates_and_weights as _solver_covariates_and_weights,
    solver_pad_target as _solver_pad_target,
    use_pc_fallback as _use_pc_fallback,
)
from orthoglmm.solver_io import (
    AsyncProgressLogger,
    StreamingResultWriter,
    find_resume_checkpoint as _find_resume_checkpoint,
    load_resume_rows as _load_resume_rows,
    resolve_checkpoint_path as _resolve_checkpoint_path,
    write_checkpoint,
    write_solver_outputs,
)
from orthoglmm.solver_output import solver_result_row as _solver_result_row
from orthoglmm.solver_utils import find_optimal_rho


DEFAULT_STATS_NAME = "genome_wide_stats.csv"
DEFAULT_META_NAME = "solver_meta.json"
DEFAULT_SUMMARY_NAME = "solver_summary.json"


def slice_family_chunk(
    family_ids: list[str], counts: np.ndarray, chunk_index: int, n_chunks: int
) -> tuple[list[str], np.ndarray, int, int]:
    """Return the family/count slice assigned to a chunk."""

    n_families = len(family_ids)
    if n_chunks <= 1:
        return family_ids, counts, 0, n_families
    chunk_size = (n_families + n_chunks - 1) // n_chunks
    start = chunk_index * chunk_size
    end = min(start + chunk_size, n_families)
    return family_ids[start:end], counts[start:end], start, end


def run_on_tree(
    tree_path: Path,
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
):
    # Suppress taxon parsing to handle duplicate labels (alternative isoforms)
    t = dendropy.Tree.get(
        path=str(tree_path),
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )
    species_list = list(prep["species_list"])
    predictors = generate_predictors_from_tree(t, species_list)

    try:
        return _solve_for_predictors(
            orthogroup_id=tree_path.name.replace("_tree.txt", ""),
            predictors=predictors,
            prep=prep,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            rho=rho,
            pad_length=pad_length,
            predictor_source="tree",
            solver_backend=solver_backend,
            max_pql_dim=max_pql_dim,
            pql_iterations=pql_iterations,
            solver_maxiter=solver_maxiter,
            firth_policy=firth_policy,
            firth_max_iter=firth_max_iter,
            firth_tol=firth_tol,
        )
    except ValueError as e:
        # Skip orthogroups with only one class (all 0 or all 1 in phenotype)
        if "only one class" in str(e):
            import sys

            print(f"Skipping {tree_path.name}: {e}", file=sys.stderr)
            return []  # Return empty list - this orthogroup will be skipped
        raise


def _checkpoint_path_for_args(args: argparse.Namespace) -> Path | None:
    return _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None


def _apply_output_dir_defaults(args: argparse.Namespace) -> None:
    output_dir = getattr(args, "output_dir", None)
    if not output_dir:
        if not getattr(args, "out_summary", None):
            args.out_summary = str(Path(args.out_meta).with_name(DEFAULT_SUMMARY_NAME))
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "out_csv", DEFAULT_STATS_NAME) == DEFAULT_STATS_NAME:
        args.out_csv = str(out_dir / DEFAULT_STATS_NAME)
    if getattr(args, "out_meta", DEFAULT_META_NAME) == DEFAULT_META_NAME:
        args.out_meta = str(out_dir / DEFAULT_META_NAME)
    if not getattr(args, "out_summary", None):
        args.out_summary = str(out_dir / DEFAULT_SUMMARY_NAME)


def _record_input_window(
    args: argparse.Namespace, *, label: str, start: int, end: int, total: int
) -> None:
    args._input_window_label = label
    args._input_window_start = int(start)
    args._input_window_end = int(end)
    args._input_window_count = int(max(0, end - start))
    args._input_window_total = int(total)


def _log_store_chunk(
    args: argparse.Namespace,
    *,
    label: str,
    start: int,
    end: int,
    total: int,
) -> None:
    _record_input_window(args, label=label, start=start, end=end, total=total)
    if args.n_chunks <= 1:
        return
    print(
        f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
        f"{label} {start}-{end - 1} ({max(0, end - start)} total)",
        flush=False,
    )


def _run_count_matrix_store(
    *,
    store: MatrixStore,
    mode: str,
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    solve_func,
    progress_logger: AsyncProgressLogger | None,
    output_writer: StreamingResultWriter | None,
) -> tuple[list[dict], int]:
    n_families = store.n_rows
    start, end = store.chunk_bounds(args.chunk_index, args.n_chunks)
    _log_store_chunk(args, label="OGs", start=start, end=end, total=n_families)
    args._matrix_store_mode = mode
    rows = _solve_count_matrix_row_iter(
        matrix_rows=store.iter_rows(row_start=start, row_end=end),
        n_families=n_families,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=_checkpoint_path_for_args(args),
        solve_func=solve_func,
        progress_logger=progress_logger,
        output_writer=output_writer,
    )
    return rows, n_families


def run_count_matrix(
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    *,
    solve_func=_solve_for_predictors,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
) -> tuple[list[dict], int]:
    """Run solver on a count matrix and return rows plus matrix family count."""

    if getattr(args, "build_matrix_cache", False):
        if not getattr(args, "matrix_cache", None):
            raise ValueError("--build-matrix-cache requires --matrix-cache")
        build_matrix_cache(
            args.count_matrix,
            args.matrix_cache,
            prep["species_list"],
            sep=args.count_matrix_sep,
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type="orthogroup",
            matrix_kind="count",
            layout=getattr(args, "matrix_cache_layout", "dense"),
        )
    if getattr(args, "matrix_cache", None):
        return _run_count_matrix_store(
            store=MatrixStore(
                cache_path=args.matrix_cache,
                species_list=prep["species_list"],
                chunksize=getattr(args, "matrix_read_batch_size", 20000),
                default_feature_type="orthogroup",
            ),
            mode="cache",
            args=args,
            prep=prep,
            rho=rho,
            solve_func=solve_func,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )

    if getattr(args, "count_matrix_stream", True):
        return _run_count_matrix_store(
            store=MatrixStore(
                matrix_path=args.count_matrix,
                species_list=prep["species_list"],
                sep=args.count_matrix_sep,
                chunksize=getattr(args, "matrix_read_batch_size", 20000),
                default_feature_type="orthogroup",
            ),
            mode="stream",
            args=args,
            prep=prep,
            rho=rho,
            solve_func=solve_func,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )

    family_ids, counts = load_count_matrix(
        args.count_matrix, prep["species_list"], sep=args.count_matrix_sep
    )
    n_families = len(family_ids)
    if args.n_chunks > 1:
        family_ids, counts, start, end = slice_family_chunk(
            family_ids, counts, args.chunk_index, args.n_chunks
        )
    else:
        start, end = 0, n_families
    _record_input_window(
        args, label="OGs", start=start, end=end, total=n_families
    )
    if args.n_chunks > 1:
        print(
            f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
            f"OGs {start}-{end - 1} ({len(family_ids)} total)",
            flush=False,
        )
    checkpoint_path = (
        _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
    )
    rows = _solve_count_matrix_rows(
        family_ids=family_ids,
        counts=counts,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=checkpoint_path,
        solve_func=solve_func,
        progress_logger=progress_logger,
    )
    return rows, n_families


def _feature_paths_from_orthofinder(
    args: argparse.Namespace, prep: dict
) -> dict[str, str]:
    bundle = load_orthofinder_features(
        args.orthofinder_results,
        list(prep["species_list"]),
        include_orthogroups=bool(args.include_orthogroups),
        include_hogs=bool(args.include_hogs),
        include_duplications=bool(args.include_duplications),
        include_xenologs=bool(args.include_xenologs),
        hog_prune_similarity=float(args.hog_prune_similarity),
        hog_max_per_parent=int(args.hog_max_per_parent),
        hog_levels=args.hog_levels,
    )
    return write_feature_bundle(
        bundle,
        Path(args.out_csv).parent,
        prefix="orthofinder_features",
        source={
            "orthofinder_results": args.orthofinder_results,
            "include_orthogroups": bool(args.include_orthogroups),
            "include_hogs": bool(args.include_hogs),
            "include_duplications": bool(args.include_duplications),
            "include_xenologs": bool(args.include_xenologs),
            "hog_prune_similarity": float(args.hog_prune_similarity),
            "hog_max_per_parent": int(args.hog_max_per_parent),
            "hog_levels": args.hog_levels,
        },
    )


class _FeatureCompatRow:
    def __init__(self, row) -> None:
        self.feature_id = row.row_id
        self.counts = row.counts
        self.metadata = row.metadata
        self.row_index = row.row_index


def _feature_rows_from_store(store: MatrixStore, *, start: int, end: int):
    for row in store.iter_rows(row_start=start, row_end=end):
        yield _FeatureCompatRow(row)


def _run_feature_matrix_store(
    *,
    store: MatrixStore,
    mode: str,
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    progress_logger: AsyncProgressLogger | None,
    output_writer: StreamingResultWriter | None,
) -> tuple[list[dict], int]:
    n_features = store.n_rows
    start, end = store.chunk_bounds(args.chunk_index, args.n_chunks)
    _log_store_chunk(args, label="features", start=start, end=end, total=n_features)
    args._feature_matrix_load_mode = mode
    args._matrix_store_mode = mode
    rows = _solve_feature_matrix_row_iter(
        feature_rows=_feature_rows_from_store(store, start=start, end=end),
        n_features=n_features,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=_checkpoint_path_for_args(args),
        progress_logger=progress_logger,
        output_writer=output_writer,
        solve_feature_func=_solve_for_feature_row,
    )
    return rows, n_features


def _build_feature_matrix_cache_if_requested(
    args: argparse.Namespace,
    prep: dict,
    *,
    feature_matrix: str,
    feature_metadata: str | None,
) -> None:
    if not getattr(args, "build_matrix_cache", False):
        return
    if not getattr(args, "matrix_cache", None):
        raise ValueError("--build-matrix-cache requires --matrix-cache")
    build_matrix_cache(
        feature_matrix,
        args.matrix_cache,
        prep["species_list"],
        metadata_path=feature_metadata,
        sep=args.feature_matrix_sep,
        chunksize=getattr(args, "matrix_read_batch_size", 20000),
        default_feature_type=getattr(args, "feature_type", "orthogroup"),
        matrix_kind="feature",
        layout=getattr(args, "matrix_cache_layout", "dense"),
    )


def _run_feature_matrix_stream(
    *,
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    feature_matrix: str,
    feature_metadata: str | None,
    progress_logger: AsyncProgressLogger | None,
    output_writer: StreamingResultWriter | None,
) -> tuple[list[dict], int]:
    n_features = count_feature_matrix_rows(feature_matrix)
    start, end = feature_chunk_bounds(n_features, args.chunk_index, args.n_chunks)
    _log_store_chunk(args, label="features", start=start, end=end, total=n_features)
    args._feature_matrix_load_mode = "stream"
    rows = _solve_feature_matrix_row_iter(
        feature_rows=iter_feature_matrix_rows(
            feature_matrix,
            prep["species_list"],
            metadata_path=feature_metadata,
            sep=args.feature_matrix_sep,
            chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
            row_start=start,
            row_end=end,
        ),
        n_features=n_features,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=_checkpoint_path_for_args(args),
        progress_logger=progress_logger,
        output_writer=output_writer,
        solve_feature_func=_solve_for_feature_row,
    )
    return rows, n_features


def _run_feature_matrix_eager(
    *,
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    feature_matrix: str,
    feature_metadata: str | None,
    progress_logger: AsyncProgressLogger | None,
) -> tuple[list[dict], int]:
    feature_ids, counts, metadata_by_id = load_feature_bundle(
        feature_matrix,
        prep["species_list"],
        metadata_path=feature_metadata,
        sep=args.feature_matrix_sep,
    )
    args._feature_matrix_load_mode = "eager"
    n_features = len(feature_ids)
    if args.n_chunks > 1:
        feature_ids, counts, start, end = slice_family_chunk(
            feature_ids, counts, args.chunk_index, args.n_chunks
        )
    else:
        start, end = 0, n_features
    _log_store_chunk(args, label="features", start=start, end=end, total=n_features)
    rows = _solve_feature_matrix_rows(
        feature_ids=feature_ids,
        counts=counts,
        metadata_by_id=metadata_by_id,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=_checkpoint_path_for_args(args),
        progress_logger=progress_logger,
        solve_feature_func=_solve_for_feature_row,
    )
    return rows, n_features


def run_feature_matrix(
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    *,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
) -> tuple[list[dict], int, dict[str, str]]:
    """Run solver on a normalized feature matrix."""

    generated_paths: dict[str, str] = {}
    feature_matrix = args.feature_matrix
    feature_metadata = args.feature_metadata
    if getattr(args, "orthofinder_results", None):
        generated_paths = _feature_paths_from_orthofinder(args, prep)
        feature_matrix = generated_paths["feature_matrix"]
        feature_metadata = generated_paths["feature_metadata"]

    _build_feature_matrix_cache_if_requested(
        args,
        prep,
        feature_matrix=feature_matrix,
        feature_metadata=feature_metadata,
    )
    if getattr(args, "matrix_cache", None) and not getattr(
        args, "orthofinder_results", None
    ):
        rows, n_features = _run_feature_matrix_store(
            store=MatrixStore(
                cache_path=args.matrix_cache,
                species_list=prep["species_list"],
                chunksize=getattr(args, "matrix_read_batch_size", 20000),
                default_feature_type=getattr(args, "feature_type", "orthogroup"),
            ),
            mode="cache",
            args=args,
            prep=prep,
            rho=rho,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )
        return rows, n_features, generated_paths

    if not getattr(args, "orthofinder_results", None):
        rows, n_features = _run_feature_matrix_stream(
            args=args,
            prep=prep,
            rho=rho,
            feature_matrix=feature_matrix,
            feature_metadata=feature_metadata,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )
        return rows, n_features, generated_paths

    rows, n_features = _run_feature_matrix_eager(
        args=args,
        prep=prep,
        rho=rho,
        feature_matrix=feature_matrix,
        feature_metadata=feature_metadata,
        progress_logger=progress_logger,
    )
    return rows, n_features, generated_paths


def _resolve_rho_blend(args: argparse.Namespace, prep: dict) -> float:
    rho = args.rho_blend
    if not args.auto_rho:
        return rho

    n = len(prep["phenotype"])
    pql_dim = n + 3
    solver_backend = getattr(args, "solver_backend", "auto")
    max_pql_dim = int(getattr(args, "max_pql_dim", 512))
    scalable_backend = solver_backend in {
        "pc_ridge",
        "ridge",
        "pc_score",
        "reverse_score",
    }
    auto_uses_scalable_backend = (
        solver_backend == "auto" and max_pql_dim > 0 and pql_dim > max_pql_dim
    )
    if scalable_backend or auto_uses_scalable_backend:
        print(
            "Auto-rho: skipped dense tuning because scalable solver backend is active"
        )
        return rho

    rho_opt = find_optimal_rho(prep["phylo_cov"], target_neff=args.neff_threshold)
    rho = min(1.0, rho_opt + 0.05)
    print(f"Auto-rho: optimal={rho_opt:.4f}, using={rho:.4f} (with +0.05 margin)")
    return rho


def _run_solver_inputs(args: argparse.Namespace, prep: dict, rho: float) -> tuple[
    list[dict],
    list[Path],
    int,
    dict[str, str],
    StreamingResultWriter | None,
    bool,
]:
    all_rows: list[dict] = []
    tree_paths: list[Path] = []
    n_families = 0
    feature_paths: dict[str, str] = {}
    output_writer = None
    streamed_output = False
    if getattr(args, "count_matrix", None):
        output_writer = StreamingResultWriter(
            Path(args.out_csv),
            args.out_format,
            batch_size=getattr(args, "matrix_read_batch_size", 20000),
        )
        all_rows, n_families = run_count_matrix(
            args, prep, rho, output_writer=output_writer
        )
        streamed_output = True
    elif getattr(args, "feature_matrix", None) or getattr(
        args, "orthofinder_results", None
    ):
        if getattr(args, "feature_matrix", None) and not getattr(
            args, "orthofinder_results", None
        ):
            output_writer = StreamingResultWriter(
                Path(args.out_csv),
                args.out_format,
                batch_size=getattr(args, "matrix_read_batch_size", 20000),
            )
        all_rows, n_families, feature_paths = run_feature_matrix(
            args, prep, rho, output_writer=output_writer
        )
        streamed_output = output_writer is not None
    else:
        tree_paths = tree_paths_from_args(args)
        _record_input_window(
            args, label="gene_trees", start=0, end=len(tree_paths), total=len(tree_paths)
        )
        for p in tree_paths:
            all_rows.extend(
                run_on_tree(
                    p,
                    prep,
                    args.ridge_lambda,
                    args.neff_threshold,
                    rho,
                    args.pad_length,
                    args.solver_backend,
                    args.max_pql_dim,
                    getattr(args, "pql_iterations", 3),
                    getattr(args, "solver_maxiter", 1000),
                    getattr(args, "firth_policy", "always"),
                    getattr(args, "firth_max_iter", 25),
                    getattr(args, "firth_tol", 1e-5),
                )
            )
    return (
        all_rows,
        tree_paths,
        n_families,
        feature_paths,
        output_writer,
        streamed_output,
    )


def _write_solver_results(
    *,
    args: argparse.Namespace,
    rho: float,
    all_rows: list[dict],
    tree_paths: list[Path],
    n_families: int,
    feature_paths: dict[str, str],
    output_writer: StreamingResultWriter | None,
    streamed_output: bool,
) -> tuple[list[str], int, dict]:
    out_csv = Path(args.out_csv)
    if output_writer is not None:
        if output_writer.rows_written == 0 and all_rows:
            output_writer.append(all_rows)
        written = output_writer.close()
        n_output_rows = output_writer.rows_written
    else:
        df = pd.DataFrame(all_rows)
        written = write_solver_outputs(df, out_csv, args.out_format)
        n_output_rows = len(all_rows)
    meta = build_solver_meta(tree_paths, n_families, args, rho)
    meta["result_write_mode"] = "stream" if streamed_output else "eager"
    if feature_paths:
        meta.update(feature_paths)
    Path(args.out_meta).write_text(json.dumps(meta, indent=2))
    return written, n_output_rows, meta


def _read_solver_result_frame(written: list[str]) -> pd.DataFrame:
    for path in written:
        result_path = Path(path)
        if result_path.suffix.lower() == ".csv":
            return pd.read_csv(result_path)
    for path in written:
        result_path = Path(path)
        if result_path.suffix.lower() == ".parquet":
            return pd.read_parquet(result_path)
    return pd.DataFrame()


def _value_counts(df: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in df.columns:
        return {}
    counts = df[column].astype(str).value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def _finite_numeric_summary(df: pd.DataFrame, column: str) -> dict[str, int | float | None]:
    if column not in df.columns:
        return {"finite": 0, "min": None, "max": None}
    values = pd.to_numeric(df[column], errors="coerce")
    finite = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
    if not finite.any():
        return {"finite": 0, "min": None, "max": None}
    finite_values = values[finite]
    return {
        "finite": int(finite.sum()),
        "min": float(finite_values.min()),
        "max": float(finite_values.max()),
    }


def _solver_input_kind(args: argparse.Namespace) -> str:
    if getattr(args, "orthofinder_results", None):
        return "orthofinder_results"
    if getattr(args, "feature_matrix", None):
        return "feature_matrix"
    if getattr(args, "count_matrix", None):
        return "count_matrix"
    if getattr(args, "gene_tree_list", None):
        return "gene_tree_list"
    return "gene_tree_glob"


def _build_solver_summary(
    *,
    args: argparse.Namespace,
    written: list[str],
    n_output_rows: int,
    meta: dict,
    runtime: dict[str, object] | None = None,
) -> dict[str, object]:
    df = _read_solver_result_frame(written)
    id_column = "orthogroup_id" if "orthogroup_id" in df.columns else None
    feature_count = int(df[id_column].nunique()) if id_column else 0
    input_window = meta.get("input_window") or {}
    payload: dict[str, object] = {
        "stage": "solver",
        "input": {
            "kind": _solver_input_kind(args),
            "features_total": int(
                input_window.get(
                    "total", meta.get("families_matrix") or meta.get("gene_trees") or 0
                )
            ),
            "features_assigned_to_chunk": int(input_window.get("count", feature_count)),
            "chunk_index": int(getattr(args, "chunk_index", 0)),
            "n_chunks": int(getattr(args, "n_chunks", 1)),
            "window": input_window,
        },
        "outputs": {
            "stats": written,
            "meta": str(args.out_meta),
            "summary": str(args.out_summary),
        },
        "results": {
            "row_count": int(n_output_rows),
            "feature_count": feature_count,
            "test_mode_counts": _value_counts(df, "test_mode"),
            "convergence_status_counts": _value_counts(df, "convergence_status"),
            "solver_backend_counts": _value_counts(df, "solver_backend"),
            "z_score": _finite_numeric_summary(df, "z_score"),
            "p_value": _finite_numeric_summary(df, "p_value"),
            "p_val": _finite_numeric_summary(df, "p_val"),
        },
        "solver": {
            "backend": getattr(args, "solver_backend", "auto"),
            "ridge_lambda": float(args.ridge_lambda),
            "neff_threshold": float(args.neff_threshold),
            "rho_blend": float(meta.get("rho_blend", 0.0)),
            "auto_rho": bool(getattr(args, "auto_rho", False)),
        },
    }
    if runtime is not None:
        payload["runtime"] = runtime
    return payload


def _write_solver_summary(
    *,
    args: argparse.Namespace,
    written: list[str],
    n_output_rows: int,
    meta: dict,
    runtime: dict[str, object] | None = None,
) -> Path:
    summary_path = Path(args.out_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_solver_summary(
        args=args,
        written=written,
        n_output_rows=n_output_rows,
        meta=meta,
        runtime=runtime,
    )
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return summary_path


def _write_solver_provenance(
    *,
    args: argparse.Namespace,
    repo_root: Path,
    written: list[str],
    feature_paths: dict[str, str],
    meta: dict,
    summary_path: Path,
) -> None:
    input_paths = solver_input_paths(args)
    output_paths = written + [args.out_meta, str(summary_path)] + list(
        feature_paths.values()
    )
    if args.checkpoint_every > 0:
        ckpt = _resolve_checkpoint_path(args)
        if ckpt.exists():
            output_paths.append(str(ckpt))
    write_provenance(
        Path(args.out_meta).with_name(Path(args.out_meta).stem + "_provenance.json"),
        repo_root=repo_root,
        argv=sys.argv,
        inputs=input_paths,
        outputs=output_paths,
        extra={"stage": "run_ridge_solver", "meta": meta},
    )


def main(args: argparse.Namespace) -> None:
    started_at = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    _apply_output_dir_defaults(args)
    prep = load_prep_bundle(args.prep_npz)
    validate_prep_bundle(prep)

    rho = _resolve_rho_blend(args, prep)
    (
        all_rows,
        tree_paths,
        n_families,
        feature_paths,
        output_writer,
        streamed_output,
    ) = _run_solver_inputs(args, prep, rho)
    written, n_output_rows, meta = _write_solver_results(
        args=args,
        rho=rho,
        all_rows=all_rows,
        tree_paths=tree_paths,
        n_families=n_families,
        feature_paths=feature_paths,
        output_writer=output_writer,
        streamed_output=streamed_output,
    )
    summary_path = _write_solver_summary(
        args=args,
        written=written,
        n_output_rows=n_output_rows,
        meta=meta,
        runtime=process_runtime_summary(time.time() - started_at),
    )
    _write_solver_provenance(
        args=args,
        repo_root=repo_root,
        written=written,
        feature_paths=feature_paths,
        meta=meta,
        summary_path=summary_path,
    )
    out_csv = Path(args.out_csv)
    target_desc = ", ".join(written) if written else str(out_csv)
    print(f"Wrote {target_desc} ({n_output_rows} rows)")
    print(f"Wrote solver summary: {summary_path}")


if __name__ == "__main__":
    import io
    import os
    import sys

    # Use line-buffered stdout: avoids blocking on WekaFS I/O stalls (flush=True blocks
    # indefinitely when the filesystem is unresponsive; buffered writes coalesce I/O).
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)
    import jax

    _jax_cache = os.path.expanduser("~/.jax_cache")
    os.makedirs(_jax_cache, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", _jax_cache)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)
    print(f"[solver] JAX persistent cache: {_jax_cache}")
    main(build_parser().parse_args())
