"""Configuration and path helpers for solver runs."""

from __future__ import annotations

import glob
from pathlib import Path


def is_screen_backend(solver_backend: str) -> bool:
    return str(solver_backend) in {"reverse_score", "pc_score"}


def solver_backend_kwargs(args, *, solver_backend: str | None = None) -> dict[str, object]:
    return {
        "solver_backend": (
            solver_backend
            if solver_backend is not None
            else getattr(args, "solver_backend", "auto")
        ),
        "max_pql_dim": getattr(args, "max_pql_dim", 512),
        "pql_iterations": getattr(args, "pql_iterations", 3),
        "solver_maxiter": getattr(args, "solver_maxiter", 1000),
        "firth_policy": getattr(args, "firth_policy", "always"),
        "firth_max_iter": getattr(args, "firth_max_iter", 25),
        "firth_tol": getattr(args, "firth_tol", 1e-5),
    }


def tree_paths_from_args(args) -> list[Path]:
    """Resolve gene tree paths from --gene-tree-list or --gene-tree-glob."""

    if args.gene_tree_list:
        with open(args.gene_tree_list, "r", encoding="utf-8") as fh:
            entries = [line.strip() for line in fh if line.strip()]
        tree_paths = [Path(entry) for entry in entries]
    else:
        tree_paths = sorted([Path(p) for p in glob.glob(args.gene_tree_glob)])
    if not tree_paths:
        raise ValueError(
            "No gene tree files found. Check --gene-tree-glob/--gene-tree-list inputs."
        )
    return tree_paths


def build_solver_meta(
    tree_paths: list[Path], n_families: int, args, rho: float
) -> dict:
    meta = {
        "gene_trees": len(tree_paths),
        "families_matrix": int(n_families),
        "ridge_lambda": args.ridge_lambda,
        "neff_threshold": args.neff_threshold,
        "rho_blend": rho,
        "auto_rho": args.auto_rho,
        "chunk_index": int(getattr(args, "chunk_index", 0)),
        "n_chunks": int(getattr(args, "n_chunks", 1)),
    }
    if getattr(args, "output_dir", None):
        meta["output_dir"] = str(getattr(args, "output_dir"))
    if getattr(args, "_input_window_label", None):
        meta["input_window"] = {
            "label": str(args._input_window_label),
            "start": int(args._input_window_start),
            "end": int(args._input_window_end),
            "count": int(args._input_window_count),
            "total": int(args._input_window_total),
        }
    if hasattr(args, "solver_backend"):
        meta["solver_backend"] = getattr(args, "solver_backend", "auto")
        meta["max_pql_dim"] = int(getattr(args, "max_pql_dim", 512))
        meta["pql_iterations"] = int(getattr(args, "pql_iterations", 3))
        meta["solver_maxiter"] = int(getattr(args, "solver_maxiter", 1000))
        meta["firth_policy"] = str(getattr(args, "firth_policy", "always"))
        meta["firth_max_iter"] = int(getattr(args, "firth_max_iter", 25))
        meta["firth_tol"] = float(getattr(args, "firth_tol", 1e-5))
        if is_screen_backend(getattr(args, "solver_backend", "auto")):
            meta["screen_batch_size"] = int(getattr(args, "screen_batch_size", 200))
    if getattr(args, "_feature_matrix_load_mode", None):
        meta["feature_matrix_load_mode"] = args._feature_matrix_load_mode
        meta["feature_matrix_read_chunksize"] = int(
            getattr(args, "feature_matrix_read_chunksize", 20000)
        )
    if getattr(args, "_matrix_store_mode", None):
        meta["matrix_store_mode"] = args._matrix_store_mode
        meta["matrix_read_batch_size"] = int(
            getattr(args, "matrix_read_batch_size", 20000)
        )
        if getattr(args, "matrix_cache", None):
            meta["matrix_cache"] = args.matrix_cache
        meta["matrix_cache_layout"] = getattr(args, "matrix_cache_layout", "dense")
    return meta


def solver_input_paths(args) -> list[str | Path]:
    input_paths: list[str | Path] = [args.prep_npz]
    if args.count_matrix:
        input_paths.append(args.count_matrix)
    elif getattr(args, "feature_matrix", None):
        input_paths.append(args.feature_matrix)
        if getattr(args, "feature_metadata", None):
            input_paths.append(args.feature_metadata)
    elif getattr(args, "orthofinder_results", None):
        input_paths.append(args.orthofinder_results)
    elif args.gene_tree_list:
        input_paths.append(args.gene_tree_list)
    else:
        input_paths.append(args.gene_tree_glob)
    return input_paths
