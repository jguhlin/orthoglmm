"""Feature-matrix scan command helpers for orthoglmm.tools."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _load_run_ridge_solver_module():
    import importlib.util as importlib_util

    name = "orthoglmm_run_ridge_solver_script"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_ridge_solver.py"
    )
    spec = importlib_util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {script_path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _scan_feature_metadata_path(args: argparse.Namespace) -> str | None:
    return args.feature_metadata


def _append_value_arg(
    argv: list[str],
    flag: str,
    value: object,
) -> None:
    if value is None:
        return
    argv.extend([flag, str(value)])


def _append_truthy_arg(argv: list[str], flag: str, value: object) -> None:
    if value:
        _append_value_arg(argv, flag, value)


def _scan_base_argv(args: argparse.Namespace) -> list[str]:
    feature_metadata = _scan_feature_metadata_path(args)
    argv = [
        "--prep-npz",
        args.prep_npz,
        "--feature-matrix",
        args.feature_matrix,
        "--feature-matrix-sep",
        args.feature_matrix_sep,
        "--ridge-lambda",
        str(args.ridge_lambda),
        "--neff-threshold",
        str(args.neff_threshold),
        "--rho-blend",
        str(args.rho_blend),
        "--pad-length",
        str(args.pad_length),
        "--chunk-index",
        str(args.chunk_index),
        "--n-chunks",
        str(args.n_chunks),
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--out-format",
        args.out_format,
        "--out-csv",
        args.out_csv,
        "--out-meta",
        args.out_meta,
    ]
    _append_truthy_arg(argv, "--feature-metadata", feature_metadata)
    _append_truthy_arg(argv, "--feature-type", args.feature_type)
    _append_truthy_arg(
        argv,
        "--feature-matrix-read-chunksize",
        args.feature_matrix_read_chunksize,
    )
    return argv


def _extend_scan_matrix_argv(argv: list[str], args: argparse.Namespace) -> None:
    _append_truthy_arg(argv, "--matrix-cache", args.matrix_cache)
    if args.build_matrix_cache:
        argv.append("--build-matrix-cache")
    _append_truthy_arg(argv, "--matrix-read-batch-size", args.matrix_read_batch_size)
    _append_truthy_arg(argv, "--matrix-cache-layout", args.matrix_cache_layout)


def _extend_scan_solver_argv(argv: list[str], args: argparse.Namespace) -> None:
    _append_truthy_arg(argv, "--solver-backend", args.solver_backend)
    _append_value_arg(argv, "--max-pql-dim", args.max_pql_dim)
    _append_value_arg(argv, "--screen-batch-size", args.screen_batch_size)
    _append_value_arg(argv, "--pql-iterations", args.pql_iterations)
    _append_value_arg(argv, "--solver-maxiter", args.solver_maxiter)
    _append_truthy_arg(argv, "--firth-policy", args.firth_policy)
    _append_value_arg(argv, "--firth-max-iter", args.firth_max_iter)
    _append_value_arg(argv, "--firth-tol", args.firth_tol)
    if args.auto_rho:
        argv.append("--auto-rho")


def _extend_scan_resume_argv(argv: list[str], args: argparse.Namespace) -> None:
    if args.resume:
        argv.append("--resume")
    _append_truthy_arg(argv, "--checkpoint-path", args.checkpoint_path)


def _scan_solver_argv(args: argparse.Namespace) -> list[str]:
    argv = _scan_base_argv(args)
    _extend_scan_matrix_argv(argv, args)
    _extend_scan_solver_argv(argv, args)
    _extend_scan_resume_argv(argv, args)
    return argv


def cmd_scan(args: argparse.Namespace) -> None:
    solver = _load_run_ridge_solver_module()
    argv = _scan_solver_argv(args)
    if args.dry_run:
        print("Dry run: would run ridge solver")
        print(" ".join(argv))
        return
    solver.main(solver.build_parser().parse_args(argv))
