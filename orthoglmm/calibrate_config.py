"""Configuration and input helpers for calibration workflows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.calibrate_solver_metadata import load_optional_solver_metadata
from orthoglmm.solver_utils import find_optimal_rho


SCALABLE_AUTO_RHO_BACKENDS = {
    "pc_ridge",
    "ridge",
    "pc_score",
    "reverse_score",
}


def ensure_test_mode_column(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the v1 ``test_mode`` column populated."""

    out = df.copy()
    if "test_mode" not in out.columns:
        if "test" in out.columns:
            out["test_mode"] = out["test"]
        else:
            out["test_mode"] = "presence_absence"
    return out


def _append_primary_input(
    input_paths: list[str | Path], args: argparse.Namespace, *, require_tree_glob: bool
) -> None:
    if getattr(args, "count_matrix", None):
        input_paths.append(args.count_matrix)
    elif getattr(args, "feature_matrix", None):
        input_paths.append(args.feature_matrix)
        if getattr(args, "feature_metadata", None):
            input_paths.append(args.feature_metadata)
    elif getattr(args, "solver_meta", None):
        input_paths.append(args.solver_meta)
    elif getattr(args, "gene_tree_list", None):
        input_paths.append(args.gene_tree_list)
    elif require_tree_glob or getattr(args, "gene_tree_glob", None):
        input_paths.append(args.gene_tree_glob)


def calibration_input_paths(args: argparse.Namespace) -> list[str | Path]:
    """Return source inputs that should be tracked in calibration provenance."""

    input_paths: list[str | Path] = [args.genome_wide, args.prep_npz]
    _append_primary_input(input_paths, args, require_tree_glob=False)
    input_paths.extend(getattr(args, "solver_null_input", None) or [])
    return input_paths


def solver_fit_input_paths(args: argparse.Namespace) -> list[str | Path]:
    """Return source inputs that should be tracked for solver-null fit jobs."""

    input_paths: list[str | Path] = [args.genome_wide, args.prep_npz]
    _append_primary_input(input_paths, args, require_tree_glob=True)
    if getattr(args, "solver_null_pool_plan", None):
        input_paths.append(args.solver_null_pool_plan)
    return input_paths


def auto_rho_skips_dense_tuning(args: argparse.Namespace, n_species: int) -> bool:
    solver_backend = getattr(args, "solver_backend", "auto")
    pql_dim = n_species + 3
    max_pql_dim = int(getattr(args, "max_pql_dim", 512))
    return solver_backend in SCALABLE_AUTO_RHO_BACKENDS or (
        solver_backend == "auto" and max_pql_dim > 0 and pql_dim > max_pql_dim
    )


def apply_auto_rho(args: argparse.Namespace, prep: dict) -> None:
    """Resolve ``--auto-rho`` in place from solver metadata or covariance."""

    if not args.auto_rho:
        return
    solver_meta = load_optional_solver_metadata(getattr(args, "solver_meta", None))
    if solver_meta is not None:
        if "rho_blend" not in solver_meta:
            raise ValueError(f"Solver metadata {args.solver_meta} is missing rho_blend")
        args.rho_blend = solver_meta["rho_blend"]
        print(f"Auto-rho: read rho={args.rho_blend:.4f} from {args.solver_meta}")
        return
    n = len(prep.get("phenotype", []))
    if auto_rho_skips_dense_tuning(args, n):
        print("Auto-rho: skipped dense tuning because scalable solver backend is active")
        return
    rho_opt = find_optimal_rho(
        np.asarray(prep["phylo_cov"], float), target_neff=args.neff_threshold
    )
    args.rho_blend = min(1.0, rho_opt + 0.05)
    print(
        f"Auto-rho: optimal={rho_opt:.4f}, using={args.rho_blend:.4f} (with +0.05 margin)"
    )


def _solver_meta_has_feature_matrix(args: argparse.Namespace) -> bool:
    meta = load_optional_solver_metadata(getattr(args, "solver_meta", None))
    return meta is not None and bool(meta.get("feature_matrix"))


def _has_solver_permutation_inputs(args: argparse.Namespace) -> bool:
    return any(
        [
            args.gene_tree_glob,
            args.gene_tree_list,
            args.count_matrix,
            getattr(args, "feature_matrix", None),
            _solver_meta_has_feature_matrix(args),
        ]
    )


def validate_solver_permutation_args(args: argparse.Namespace) -> None:
    """Validate inputs required by solver-permutation calibration."""

    if not _has_solver_permutation_inputs(args):
        raise ValueError(
            "solver-permutation calibration requires --gene-tree-glob/--gene-tree-list, "
            "--count-matrix, --feature-matrix, or solver_meta.json with feature_matrix"
        )
    if args.solver_null_perms <= 0:
        raise ValueError(
            "--solver-null-perms must be > 0 for solver-permutation calibration"
        )
    if (
        getattr(args, "solver_null_pool_plan", None)
        and not Path(args.solver_null_pool_plan).exists()
    ):
        raise ValueError(
            f"--solver-null-pool-plan not found: {args.solver_null_pool_plan}"
        )
    if int(getattr(args, "solver_null_workers", 1)) <= 0:
        raise ValueError("--solver-null-workers must be > 0")
    if int(getattr(args, "solver_null_n_chunks", 1)) <= 0:
        raise ValueError("--solver-null-n-chunks must be > 0")
