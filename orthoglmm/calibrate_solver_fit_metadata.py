"""Metadata and signature helpers for solver-null fit shards."""

from __future__ import annotations

from collections import Counter

import numpy as np

from orthoglmm.calibrate_state import _array_sha256
from orthoglmm.provenance import hash_jsonable


def optional_array_sha256(value: object) -> str | None:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return "empty"
    return _array_sha256(arr)


def solver_null_fit_metadata(
    *,
    state: dict,
    total_task_count: int,
    selected_task_count: int,
    finite_z: int,
    finite_by_mode: Counter[str],
    nonfinite_by_mode: Counter[str],
    error_by_mode: Counter[str],
    selected_by_mode: Counter[str],
    selected_by_bin: Counter[str],
    chunk_index: int | None = None,
    n_chunks: int | None = None,
    worker_info: dict[str, object] | None = None,
    dedup_enabled: bool = False,
    unique_signatures: int | None = None,
    expanded_rows: int | None = None,
    dedup_ratio: float | None = None,
    output_hash: str | None = None,
) -> dict[str, object]:
    return {
        "settings_hash": state["settings_hash"],
        "compatibility_hash": state.get("compatibility_hash"),
        "settings": state["settings_payload"],
        "compatibility_settings": state.get("compatibility_payload"),
        "chunk_index": chunk_index,
        "n_chunks": n_chunks,
        "task_count_total": total_task_count,
        "task_count_chunk": selected_task_count,
        "finite_z": finite_z,
        "finite_by_mode": dict(finite_by_mode),
        "nonfinite_by_mode": dict(nonfinite_by_mode),
        "error_by_mode": dict(error_by_mode),
        "selected_by_mode": dict(selected_by_mode),
        "selected_by_bin": dict(selected_by_bin),
        "worker": worker_info or {},
        "dedup_enabled": bool(dedup_enabled),
        "unique_signatures": unique_signatures,
        "expanded_rows": expanded_rows,
        "dedup_ratio": dedup_ratio,
        "output_hash_sha256": output_hash,
    }


def solver_null_response_signature(
    *,
    prep: dict,
    args,
    state: dict,
    task: dict[str, object],
) -> str:
    response = np.asarray(task["response"], dtype=float).reshape(-1)
    null_pheno = np.asarray(task["null_pheno"], dtype=float).reshape(-1)
    payload = {
        "version": 1,
        "settings_hash": state["settings_hash"],
        "mode": str(task["mode"]),
        "family": str(task["family"]),
        "calibration_bin": str(task["bin_id"]),
        "response_hash": _array_sha256(response),
        "species_mask_hash": _array_sha256(
            np.isfinite(response).astype(np.float64)
            * np.isfinite(null_pheno).astype(np.float64)
        ),
        "trait_hash": _array_sha256(null_pheno),
        "phylo_cov_hash": _array_sha256(np.asarray(prep["phylo_cov"], dtype=float)),
        "covariates_hash": optional_array_sha256(prep.get("covariates")),
        "pc_covariates_hash": optional_array_sha256(prep.get("pc_covariates")),
        "busco_hash": optional_array_sha256(prep.get("busco")),
        "weights_input_hash": hash_jsonable(
            {
                "trait_hash": _array_sha256(null_pheno),
                "phylo_cov_hash": _array_sha256(
                    np.asarray(prep["phylo_cov"], dtype=float)
                ),
                "bridge_scale": args.bridge_scale,
                "bridge_r2_disable": args.bridge_r2_disable,
            }
        ),
        "response_transform": "mode_response_raw",
        "solver_settings": {
            "ridge_lambda": args.ridge_lambda,
            "neff_threshold": args.neff_threshold,
            "rho_blend": args.rho_blend,
            "solver_backend": getattr(args, "solver_backend", "auto"),
            "max_pql_dim": int(getattr(args, "max_pql_dim", 512)),
            "pql_iterations": int(getattr(args, "pql_iterations", 3)),
            "solver_maxiter": int(getattr(args, "solver_maxiter", 1000)),
            "firth_policy": str(getattr(args, "firth_policy", "always")),
            "firth_max_iter": int(getattr(args, "firth_max_iter", 25)),
            "firth_tol": float(getattr(args, "firth_tol", 1e-5)),
            "pad_length": int(state["pad_length"]),
            "bridge_scale": args.bridge_scale,
            "bridge_r2_disable": args.bridge_r2_disable,
        },
    }
    return hash_jsonable(payload)
