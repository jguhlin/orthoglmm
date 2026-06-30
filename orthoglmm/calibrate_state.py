"""State and compatibility helpers for solver-null calibration."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from orthoglmm.feature_matrix import is_presence_mode
from orthoglmm.provenance import hash_jsonable


def _array_sha256(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.dtype.str.encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def selected_predictor_fingerprint(
    predictor_map: dict[str, object],
    selected_ogs: list[str],
) -> str:
    payload = {}
    for og_id in sorted(set(selected_ogs)):
        if og_id not in predictor_map:
            continue
        pred = predictor_map[og_id]
        if isinstance(pred, tuple):
            payload[og_id] = {
                "presence": _array_sha256(pred[0]),
                "copy_number": _array_sha256(pred[1]),
            }
        else:
            payload[og_id] = {"counts": _array_sha256(np.asarray(pred, float))}
    return hash_jsonable(payload)


def clade_blocks_payload(
    clade_blocks: list[np.ndarray] | None,
) -> list[list[int]] | None:
    if clade_blocks is None:
        return None
    return [
        list(map(int, np.asarray(block, dtype=int).tolist())) for block in clade_blocks
    ]


def selected_ogs_for_settings_hash(state: dict) -> list[str]:
    if state["resolved_binning"] == "global":
        return list(state.get("selected_ogs", []))
    return [
        og_id
        for by_bin in state.get("selected_by_mode", {}).values()
        for og_ids in by_bin.values()
        for og_id in og_ids
    ]


def solver_settings_payload(
    *,
    args,
    state: dict,
    predictor_map: dict[str, tuple[np.ndarray, np.ndarray]],
    clade_blocks: list[np.ndarray] | None,
    resolved_scheme: str,
    resolved_binning: str,
) -> dict[str, object]:
    selected_for_hash = selected_ogs_for_settings_hash(state)
    return {
        "version": 2,
        "calibration_backend": "solver_permutation",
        "resolved_scheme": resolved_scheme,
        "requested_scheme": args.solver_null_scheme,
        "resolved_binning": resolved_binning,
        "requested_binning": args.solver_null_binning,
        "solver_null_ogs": args.solver_null_ogs,
        "solver_null_perms": args.solver_null_perms,
        "solver_null_pool_plan_hash": state.get("solver_null_pool_plan_hash"),
        "solver_presence_bins": args.solver_presence_bins,
        "solver_copy_bins": args.solver_copy_bins,
        "solver_reps_per_bin": args.solver_reps_per_bin,
        "solver_representative_min_raw_p": args.solver_representative_min_raw_p,
        "add_pval_fields": bool(getattr(args, "add_pval_fields", False)),
        "clade_blocks": clade_blocks_payload(clade_blocks),
        "clade_blocks_target": args.clade_blocks,
        "seed": args.seed,
        "rho_blend": args.rho_blend,
        "ridge_lambda": args.ridge_lambda,
        "neff_threshold": args.neff_threshold,
        "solver_backend": getattr(args, "solver_backend", "auto"),
        "max_pql_dim": int(getattr(args, "max_pql_dim", 512)),
        "pql_iterations": int(getattr(args, "pql_iterations", 3)),
        "solver_maxiter": int(getattr(args, "solver_maxiter", 1000)),
        "firth_policy": str(getattr(args, "firth_policy", "always")),
        "firth_max_iter": int(getattr(args, "firth_max_iter", 25)),
        "firth_tol": float(getattr(args, "firth_tol", 1e-5)),
        "pad_length": state["pad_length"],
        "bridge_scale": args.bridge_scale,
        "bridge_r2_disable": args.bridge_r2_disable,
        "selected_ogs": state.get("selected_ogs"),
        "selected_by_mode": state.get("selected_by_mode"),
        "selected_predictor_fingerprint": selected_predictor_fingerprint(
            predictor_map, selected_for_hash
        ),
    }


def solver_compatibility_payload(
    settings_payload: dict[str, object],
) -> dict[str, object]:
    """Settings that must match for independent null shards to be pooled."""

    payload = dict(settings_payload)
    for key in [
        "solver_null_perms",
        "solver_null_pool_plan_hash",
        "seed",
        "add_pval_fields",
    ]:
        payload.pop(key, None)
    payload["compatibility_version"] = 1
    return payload


def load_solver_null_pool_plan_payload(path: str | Path | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_solver_null_pool_plan(path: str | Path | None) -> dict[str, int]:
    payload = load_solver_null_pool_plan_payload(path)
    if not payload:
        return {}
    raw_pools = payload.get("pools", payload)
    if not isinstance(raw_pools, dict):
        raise ValueError("--solver-null-pool-plan must contain a pools object")
    plan: dict[str, int] = {}
    for key, value in raw_pools.items():
        if isinstance(value, dict):
            n_perms = value.get("additional_perms", value.get("perms", 0))
        else:
            n_perms = value
        try:
            n_int = int(n_perms)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid null-pool permutation count for {key}") from exc
        if n_int > 0:
            plan[str(key)] = n_int
    if not plan:
        raise ValueError("--solver-null-pool-plan did not request any positive pools")
    return plan


def mode_uses_global_solver_pool(resolved_binning: str, mode_name: str) -> bool:
    return resolved_binning == "global" or (
        resolved_binning == "hybrid" and not is_presence_mode(mode_name)
    )


def pool_key_for_solver_task(state: dict, task: dict[str, object]) -> str:
    mode_name = str(task["mode"])
    bin_id = str(task["bin_id"])
    if mode_uses_global_solver_pool(str(state["resolved_binning"]), mode_name):
        return f"{mode_name}:global"
    return f"{mode_name}:{bin_id}"


def task_allowed_by_pool_plan(state: dict, task: dict[str, object]) -> bool:
    pool_plan = state.get("solver_null_pool_plan") or {}
    if not pool_plan:
        return True
    pool_key = pool_key_for_solver_task(state, task)
    n_perms = int(pool_plan.get(pool_key, 0))
    return n_perms > 0 and int(task.get("perm_index", -1)) < n_perms


def solver_apply_expected_hashes(args, state: dict) -> set[str]:
    """Return acceptable null-shard hashes for solver-null apply mode."""

    hashes = {str(state["settings_hash"])}
    if bool(getattr(args, "add_pval_fields", False)):
        legacy_args = copy.copy(args)
        legacy_args.add_pval_fields = False
        legacy_payload = solver_settings_payload(
            args=legacy_args,
            state=state,
            predictor_map=state["predictor_map"],
            clade_blocks=state.get("clade_blocks"),
            resolved_scheme=str(state["resolved_scheme"]),
            resolved_binning=str(state["resolved_binning"]),
        )
        hashes.add(str(hash_jsonable(legacy_payload)))

    if state.get("resolved_binning") != "hybrid":
        return hashes

    matched_args = copy.copy(args)
    matched_args.solver_null_binning = "matched"
    matched_state = dict(state)
    matched_state["resolved_binning"] = "matched"
    matched_payload = solver_settings_payload(
        args=matched_args,
        state=matched_state,
        predictor_map=state["predictor_map"],
        clade_blocks=state.get("clade_blocks"),
        resolved_scheme=str(state["resolved_scheme"]),
        resolved_binning="matched",
    )
    hashes.add(str(hash_jsonable(matched_payload)))
    if bool(getattr(args, "add_pval_fields", False)):
        legacy_matched_args = copy.copy(matched_args)
        legacy_matched_args.add_pval_fields = False
        legacy_matched_payload = solver_settings_payload(
            args=legacy_matched_args,
            state=matched_state,
            predictor_map=state["predictor_map"],
            clade_blocks=state.get("clade_blocks"),
            resolved_scheme=str(state["resolved_scheme"]),
            resolved_binning="matched",
        )
        hashes.add(str(hash_jsonable(legacy_matched_payload)))
    return hashes


def solver_apply_expected_compatibility_hashes(args, state: dict) -> set[str]:
    hashes = {str(state["compatibility_hash"])}
    if state.get("resolved_binning") != "hybrid":
        return hashes

    matched_args = copy.copy(args)
    matched_args.solver_null_binning = "matched"
    matched_state = dict(state)
    matched_state["resolved_binning"] = "matched"
    matched_payload = solver_settings_payload(
        args=matched_args,
        state=matched_state,
        predictor_map=state["predictor_map"],
        clade_blocks=state.get("clade_blocks"),
        resolved_scheme=str(state["resolved_scheme"]),
        resolved_binning="matched",
    )
    hashes.add(str(hash_jsonable(solver_compatibility_payload(matched_payload))))
    return hashes
