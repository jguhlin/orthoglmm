"""Result assembly helpers for internal-node scans."""

from __future__ import annotations

import numpy as np

from orthoglmm.node_scan_types import GeneTreeScanData, NodeCandidate, NodeScanConfig


def node_solver_strategy(config: "NodeScanConfig") -> str:
    backend = str(config.node_solver_backend)
    firth = "firth" if bool(config.node_use_firth) else "no_firth"
    return f"{backend}_pql_{firth}_guard"


def empty_scan_result(summary: dict, include_null_rows: bool):
    if include_null_rows:
        return summary, [], [], []
    return summary, [], []


def disjoint_candidates(
    candidates: list[NodeCandidate], locked_masks: list[np.ndarray]
) -> list[NodeCandidate]:
    if not locked_masks:
        return candidates
    out: list[NodeCandidate] = []
    for cand in candidates:
        mask = cand.mask.astype(bool)
        if all(not np.any(mask & locked.astype(bool)) for locked in locked_masks):
            out.append(cand)
    return out


def selected_candidate_matrix(
    eligible_candidates: list[NodeCandidate],
    candidates: list[NodeCandidate],
    z_eligible: np.ndarray,
) -> np.ndarray:
    selected_ids = {cand.node_id for cand in candidates}
    selected_cols = [
        i for i, cand in enumerate(eligible_candidates) if cand.node_id in selected_ids
    ]
    return z_eligible[:, selected_cols]


def best_row_by_abs_z(rows: list[dict]) -> dict:
    return max(
        rows,
        key=lambda r: (
            abs(float(r["z_score"])) if np.isfinite(float(r["z_score"])) else -1.0
        ),
    )


def primary_null_rows(
    og_id: str,
    t_obs: float,
    null_indices: np.ndarray,
    null_stats: np.ndarray,
) -> list[dict]:
    return [
        {
            "orthogroup_id": og_id,
            "phase": "primary",
            "step": 1,
            "perm_index": int(perm_index),
            "t_null": float(t_null),
            "t_obs": float(t_obs),
        }
        for perm_index, t_null in zip(null_indices, null_stats)
    ]


def primary_summary(
    *,
    data: GeneTreeScanData,
    candidates: list[NodeCandidate],
    n_nodes_screened: int,
    t_obs: float,
    p_scan: float,
    best_row: dict,
    config: NodeScanConfig,
) -> dict:
    return {
        "orthogroup_id": data.og_id,
        "status": "ok",
        "n_carriers": int(data.carrier_indices.size),
        "n_nodes_eligible": int(len(data.eligible_candidates)),
        "n_nodes_screened": int(n_nodes_screened),
        "n_nodes_tested": int(len(candidates)),
        "t_obs": float(t_obs),
        "p_scan": float(p_scan),
        "best_node_id": best_row.get("node_id"),
        "best_node_z": best_row.get("z_score"),
        "best_node_beta": best_row.get("beta"),
        "best_node_n_in": best_row.get("n_in"),
        "best_node_p_in": best_row.get("p_in"),
        "best_node_p_out": best_row.get("p_out"),
        "null_perms": int(config.node_null_perms),
        "min_p_resolution": float(1.0 / (1.0 + int(config.node_null_perms))),
        "solver_strategy": node_solver_strategy(config),
        "node_solver_backend": str(config.node_solver_backend),
        "node_use_firth": bool(config.node_use_firth),
        "node_pql_iterations": int(config.node_pql_iterations),
        "node_solver_maxiter": int(config.node_solver_maxiter),
        "node_max_pql_dim": int(config.node_max_pql_dim),
        "node_screen_backend": str(config.node_screen_backend),
        "node_screen_topk": int(config.node_screen_topk),
    }
