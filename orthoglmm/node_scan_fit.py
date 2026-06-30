"""Solver fit and row assembly helpers for internal-node scans."""

from __future__ import annotations

import numpy as np

from orthoglmm.node_scan_data import candidate_counts
from orthoglmm.node_scan_types import NodeCandidate, NodeScanConfig


def solver_options(config: NodeScanConfig) -> SolverOptions:
    from orthoglmm.solver_types import SolverOptions

    return SolverOptions(
        ridge_lambda=float(config.ridge_lambda),
        focal_ridge_lambda=float(config.focal_ridge_lambda),
        firth_ridge_lambda=float(config.focal_ridge_lambda),
        use_firth=bool(config.node_use_firth),
        pql_iterations=int(config.node_pql_iterations),
        maxiter=int(config.node_solver_maxiter),
        max_pql_dim=int(config.node_max_pql_dim),
        solver_backend=str(config.node_solver_backend),
    )


def fit_node_membership(
    z: np.ndarray,
    y_subset: np.ndarray,
    phylo_subset: np.ndarray,
    *,
    covariates: np.ndarray | None,
    weights: np.ndarray | None,
    config: NodeScanConfig,
) -> dict:
    from orthoglmm.solver_robust import solve_glmm_robust

    pad_target = (
        config.pad_length
        if config.pad_length and config.pad_length > 0
        else len(y_subset)
    )
    return solve_glmm_robust(
        np.asarray(z, dtype=float),
        np.asarray(y_subset, dtype=float),
        np.asarray(phylo_subset, dtype=float),
        covariates=covariates,
        weights=weights,
        family="bernoulli",
        ridge_lambda=float(config.ridge_lambda),
        neff_threshold=float(config.neff_threshold),
        options=solver_options(config),
        rho_blend=float(config.rho_blend),
        pad_to_n=int(pad_target),
        solver_backend=str(config.node_solver_backend),
    )


def _odds_ratio(beta_val: object) -> float:
    try:
        beta_float = float(beta_val)
    except (TypeError, ValueError):
        beta_float = float("nan")
    return float(np.exp(beta_float)) if np.isfinite(beta_float) else float("nan")


def _combined_covariates(
    covariates: np.ndarray | None, locked_matrix: np.ndarray | None
) -> np.ndarray | None:
    if locked_matrix is None or not locked_matrix.size:
        return covariates
    if covariates is None:
        return locked_matrix
    return np.column_stack([covariates, locked_matrix])


def _candidate_row(
    *,
    cand: NodeCandidate,
    focal: np.ndarray,
    y_subset: np.ndarray,
    fit_result: dict,
    screen_meta: dict[int, dict] | None,
) -> dict:
    z_beta = float(fit_result.get("z_beta", np.nan))
    p_in, p_out, q_in, q_out = candidate_counts(y_subset, focal.astype(bool))
    row = {
        "node_id": cand.node_id,
        "n_in": cand.n_in,
        "n_out": cand.n_out,
        "p_in": p_in,
        "p_out": p_out,
        "q_in": q_in,
        "q_out": q_out,
        "beta": fit_result.get("beta"),
        "se": fit_result.get("se_beta"),
        "z_score": z_beta,
        "wald_p": fit_result.get("wald_p"),
        "odds_ratio": _odds_ratio(fit_result.get("beta")),
        "converged": fit_result.get("converged"),
        "solver_method": fit_result.get("solver_method"),
        "solver_condition": fit_result.get("solver_condition"),
        "n_eff": fit_result.get("n_eff"),
        "node_species": ";".join(cand.species),
    }
    if screen_meta is not None:
        meta = screen_meta.get(cand.node_id, {})
        row.update(
            {
                "screen_beta": meta.get("screen_beta"),
                "screen_se": meta.get("screen_se"),
                "screen_z": meta.get("screen_z"),
                "screen_rank": meta.get("screen_rank"),
                "screen_selected": meta.get("screen_selected"),
            }
        )
    return row


def scan_candidate_matrix(
    *,
    candidates: list[NodeCandidate],
    z_matrix: np.ndarray,
    y_subset: np.ndarray,
    phylo_subset: np.ndarray,
    covariates: np.ndarray | None,
    weights: np.ndarray | None,
    config: NodeScanConfig,
    locked_matrix: np.ndarray | None = None,
    screen_meta: dict[int, dict] | None = None,
) -> tuple[list[dict], float]:
    rows: list[dict] = []
    best = 0.0
    cov = _combined_covariates(covariates, locked_matrix)
    for j, cand in enumerate(candidates):
        focal = z_matrix[:, j]
        fit_result = fit_node_membership(
            focal,
            y_subset,
            phylo_subset,
            covariates=cov,
            weights=weights,
            config=config,
        )
        z_beta = float(fit_result.get("z_beta", np.nan))
        if np.isfinite(z_beta):
            best = max(best, abs(z_beta))
        rows.append(
            _candidate_row(
                cand=cand,
                focal=focal,
                y_subset=y_subset,
                fit_result=fit_result,
                screen_meta=screen_meta,
            )
        )
    return rows, best
