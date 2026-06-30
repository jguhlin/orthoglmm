"""Observed and null internal-node scan orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from orthoglmm.node_scan_data import (
    build_node_candidates,
    load_gene_tree,
    load_gene_tree_scan_data,
    species_counts,
    subset_covariates,
)
from orthoglmm.node_scan_fit import scan_candidate_matrix
from orthoglmm.node_scan_results import (
    best_row_by_abs_z,
    disjoint_candidates,
    empty_scan_result,
    primary_null_rows,
    primary_summary,
    selected_candidate_matrix,
)
from orthoglmm.node_scan_screen import (
    select_candidate_subset,
    select_candidates_with_screen,
)
from orthoglmm.node_scan_types import GeneTreeScanData, NodeCandidate, NodeScanConfig
from orthoglmm.statistics import max_stat_empirical_p

BlockFn = Callable[[str | Path, Sequence[str], int], list[list[int]]]
NullStatsFn = Callable[..., tuple[np.ndarray, np.ndarray]]
StableSeedFn = Callable[[str, int], int]


def scan_gene_tree_nulls_only(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    derive_blocks_fn: BlockFn,
    null_max_stats_fn: NullStatsFn,
    stable_seed_fn: StableSeedFn,
    null_perm_indices: Sequence[int] | None = None,
) -> list[dict]:
    """Generate primary max-stat null rows without refitting observed nodes."""

    tree_path = Path(tree_path)
    gene_tree = load_gene_tree(tree_path)
    species_list = list(prep["species_list"])
    counts = species_counts(gene_tree, species_list)
    carrier_indices = np.array(
        [i for i, sp in enumerate(species_list) if counts.get(sp, 0) > 0], dtype=int
    )
    og_id = tree_path.name.replace("_tree.txt", "").replace(".tree", "")
    if carrier_indices.size < (config.min_clade_size + config.min_out_size):
        return []

    carrier_species = [species_list[i] for i in carrier_indices]
    y_subset = np.asarray(prep["phenotype"], dtype=float).reshape(-1)[carrier_indices]
    phylo_subset = np.asarray(prep["phylo_cov"], dtype=float)[
        np.ix_(carrier_indices, carrier_indices)
    ]
    covariates, weights = subset_covariates(prep, carrier_indices)
    eligible_candidates = build_node_candidates(
        gene_tree, carrier_species, y_subset, config
    )
    if not eligible_candidates:
        return []

    z_eligible = np.column_stack(
        [cand.mask.astype(float) for cand in eligible_candidates]
    )
    blocks = derive_blocks_fn(
        species_tree, carrier_species, target_blocks=int(config.clade_blocks)
    )
    null_stats, null_indices = null_max_stats_fn(
        candidates=eligible_candidates,
        z_matrix=z_eligible,
        y_subset=y_subset,
        phylo_subset=phylo_subset,
        covariates=covariates,
        weights=weights,
        config=config,
        blocks=blocks,
        base_seed=stable_seed_fn(og_id, config.seed),
        perm_indices=null_perm_indices,
    )
    return [
        {
            "orthogroup_id": og_id,
            "phase": "primary",
            "step": 1,
            "perm_index": int(perm_index),
            "t_null": float(t_null),
        }
        for perm_index, t_null in zip(null_indices, null_stats)
    ]


def _run_stepwise_scan(
    *,
    data: GeneTreeScanData,
    best_row: dict,
    blocks: list[Sequence[int]],
    config: NodeScanConfig,
    null_max_stats_fn: NullStatsFn,
    stable_seed_fn: StableSeedFn,
) -> list[dict]:
    candidate_by_id = {cand.node_id: cand for cand in data.eligible_candidates}
    locked_masks: list[np.ndarray] = [
        np.asarray(candidate_by_id[int(best_row["node_id"])].mask, dtype=float)
    ]
    locked_ids: list[int] = [int(best_row["node_id"])]
    step_rows: list[dict] = []
    for step in range(2, int(config.max_origins) + 1):
        remaining_eligible = disjoint_candidates(data.eligible_candidates, locked_masks)
        remaining_eligible = [
            c for c in remaining_eligible if c.node_id not in locked_ids
        ]
        remaining = select_candidate_subset(remaining_eligible, data.y_subset, config)
        if not remaining:
            break
        z_remaining = np.column_stack([c.mask.astype(float) for c in remaining])
        z_remaining_eligible = np.column_stack(
            [c.mask.astype(float) for c in remaining_eligible]
        )
        locked_matrix = np.column_stack(locked_masks)
        rows_step, t_step = scan_candidate_matrix(
            candidates=remaining,
            z_matrix=z_remaining,
            y_subset=data.y_subset,
            phylo_subset=data.phylo_subset,
            covariates=data.covariates,
            weights=data.weights,
            config=config,
            locked_matrix=locked_matrix,
        )
        null_step, _null_step_indices = null_max_stats_fn(
            candidates=remaining_eligible,
            z_matrix=z_remaining_eligible,
            y_subset=data.y_subset,
            phylo_subset=data.phylo_subset,
            covariates=data.covariates,
            weights=data.weights,
            config=config,
            blocks=blocks,
            base_seed=stable_seed_fn(f"{data.og_id}:step:{step}", config.seed),
            locked_matrix=locked_matrix,
        )
        p_step = max_stat_empirical_p(t_step, null_step)
        best_step = best_row_by_abs_z(rows_step)
        accepted = bool(np.isfinite(p_step) and p_step <= float(config.stepwise_alpha))
        step_rows.append(
            {
                "orthogroup_id": data.og_id,
                "step": step,
                "node_id": best_step.get("node_id"),
                "t_obs": float(t_step),
                "p_scan": float(p_step),
                "z_score": best_step.get("z_score"),
                "beta": best_step.get("beta"),
                "locked_node_ids": ";".join(map(str, locked_ids)),
                "n_remaining_nodes": int(len(remaining)),
                "accepted": accepted,
            }
        )
        if not accepted:
            break
        node_id = int(best_step["node_id"])
        locked_ids.append(node_id)
        locked_masks.append(candidate_by_id[node_id].mask.astype(float))
    return step_rows


def _skipped_summary(data: GeneTreeScanData, skip_reason: str) -> dict:
    return {
        "orthogroup_id": data.og_id,
        "status": "skipped",
        "skip_reason": skip_reason,
        "n_carriers": int(data.carrier_indices.size),
    }


def scan_gene_tree(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    derive_blocks_fn: BlockFn,
    null_max_stats_fn: NullStatsFn,
    stable_seed_fn: StableSeedFn,
    null_perm_indices: Sequence[int] | None = None,
    include_null_rows: bool = False,
) -> (
    tuple[dict, list[dict], list[dict]]
    | tuple[dict, list[dict], list[dict], list[dict]]
):
    data = load_gene_tree_scan_data(tree_path, prep, config)
    if data.carrier_indices.size < (config.min_clade_size + config.min_out_size):
        summary = _skipped_summary(data, "not_enough_carrier_species")
        return empty_scan_result(summary, include_null_rows)

    candidates, screen_meta, n_nodes_screened = select_candidates_with_screen(
        data.eligible_candidates, data.y_subset, config
    )
    if not data.eligible_candidates or not candidates:
        summary = {
            **_skipped_summary(data, "no_testable_nodes"),
            "n_nodes_eligible": int(len(data.eligible_candidates)),
        }
        return empty_scan_result(summary, include_null_rows)

    z_eligible = np.column_stack(
        [cand.mask.astype(float) for cand in data.eligible_candidates]
    )
    z_matrix = selected_candidate_matrix(
        data.eligible_candidates, candidates, z_eligible
    )
    node_rows, t_obs = scan_candidate_matrix(
        candidates=candidates,
        z_matrix=z_matrix,
        y_subset=data.y_subset,
        phylo_subset=data.phylo_subset,
        covariates=data.covariates,
        weights=data.weights,
        config=config,
        screen_meta=screen_meta,
    )

    blocks = derive_blocks_fn(
        species_tree, data.carrier_species, target_blocks=int(config.clade_blocks)
    )
    null_stats, null_indices = null_max_stats_fn(
        candidates=data.eligible_candidates,
        z_matrix=z_eligible,
        y_subset=data.y_subset,
        phylo_subset=data.phylo_subset,
        covariates=data.covariates,
        weights=data.weights,
        config=config,
        blocks=blocks,
        base_seed=stable_seed_fn(data.og_id, config.seed),
        perm_indices=null_perm_indices,
    )
    p_scan = max_stat_empirical_p(t_obs, null_stats)
    null_rows = primary_null_rows(data.og_id, t_obs, null_indices, null_stats)
    best_row = best_row_by_abs_z(node_rows)
    summary = primary_summary(
        data=data,
        candidates=candidates,
        n_nodes_screened=n_nodes_screened,
        t_obs=t_obs,
        p_scan=p_scan,
        best_row=best_row,
        config=config,
    )
    for row in node_rows:
        row["orthogroup_id"] = data.og_id
        row["p_scan"] = float(p_scan)

    step_rows: list[dict] = []
    if (
        config.run_stepwise
        and np.isfinite(p_scan)
        and p_scan <= float(config.stepwise_alpha)
    ):
        step_rows = _run_stepwise_scan(
            data=data,
            best_row=best_row,
            blocks=blocks,
            config=config,
            null_max_stats_fn=null_max_stats_fn,
            stable_seed_fn=stable_seed_fn,
        )

    if include_null_rows:
        return summary, node_rows, step_rows, null_rows
    return summary, node_rows, step_rows
