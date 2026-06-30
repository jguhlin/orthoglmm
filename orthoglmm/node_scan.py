"""Deterministic internal-node clade enrichment scans."""

from __future__ import annotations

from pathlib import Path
import hashlib
from typing import Sequence

import numpy as np

from orthoglmm.node_scan_data import (
    build_node_candidates,
    iter_gene_tree_paths,
    load_gene_tree,
    load_gene_tree_scan_data as _load_gene_tree_scan_data,
    load_prep_npz,
    species_counts as _species_counts,
    subset_covariates as _subset_covariates,
)
from orthoglmm.node_scan_fit import (
    fit_node_membership,
    scan_candidate_matrix as _scan_candidate_matrix,
    solver_options as _solver_options,
)
from orthoglmm.node_scan_types import GeneTreeScanData, NodeCandidate, NodeScanConfig
from orthoglmm.node_scan_results import (
    best_row_by_abs_z as _best_row_by_abs_z,
    disjoint_candidates as _disjoint_candidates,
    empty_scan_result as _empty_scan_result,
    node_solver_strategy,
    primary_null_rows as _primary_null_rows,
    primary_summary as _primary_summary,
    selected_candidate_matrix as _selected_candidate_matrix,
)
from orthoglmm.species_labels import normalize_species_label
from orthoglmm.statistics import max_stat_empirical_p
from orthoglmm.node_scan_screen import (
    _next_power_of_two,
    _raw_abs_score,
    _raw_prefilter_candidates,
    jax_ridge_screen_nodes,
    prune_redundant_candidates,
    select_candidate_subset,
    select_candidates_with_screen,
)


NODE_NULL_COLUMNS = [
    "orthogroup_id",
    "phase",
    "step",
    "perm_index",
    "t_null",
    "t_obs",
    "node_null_task",
    "node_null_shard_index",
    "node_null_n_shards",
]

_CLADE_BLOCK_CACHE: dict[
    tuple[str, int | None, int, tuple[str, ...]], list[list[int]]
] = {}


def _derive_clade_blocks_cached(
    species_tree: str | Path,
    carrier_species: Sequence[str],
    target_blocks: int,
) -> list[list[int]]:
    """Return clade-shuffle blocks with a worker-local species-tree cache."""

    tree_path = Path(species_tree)
    try:
        tree_key = str(tree_path.resolve())
    except OSError:
        tree_key = str(tree_path)
    try:
        mtime_ns = tree_path.stat().st_mtime_ns
    except OSError:
        mtime_ns = None
    key = (
        tree_key,
        mtime_ns,
        int(target_blocks),
        tuple(str(s) for s in carrier_species),
    )
    cached = _CLADE_BLOCK_CACHE.get(key)
    if cached is not None:
        return cached
    blocks = _derive_clade_blocks_uncached(
        str(species_tree), carrier_species, target_blocks=int(target_blocks)
    )
    if len(_CLADE_BLOCK_CACHE) > 4096:
        _CLADE_BLOCK_CACHE.clear()
    _CLADE_BLOCK_CACHE[key] = blocks
    return blocks


def _derive_clade_blocks_uncached(
    species_tree_file: str,
    species_list: Sequence[str],
    target_blocks: int,
) -> list[list[int]]:
    from orthoglmm.permutation import derive_clade_blocks

    return derive_clade_blocks(
        species_tree_file, species_list, target_blocks=target_blocks
    )


def _permute_candidate_matrix(
    z_matrix: np.ndarray, blocks: list[Sequence[int]], rng: np.random.Generator
) -> np.ndarray:
    perm_idx = np.arange(z_matrix.shape[0], dtype=int)
    for block in blocks:
        idx = np.asarray(block, dtype=int)
        if idx.size > 1:
            perm_idx[idx] = rng.permutation(perm_idx[idx])
    return z_matrix[perm_idx, :]


def _stable_seed(label: str, seed: int) -> int:
    label_seed = int.from_bytes(
        hashlib.blake2b(label.encode("utf-8"), digest_size=4).digest(), "little"
    )
    return int(seed) ^ label_seed


def _null_max_stats(
    *,
    candidates: list[NodeCandidate],
    z_matrix: np.ndarray,
    y_subset: np.ndarray,
    phylo_subset: np.ndarray,
    covariates: np.ndarray | None,
    weights: np.ndarray | None,
    config: NodeScanConfig,
    blocks: list[Sequence[int]],
    base_seed: int,
    perm_indices: Sequence[int] | None = None,
    locked_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if perm_indices is None:
        perm_idx_arr = np.arange(int(config.node_null_perms), dtype=int)
    else:
        perm_idx_arr = np.asarray(list(perm_indices), dtype=int)
    out = np.full(perm_idx_arr.shape[0], np.nan, dtype=float)
    for out_i, b in enumerate(perm_idx_arr):
        rng = np.random.default_rng(int(base_seed) ^ (int(b) * 0x9E3779B1))
        z_perm = _permute_candidate_matrix(z_matrix, blocks, rng)
        perm_candidates = [
            NodeCandidate(
                c.node_id,
                c.species,
                z_perm[:, j].astype(bool),
                int(np.sum(z_perm[:, j])),
                int(z_perm.shape[0] - np.sum(z_perm[:, j])),
            )
            for j, c in enumerate(candidates)
        ]
        perm_candidates = select_candidate_subset(perm_candidates, y_subset, config)
        if not perm_candidates:
            out[out_i] = 0.0
            continue
        keep_ids = [c.node_id for c in perm_candidates]
        id_to_col = {c.node_id: j for j, c in enumerate(candidates)}
        z_keep = np.column_stack(
            [z_perm[:, id_to_col[node_id]] for node_id in keep_ids]
        )
        _, out[out_i] = _scan_candidate_matrix(
            candidates=perm_candidates,
            z_matrix=z_keep,
            y_subset=y_subset,
            phylo_subset=phylo_subset,
            covariates=covariates,
            weights=weights,
            config=config,
            locked_matrix=locked_matrix,
        )
    return out, perm_idx_arr


def scan_gene_tree_nulls_only(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    null_perm_indices: Sequence[int] | None = None,
) -> list[dict]:
    """Generate primary max-stat null rows without refitting observed nodes."""

    tree_path = Path(tree_path)
    gene_tree = load_gene_tree(tree_path)
    species_list = list(prep["species_list"])
    counts = _species_counts(gene_tree, species_list)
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
    covariates, weights = _subset_covariates(prep, carrier_indices)
    eligible_candidates = build_node_candidates(
        gene_tree, carrier_species, y_subset, config
    )
    if not eligible_candidates:
        return []

    z_eligible = np.column_stack(
        [cand.mask.astype(float) for cand in eligible_candidates]
    )

    blocks = _derive_clade_blocks_cached(
        species_tree, carrier_species, target_blocks=int(config.clade_blocks)
    )
    null_stats, null_indices = _null_max_stats(
        candidates=eligible_candidates,
        z_matrix=z_eligible,
        y_subset=y_subset,
        phylo_subset=phylo_subset,
        covariates=covariates,
        weights=weights,
        config=config,
        blocks=blocks,
        base_seed=_stable_seed(og_id, config.seed),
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
) -> list[dict]:
    candidate_by_id = {cand.node_id: cand for cand in data.eligible_candidates}
    locked_masks: list[np.ndarray] = [
        np.asarray(candidate_by_id[int(best_row["node_id"])].mask, dtype=float)
    ]
    locked_ids: list[int] = [int(best_row["node_id"])]
    step_rows: list[dict] = []
    for step in range(2, int(config.max_origins) + 1):
        remaining_eligible = _disjoint_candidates(
            data.eligible_candidates, locked_masks
        )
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
        rows_step, t_step = _scan_candidate_matrix(
            candidates=remaining,
            z_matrix=z_remaining,
            y_subset=data.y_subset,
            phylo_subset=data.phylo_subset,
            covariates=data.covariates,
            weights=data.weights,
            config=config,
            locked_matrix=locked_matrix,
        )
        null_step, _null_step_indices = _null_max_stats(
            candidates=remaining_eligible,
            z_matrix=z_remaining_eligible,
            y_subset=data.y_subset,
            phylo_subset=data.phylo_subset,
            covariates=data.covariates,
            weights=data.weights,
            config=config,
            blocks=blocks,
            base_seed=_stable_seed(f"{data.og_id}:step:{step}", config.seed),
            locked_matrix=locked_matrix,
        )
        p_step = max_stat_empirical_p(t_step, null_step)
        best_step = _best_row_by_abs_z(rows_step)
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


def scan_gene_tree(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    null_perm_indices: Sequence[int] | None = None,
    include_null_rows: bool = False,
) -> (
    tuple[dict, list[dict], list[dict]]
    | tuple[dict, list[dict], list[dict], list[dict]]
):
    data = _load_gene_tree_scan_data(tree_path, prep, config)
    if data.carrier_indices.size < (config.min_clade_size + config.min_out_size):
        summary = {
            "orthogroup_id": data.og_id,
            "status": "skipped",
            "skip_reason": "not_enough_carrier_species",
            "n_carriers": int(data.carrier_indices.size),
        }
        return _empty_scan_result(summary, include_null_rows)

    candidates, screen_meta, n_nodes_screened = select_candidates_with_screen(
        data.eligible_candidates, data.y_subset, config
    )
    if not data.eligible_candidates or not candidates:
        summary = {
            "orthogroup_id": data.og_id,
            "status": "skipped",
            "skip_reason": "no_testable_nodes",
            "n_carriers": int(data.carrier_indices.size),
            "n_nodes_eligible": int(len(data.eligible_candidates)),
        }
        return _empty_scan_result(summary, include_null_rows)

    z_eligible = np.column_stack(
        [cand.mask.astype(float) for cand in data.eligible_candidates]
    )
    z_matrix = _selected_candidate_matrix(
        data.eligible_candidates, candidates, z_eligible
    )
    node_rows, t_obs = _scan_candidate_matrix(
        candidates=candidates,
        z_matrix=z_matrix,
        y_subset=data.y_subset,
        phylo_subset=data.phylo_subset,
        covariates=data.covariates,
        weights=data.weights,
        config=config,
        screen_meta=screen_meta,
    )

    blocks = _derive_clade_blocks_cached(
        species_tree, data.carrier_species, target_blocks=int(config.clade_blocks)
    )
    base_seed = _stable_seed(data.og_id, config.seed)
    null_stats, null_indices = _null_max_stats(
        candidates=data.eligible_candidates,
        z_matrix=z_eligible,
        y_subset=data.y_subset,
        phylo_subset=data.phylo_subset,
        covariates=data.covariates,
        weights=data.weights,
        config=config,
        blocks=blocks,
        base_seed=base_seed,
        perm_indices=null_perm_indices,
    )
    p_scan = max_stat_empirical_p(t_obs, null_stats)
    null_rows = _primary_null_rows(data.og_id, t_obs, null_indices, null_stats)
    best_row = _best_row_by_abs_z(node_rows)
    summary = _primary_summary(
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
            data=data, best_row=best_row, blocks=blocks, config=config
        )

    if include_null_rows:
        return summary, node_rows, step_rows, null_rows
    return summary, node_rows, step_rows


def run_node_scan(
    *,
    prep_npz: str | Path,
    species_tree: str | Path,
    out_prefix: str | Path,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    config: NodeScanConfig | None = None,
    workers: int = 1,
    worker_threads: int = 1,
) -> dict[str, Path]:
    from orthoglmm.node_scan_runner import run_node_scan as _run_node_scan

    return _run_node_scan(
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


def _shard_perm_indices(total: int, shard_index: int, n_shards: int) -> np.ndarray:
    from orthoglmm.node_scan_runner import _shard_perm_indices as _impl

    return _impl(total, shard_index, n_shards)


def run_node_scan_fit_shard(
    *,
    prep_npz: str | Path,
    species_tree: str | Path,
    out_prefix: str | Path,
    shard_index: int,
    n_shards: int,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    config: NodeScanConfig | None = None,
    workers: int = 1,
    worker_threads: int = 1,
) -> dict[str, Path]:
    from orthoglmm.node_scan_runner import run_node_scan_fit_shard as _impl

    return _impl(
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        shard_index=shard_index,
        n_shards=n_shards,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


def run_node_scan_null_shard(
    *,
    prep_npz: str | Path,
    species_tree: str | Path,
    out_prefix: str | Path,
    shard_index: int,
    n_shards: int,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    config: NodeScanConfig | None = None,
    workers: int = 1,
    worker_threads: int = 1,
) -> dict[str, Path]:
    from orthoglmm.node_scan_runner import run_node_scan_null_shard as _impl

    return _impl(
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        shard_index=shard_index,
        n_shards=n_shards,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


def _expand_input_paths(patterns: Sequence[str | Path]) -> list[Path]:
    from orthoglmm.node_scan_runner import _expand_input_paths as _impl

    return _impl(patterns)


def run_node_scan_apply_shards(
    *,
    observed_summary: str | Path,
    node_null_inputs: Sequence[str | Path],
    out_prefix: str | Path,
) -> dict[str, Path]:
    from orthoglmm.node_scan_runner import run_node_scan_apply_shards as _impl

    return _impl(
        observed_summary=observed_summary,
        node_null_inputs=node_null_inputs,
        out_prefix=out_prefix,
    )
