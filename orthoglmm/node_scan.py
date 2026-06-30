"""Deterministic internal-node clade enrichment scans."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from orthoglmm.node_scan_data import (
    build_node_candidates,
    iter_gene_tree_paths,
    load_gene_tree_scan_data as _load_gene_tree_scan_data,
    load_prep_npz,
)
from orthoglmm import node_scan_engine as _node_scan_engine
from orthoglmm.node_scan_fit import (
    fit_node_membership,
    scan_candidate_matrix as _scan_candidate_matrix,
    solver_options as _solver_options,
)
from orthoglmm.node_scan_nulls import (
    null_max_stats as _null_max_stats,
    permute_candidate_matrix as _permute_candidate_matrix,
    stable_seed as _stable_seed,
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


def scan_gene_tree_nulls_only(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    null_perm_indices: Sequence[int] | None = None,
) -> list[dict]:
    """Generate primary max-stat null rows without refitting observed nodes."""

    return _node_scan_engine.scan_gene_tree_nulls_only(
        tree_path,
        prep,
        species_tree,
        config,
        derive_blocks_fn=_derive_clade_blocks_cached,
        null_max_stats_fn=_null_max_stats,
        stable_seed_fn=_stable_seed,
        null_perm_indices=null_perm_indices,
    )


def _run_stepwise_scan(
    *,
    data: GeneTreeScanData,
    best_row: dict,
    blocks: list[Sequence[int]],
    config: NodeScanConfig,
) -> list[dict]:
    return _node_scan_engine._run_stepwise_scan(
        data=data,
        best_row=best_row,
        blocks=blocks,
        config=config,
        null_max_stats_fn=_null_max_stats,
        stable_seed_fn=_stable_seed,
    )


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
    return _node_scan_engine.scan_gene_tree(
        tree_path,
        prep,
        species_tree,
        config,
        derive_blocks_fn=_derive_clade_blocks_cached,
        null_max_stats_fn=_null_max_stats,
        stable_seed_fn=_stable_seed,
        null_perm_indices=null_perm_indices,
        include_null_rows=include_null_rows,
    )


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
    return _call_node_scan_runner(
        "run_node_scan",
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


def _call_node_scan_runner(name: str, **kwargs):
    import orthoglmm.node_scan_runner as runner

    return getattr(runner, name)(**kwargs)


def _shard_perm_indices(total: int, shard_index: int, n_shards: int) -> np.ndarray:
    return _call_node_scan_runner(
        "_shard_perm_indices",
        total=total,
        shard_index=shard_index,
        n_shards=n_shards,
    )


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
    return _call_node_scan_runner(
        "run_node_scan_fit_shard",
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
    return _call_node_scan_runner(
        "run_node_scan_null_shard",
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
    return _call_node_scan_runner("_expand_input_paths", patterns=patterns)


def run_node_scan_apply_shards(
    *,
    observed_summary: str | Path,
    node_null_inputs: Sequence[str | Path],
    out_prefix: str | Path,
) -> dict[str, Path]:
    return _call_node_scan_runner(
        "run_node_scan_apply_shards",
        observed_summary=observed_summary,
        node_null_inputs=node_null_inputs,
        out_prefix=out_prefix,
    )
