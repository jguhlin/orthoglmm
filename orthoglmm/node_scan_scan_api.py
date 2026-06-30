"""Public scan wrappers for node-scan engine calls."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from orthoglmm import node_scan_engine as _node_scan_engine
from orthoglmm.node_scan_types import GeneTreeScanData, NodeScanConfig


def _public_scan_hooks():
    import orthoglmm.node_scan as public

    return (
        public._derive_clade_blocks_cached,
        public._null_max_stats,
        public._stable_seed,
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

    derive_blocks_fn, null_max_stats_fn, stable_seed_fn = _public_scan_hooks()
    return _node_scan_engine.scan_gene_tree_nulls_only(
        tree_path,
        prep,
        species_tree,
        config,
        derive_blocks_fn=derive_blocks_fn,
        null_max_stats_fn=null_max_stats_fn,
        stable_seed_fn=stable_seed_fn,
        null_perm_indices=null_perm_indices,
    )


def _run_stepwise_scan(
    *,
    data: GeneTreeScanData,
    best_row: dict,
    blocks: list[Sequence[int]],
    config: NodeScanConfig,
) -> list[dict]:
    _derive_blocks_fn, null_max_stats_fn, stable_seed_fn = _public_scan_hooks()
    return _node_scan_engine._run_stepwise_scan(
        data=data,
        best_row=best_row,
        blocks=blocks,
        config=config,
        null_max_stats_fn=null_max_stats_fn,
        stable_seed_fn=stable_seed_fn,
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
    derive_blocks_fn, null_max_stats_fn, stable_seed_fn = _public_scan_hooks()
    return _node_scan_engine.scan_gene_tree(
        tree_path,
        prep,
        species_tree,
        config,
        derive_blocks_fn=derive_blocks_fn,
        null_max_stats_fn=null_max_stats_fn,
        stable_seed_fn=stable_seed_fn,
        null_perm_indices=null_perm_indices,
        include_null_rows=include_null_rows,
    )
