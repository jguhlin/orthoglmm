"""Lazy public runner wrappers for node-scan orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from orthoglmm.node_scan_types import NodeScanConfig


def _call_node_scan_runner(name: str, **kwargs):
    import orthoglmm.node_scan_runner as runner

    return getattr(runner, name)(**kwargs)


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
