"""Node-scan run orchestration and shard apply helpers."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import glob
import json
import multiprocessing as mp
import os
from typing import Sequence
import warnings

import numpy as np
import pandas as pd

from orthoglmm.statistics import bh_fdr, max_stat_empirical_p
from orthoglmm.node_scan import (
    NODE_NULL_COLUMNS,
    NodeScanConfig,
    iter_gene_tree_paths,
    load_prep_npz,
    node_solver_strategy,
    scan_gene_tree,
    scan_gene_tree_nulls_only,
)


def _node_scan_worker_init(
    prep: dict,
    species_tree: str,
    config: NodeScanConfig,
    null_perm_indices: np.ndarray | None,
    include_null_rows: bool,
    nulls_only: bool,
    worker_threads: int,
) -> None:
    threads = max(1, int(worker_threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("JAX_NUM_THREADS", str(threads))
    prev_xla = os.environ.get("XLA_FLAGS", "").strip()
    eigen_flag = (
        f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={threads}"
    )
    if "intra_op_parallelism_threads" not in prev_xla:
        os.environ["XLA_FLAGS"] = (
            prev_xla + (" " if prev_xla else "") + eigen_flag
        ).strip()
    global _NODE_SCAN_WORKER_CTX
    _NODE_SCAN_WORKER_CTX = {
        "prep": prep,
        "species_tree": species_tree,
        "config": config,
        "null_perm_indices": null_perm_indices,
        "include_null_rows": include_null_rows,
        "nulls_only": nulls_only,
    }


def _node_scan_worker(path: str) -> tuple[dict, list[dict], list[dict], list[dict]]:
    if _NODE_SCAN_WORKER_CTX is None:
        raise RuntimeError("node scan worker was not initialized")
    if _NODE_SCAN_WORKER_CTX["nulls_only"]:
        nulls = scan_gene_tree_nulls_only(
            path,
            _NODE_SCAN_WORKER_CTX["prep"],
            _NODE_SCAN_WORKER_CTX["species_tree"],
            _NODE_SCAN_WORKER_CTX["config"],
            null_perm_indices=_NODE_SCAN_WORKER_CTX["null_perm_indices"],
        )
        return {}, [], [], nulls
    result = scan_gene_tree(
        path,
        _NODE_SCAN_WORKER_CTX["prep"],
        _NODE_SCAN_WORKER_CTX["species_tree"],
        _NODE_SCAN_WORKER_CTX["config"],
        null_perm_indices=_NODE_SCAN_WORKER_CTX["null_perm_indices"],
        include_null_rows=_NODE_SCAN_WORKER_CTX["include_null_rows"],
    )
    if _NODE_SCAN_WORKER_CTX["include_null_rows"]:
        summary, nodes, steps, nulls = result
        return summary, nodes, steps, nulls
    summary, nodes, steps = result
    return summary, nodes, steps, []


def _run_scan_paths(
    *,
    paths: Sequence[Path],
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    workers: int,
    null_perm_indices: np.ndarray | None = None,
    include_null_rows: bool = False,
    worker_threads: int = 1,
    nulls_only: bool = False,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    summary_rows: list[dict] = []
    node_rows: list[dict] = []
    step_rows: list[dict] = []
    null_rows: list[dict] = []
    workers = max(1, int(workers))
    if workers == 1 or len(paths) <= 1:
        for path in paths:
            if nulls_only:
                null_rows.extend(
                    scan_gene_tree_nulls_only(
                        path,
                        prep,
                        species_tree,
                        config,
                        null_perm_indices=null_perm_indices,
                    )
                )
                continue
            result = scan_gene_tree(
                path,
                prep,
                species_tree,
                config,
                null_perm_indices=null_perm_indices,
                include_null_rows=include_null_rows,
            )
            if include_null_rows:
                summary, nodes, steps, nulls = result
            else:
                summary, nodes, steps = result
                nulls = []
            summary_rows.append(summary)
            node_rows.extend(nodes)
            step_rows.extend(steps)
            null_rows.extend(nulls)
        return summary_rows, node_rows, step_rows, null_rows

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_node_scan_worker_init,
        initargs=(
            prep,
            str(species_tree),
            config,
            null_perm_indices,
            include_null_rows,
            bool(nulls_only),
            int(worker_threads),
        ),
    ) as pool:
        for summary, nodes, steps, nulls in pool.map(
            _node_scan_worker, [str(p) for p in paths]
        ):
            if summary:
                summary_rows.append(summary)
            node_rows.extend(nodes)
            step_rows.extend(steps)
            null_rows.extend(nulls)
    return summary_rows, node_rows, step_rows, null_rows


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
    config = config or NodeScanConfig()
    prep = load_prep_npz(prep_npz)
    paths = iter_gene_tree_paths(glob_expr=gene_tree_glob, list_file=gene_tree_list)
    summary_rows, node_rows, step_rows, _null_rows = _run_scan_paths(
        paths=paths,
        prep=prep,
        species_tree=species_tree,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )

    summary_df = pd.DataFrame(summary_rows)
    if "p_scan" in summary_df.columns:
        ok = summary_df["p_scan"].to_numpy(dtype=float, na_value=np.nan)
        summary_df["q_scan_bh"] = bh_fdr(ok)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": out_prefix.with_suffix(".node_scan_summary.csv"),
        "nodes": out_prefix.with_suffix(".node_scan_nodes.csv"),
        "steps": out_prefix.with_suffix(".node_scan_steps.csv"),
        "meta": out_prefix.with_suffix(".node_scan_meta.json"),
    }
    summary_df.to_csv(outputs["summary"], index=False)
    pd.DataFrame(node_rows).to_csv(outputs["nodes"], index=False)
    pd.DataFrame(step_rows).to_csv(outputs["steps"], index=False)
    meta = {
        "config": config.__dict__,
        "n_gene_trees": len(paths),
        "workers": int(workers),
        "species_tree": str(species_tree),
        "prep_npz": str(prep_npz),
        "solver_strategy": node_solver_strategy(config),
        "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
    }
    outputs["meta"].write_text(json.dumps(meta, indent=2))
    return outputs


def _shard_perm_indices(total: int, shard_index: int, n_shards: int) -> np.ndarray:
    total = int(total)
    shard_index = int(shard_index)
    n_shards = int(n_shards)
    if total < 0:
        raise ValueError("total permutations must be non-negative")
    if n_shards <= 0:
        raise ValueError("n_shards must be > 0")
    if shard_index < 0 or shard_index >= n_shards:
        raise ValueError("shard_index must be in [0, n_shards)")
    return np.array([i for i in range(total) if i % n_shards == shard_index], dtype=int)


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
    """Fit one primary-node null shard.

    Stepwise convergence is intentionally disabled here because secondary scans
    depend on the final primary max-statistic p-value after all null shards have
    been combined.
    """

    config = config or NodeScanConfig()
    if config.run_stepwise:
        raise ValueError(
            "Sharded node-scan fit/apply currently supports the primary scan only; pass --no-run-stepwise"
        )
    prep = load_prep_npz(prep_npz)
    paths = iter_gene_tree_paths(glob_expr=gene_tree_glob, list_file=gene_tree_list)
    perm_indices = _shard_perm_indices(config.node_null_perms, shard_index, n_shards)
    summary_rows, node_rows, _step_rows, null_rows = _run_scan_paths(
        paths=paths,
        prep=prep,
        species_tree=species_tree,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
        null_perm_indices=perm_indices,
        include_null_rows=True,
    )
    for summary in summary_rows:
        summary["node_null_task"] = "fit"
        summary["node_null_shard_index"] = int(shard_index)
        summary["node_null_n_shards"] = int(n_shards)

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": out_prefix.with_suffix(".node_scan_observed.csv"),
        "nodes": out_prefix.with_suffix(".node_scan_nodes.csv"),
        "nulls": out_prefix.with_suffix(".node_scan_nulls.csv"),
        "meta": out_prefix.with_suffix(".node_scan_fit_meta.json"),
    }
    pd.DataFrame(summary_rows).to_csv(outputs["summary"], index=False)
    pd.DataFrame(node_rows).to_csv(outputs["nodes"], index=False)
    pd.DataFrame(null_rows, columns=NODE_NULL_COLUMNS).to_csv(
        outputs["nulls"], index=False
    )
    outputs["meta"].write_text(
        json.dumps(
            {
                "config": config.__dict__,
                "n_gene_trees": len(paths),
                "workers": int(workers),
                "species_tree": str(species_tree),
                "prep_npz": str(prep_npz),
                "node_null_task": "fit",
                "node_null_shard_index": int(shard_index),
                "node_null_n_shards": int(n_shards),
                "perm_indices": [int(x) for x in perm_indices],
                "solver_strategy": node_solver_strategy(config),
                "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
            },
            indent=2,
        )
    )
    return outputs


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
    """Fit one primary-node null shard without recomputing observed node scans."""

    config = config or NodeScanConfig()
    if config.run_stepwise:
        raise ValueError(
            "Null-only node-scan shards support the primary scan only; pass --no-run-stepwise"
        )
    prep = load_prep_npz(prep_npz)
    paths = iter_gene_tree_paths(glob_expr=gene_tree_glob, list_file=gene_tree_list)
    perm_indices = _shard_perm_indices(config.node_null_perms, shard_index, n_shards)
    _summary_rows, _node_rows, _step_rows, null_rows = _run_scan_paths(
        paths=paths,
        prep=prep,
        species_tree=species_tree,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
        null_perm_indices=perm_indices,
        include_null_rows=True,
        nulls_only=True,
    )
    for row in null_rows:
        row["node_null_task"] = "fit-nulls"
        row["node_null_shard_index"] = int(shard_index)
        row["node_null_n_shards"] = int(n_shards)

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "nulls": out_prefix.with_suffix(".node_scan_nulls.csv"),
        "meta": out_prefix.with_suffix(".node_scan_nulls_meta.json"),
    }
    pd.DataFrame(null_rows, columns=NODE_NULL_COLUMNS).to_csv(
        outputs["nulls"], index=False
    )
    outputs["meta"].write_text(
        json.dumps(
            {
                "config": config.__dict__,
                "n_gene_trees": len(paths),
                "workers": int(workers),
                "species_tree": str(species_tree),
                "prep_npz": str(prep_npz),
                "node_null_task": "fit-nulls",
                "node_null_shard_index": int(shard_index),
                "node_null_n_shards": int(n_shards),
                "perm_indices": [int(x) for x in perm_indices],
                "solver_strategy": node_solver_strategy(config),
                "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
            },
            indent=2,
        )
    )
    return outputs


def _expand_input_paths(patterns: Sequence[str | Path]) -> list[Path]:
    out: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if matches:
            out.extend(Path(p) for p in matches)
        else:
            out.append(Path(pattern))
    return out


def run_node_scan_apply_shards(
    *,
    observed_summary: str | Path,
    node_null_inputs: Sequence[str | Path],
    out_prefix: str | Path,
) -> dict[str, Path]:
    """Combine primary-node null shards and recompute scan-adjusted p-values."""

    summary_df = pd.read_csv(observed_summary)
    null_paths = _expand_input_paths(node_null_inputs)
    if not null_paths:
        raise ValueError("No node null input files were provided")
    null_df = _load_node_null_inputs(null_paths)
    if "phase" in null_df.columns:
        null_df = null_df[null_df["phase"] == "primary"].copy()

    p_values, null_counts = _node_scan_apply_pvalues(summary_df, null_df)
    summary_df["p_scan"] = p_values
    summary_df["q_scan_bh"] = bh_fdr(
        summary_df["p_scan"].to_numpy(dtype=float, na_value=np.nan)
    )
    summary_df["null_perms"] = null_counts
    summary_df["min_p_resolution"] = [
        float(1.0 / (1.0 + n)) if n > 0 else float("nan") for n in null_counts
    ]
    summary_df["node_null_task"] = "apply"

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": out_prefix.with_suffix(".node_scan_summary.csv"),
        "meta": out_prefix.with_suffix(".node_scan_apply_meta.json"),
    }
    summary_df.to_csv(outputs["summary"], index=False)
    outputs["meta"].write_text(
        json.dumps(
            {
                "node_null_task": "apply",
                "observed_summary": str(observed_summary),
                "node_null_inputs": [str(path) for path in null_paths],
                "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
            },
            indent=2,
        )
    )
    return outputs


def _load_node_null_inputs(null_paths: list[Path]) -> pd.DataFrame:
    null_frames: list[pd.DataFrame] = []
    empty_null_paths: list[Path] = []
    for path in null_paths:
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            empty_null_paths.append(path)
            continue
        if frame.empty:
            empty_null_paths.append(path)
            continue
        null_frames.append(frame)
    if empty_null_paths:
        warnings.warn(
            "Ignoring empty node null input files: "
            + ", ".join(str(path) for path in empty_null_paths),
            RuntimeWarning,
            stacklevel=2,
        )
    if not null_frames:
        raise ValueError(
            "No node null rows were found in input files: "
            + ", ".join(str(path) for path in null_paths)
        )
    return pd.concat(null_frames, ignore_index=True)


def _node_scan_apply_pvalues(
    summary_df: pd.DataFrame, null_df: pd.DataFrame
) -> tuple[list[float], list[int]]:
    p_values: list[float] = []
    null_counts: list[int] = []
    for row in summary_df.to_dict("records"):
        pool = null_df.loc[
            null_df["orthogroup_id"] == row.get("orthogroup_id"), "t_null"
        ].to_numpy(dtype=float)
        p_values.append(max_stat_empirical_p(float(row.get("t_obs")), pool))
        null_counts.append(int(np.sum(np.isfinite(pool))))
    return p_values, null_counts
