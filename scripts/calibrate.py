"""Calibrate genome-wide stats using parametric or solver-permutation nulls."""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import hashlib
import json
import math
import os
import resource
import sys
import tempfile
import warnings
from pathlib import Path

import dendropy
import numpy as np
import pandas as pd
import jax

from orthoglmm.statistics import (
    CHI2_MEDIAN_1DF as _CHI2_MEDIAN_1DF,
    bh_fdr as _bh_fdr,
    bh_fdr_testable_neutral,
    lambda_gc_from_p,
    lambda_gc_from_z as _lambda_gc_from_z,
    lambda_tail_from_chi2,
    lambda_tail_from_p,
    mid_p_from_abs,
    mid_p_from_abs_array,
    uniform_ks as _uniform_ks,
)
from orthoglmm.nulls import (
    estimate_pagels_lambda,
    is_binary_trait,
    simulate_lambda_nulls,
    simulate_liability_threshold_nulls,
    simulate_rank_matched_nulls,
    apply_isotonic_calibrator,
    isotonic_decreasing_fit,
)
from orthoglmm.permutation import derive_clade_blocks
from orthoglmm.pipeline_io import (
    compute_bridge_weights,
    load_count_matrix,
    load_prep_bundle as _pipeline_load_prep_bundle,
    matrix_to_predictors,
)
from orthoglmm.matrix_store import MatrixStore
from orthoglmm.feature_matrix import (
    is_presence_mode,
    iter_feature_matrix_rows,
    load_feature_bundle,
    mode_specs_for_feature,
)
from orthoglmm.predictors import generate_predictors_from_tree
from orthoglmm.provenance import hash_jsonable, write_provenance
from orthoglmm.solver_robust import solve_glmm_robust
from orthoglmm.solver_screen import solve_reverse_score, solve_reverse_score_batch
from orthoglmm.solver_types import SolverOptions
from orthoglmm.solver_utils import assemble_design_matrix, find_optimal_rho


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    return _bh_fdr(pvals)


def _result_testable_mask(df: pd.DataFrame) -> pd.Series:
    if "testable" not in df.columns:
        z_score = _safe_numeric_series(df, "z_score")
        if "wald_p" in df.columns or "p_value" in df.columns:
            p_value = (
                _safe_numeric_series(df, "wald_p")
                if "wald_p" in df.columns
                else _safe_numeric_series(df, "p_value")
            )
            return pd.Series(
                np.isfinite(z_score) & np.isfinite(p_value), index=df.index
            )
        return pd.Series(np.isfinite(z_score), index=df.index)
    values = df["testable"]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        return (numeric.fillna(0) != 0).astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "t", "yes", "y"})


def _mark_not_testable_calibration(
    out_df: pd.DataFrame, sub: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    mask = _result_testable_mask(sub)
    not_testable = sub.index[~mask.to_numpy()]
    if len(not_testable):
        out_df.loc[not_testable, "p_val_calibrated"] = 1.0
        out_df.loc[not_testable, "calibration_bin"] = "not_testable"
        out_df.loc[not_testable, "calibration_null_pool_size"] = 0
    return sub.loc[mask], int(len(not_testable))


def rank_top_candidates(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Rank calibrated hits with deterministic tie-breaking at empirical floors."""
    ranked = df.copy()
    if "testable" in ranked.columns:
        ranked = ranked.loc[_result_testable_mask(ranked)].copy()
    ranked["_rank_p_calibrated"] = pd.to_numeric(
        ranked["p_val_calibrated"], errors="coerce"
    )
    z_values = (
        ranked["z_score"]
        if "z_score" in ranked.columns
        else pd.Series(np.nan, index=ranked.index)
    )
    ranked["_rank_abs_z"] = pd.to_numeric(z_values, errors="coerce").abs()
    ranked = ranked.sort_values(
        ["_rank_p_calibrated", "_rank_abs_z", "orthogroup_id", "test_mode"],
        ascending=[True, False, True, True],
        na_position="last",
    )
    return ranked.drop(columns=["_rank_p_calibrated", "_rank_abs_z"]).head(int(top_n))


def uniform_ks(pvals: np.ndarray | pd.Series) -> dict[str, float | int]:
    """Kolmogorov-Smirnov distance from Uniform(0, 1) for QQ diagnostics."""
    return _uniform_ks(pvals)


def lambda_gc_tail90_from_chi2(chi2_vals: np.ndarray | pd.Series) -> float:
    """Tail inflation using the 90th percentile of chi-square values."""
    return float(lambda_tail_from_chi2(chi2_vals, 0.10, empty=float("nan")))


def lambda_gc_from_z(z_vals: np.ndarray | pd.Series) -> float:
    return _lambda_gc_from_z(z_vals)


def _memory_status_mb() -> str:
    """Return current RSS and process maxRSS for progress logs."""

    rss_mb = float("nan")
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_mb = float(line.split()[1]) / 1024.0
                    break
    except Exception as exc:
        warnings.warn(
            f"Could not read /proc/self/status for memory log: {exc}", RuntimeWarning
        )

    maxrss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes. The cluster is Linux,
    # but keep this robust for local developer runs.
    maxrss_mb = maxrss_raw / 1024.0 if maxrss_raw < 10**10 else maxrss_raw / (1024.0**2)
    if np.isfinite(rss_mb):
        return f"rss={rss_mb:.0f}MB maxrss={maxrss_mb:.0f}MB pid={os.getpid()}"
    return f"maxrss={maxrss_mb:.0f}MB pid={os.getpid()}"


def _array_sha256(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.dtype.str.encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _selected_predictor_fingerprint(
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


def _clade_blocks_payload(
    clade_blocks: list[np.ndarray] | None,
) -> list[list[int]] | None:
    if clade_blocks is None:
        return None
    return [
        list(map(int, np.asarray(block, dtype=int).tolist())) for block in clade_blocks
    ]


def lambda_gc_tail90_from_p(pvals: np.ndarray | pd.Series) -> float:
    value = lambda_tail_from_p(pvals, 0.10, empty=float("nan"))
    return float(value)


def _generate_chunk(entry: dict, ctx: dict) -> np.ndarray:
    mode = entry["mode"]
    sims = entry["size"]
    n_species = ctx["n_species"]
    if mode == "pagel":
        return np.asarray(
            simulate_lambda_nulls(
                entry["jax_key"], sims, ctx["phylo_cov"], ctx["lam_hat"]
            )
        ).reshape(-1)
    rng = np.random.default_rng(entry["np_seed"])
    if mode == "iid":
        return rng.standard_normal(n_species * sims)
    if mode == "clade":
        block_map = ctx.get("block_map")
        if block_map is None:
            raise ValueError(
                "Clade null mode requested but no species tree blocks were provided"
            )
        block_vals = rng.standard_normal((ctx["n_blocks"], sims))
        chunk = block_vals[block_map]
        noise = ctx.get("clade_noise", 0.0)
        if noise > 0:
            chunk += rng.standard_normal(chunk.shape) * noise
        return chunk.reshape(-1)
    raise ValueError(f"Unsupported null mode: {mode}")


def _build_plan(
    mode_sequence: list[str], total_draws: int, batch: int, seed: int
) -> tuple[list[dict], dict[str, int]]:
    base = total_draws // len(mode_sequence)
    rem = total_draws % len(mode_sequence)
    entry_targets: list[tuple[str, int]] = []
    for idx, mode in enumerate(mode_sequence):
        alloc = base + (1 if idx < rem else 0)
        if alloc > 0:
            entry_targets.append((mode, alloc))
    if not entry_targets:
        raise ValueError(
            "Number of null draws must be at least the number of mix components"
        )

    mode_counts: dict[str, int] = {}
    for mode, alloc in entry_targets:
        mode_counts[mode] = mode_counts.get(mode, 0) + alloc

    current_key = jax.random.PRNGKey(seed)
    np_seed = int(seed)
    plan: list[dict] = []
    batch = max(1, batch)
    for mode, alloc in entry_targets:
        remaining = alloc
        while remaining > 0:
            sims = min(batch, remaining)
            entry = {"mode": mode, "size": sims}
            if mode == "pagel":
                current_key, subkey = jax.random.split(current_key)
                entry["jax_key"] = subkey
            else:
                entry["np_seed"] = np_seed
                np_seed += 1
            plan.append(entry)
            remaining -= sims
    return plan, mode_counts


def _compute_null_stats(plan: list[dict], ctx: dict) -> dict:
    stats = {}
    for entry in plan:
        mode = entry["mode"]
        chunk = _generate_chunk(entry, ctx)
        info = stats.setdefault(mode, {"sum": 0.0, "sum_sq": 0.0, "count": 0})
        info["sum"] += float(chunk.sum())
        info["sum_sq"] += float(np.dot(chunk, chunk))
        info["count"] += chunk.size
    for info in stats.values():
        cnt = max(info["count"], 1)
        mean = info["sum"] / cnt
        var = max(info["sum_sq"] / cnt - mean**2, 1e-12)
        info["mean"] = mean
        info["std"] = math.sqrt(var)
    return stats


def _load_prep_bundle(prep_path: str) -> dict:
    return _pipeline_load_prep_bundle(prep_path)


def _use_pc_fallback(
    prep: dict,
    neff_threshold: float,
    *,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
) -> bool:
    pcs = prep.get("pc_covariates", None)
    if pcs is None or getattr(pcs, "size", 0) <= 0:
        return False
    if str(solver_backend) in {"pc_ridge", "pc_score", "reverse_score"}:
        return True
    if str(solver_backend) == "auto" and int(max_pql_dim) > 0:
        n = len(prep.get("phenotype", []))
        if n + 3 + int(getattr(pcs, "shape", [0, 0])[1]) > int(max_pql_dim):
            return True
    return bool(
        pcs is not None
        and getattr(pcs, "size", 0) > 0
        and prep.get("n_eff", np.nan) < neff_threshold
    )


def _permute_within_blocks(
    values: np.ndarray, blocks: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    out = np.asarray(values, float).copy()
    for block in blocks:
        block = np.asarray(block, dtype=int)
        if block.size > 1:
            out[block] = rng.permutation(out[block])
    return out


def _clade_permutation_indices(
    n_items: int,
    blocks: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    perm_idx = np.arange(int(n_items), dtype=int)
    for block in blocks:
        block = np.asarray(block, dtype=int)
        if block.size > 1:
            perm_idx[block] = rng.permutation(perm_idx[block])
    return perm_idx


def _resolve_solver_null_scheme(scheme: str, phenotype: np.ndarray) -> str:
    scheme = str(scheme).strip().lower()
    if scheme == "phylo_matched":
        return "liability" if is_binary_trait(phenotype) else "rank_match"
    return scheme


def _resolve_solver_null_binning(binning: str, resolved_scheme: str) -> str:
    binning = str(binning).strip().lower()
    if binning != "auto":
        return binning
    if resolved_scheme == "fixed_trait_clade":
        return "hybrid"
    if resolved_scheme in {"liability", "rank_match"}:
        return "matched"
    return "global"


def _is_response_null_scheme(resolved_scheme: str) -> bool:
    return resolved_scheme == "fixed_trait_clade"


def _generate_solver_null_batch(
    *,
    prep: dict,
    resolved_scheme: str,
    n_null: int,
    lam_hat: float,
    clade_blocks: list[np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    phenotype = np.asarray(prep["phenotype"], float)
    if n_null <= 0:
        return np.empty((0, phenotype.size), dtype=float)
    if resolved_scheme == "iid":
        return np.vstack([rng.permutation(phenotype) for _ in range(n_null)]).astype(
            float
        )
    if resolved_scheme == "clade":
        if clade_blocks is None:
            raise ValueError(
                "--species-tree is required for --solver-null-scheme clade"
            )
        return np.vstack(
            [
                _permute_within_blocks(phenotype, clade_blocks, rng)
                for _ in range(n_null)
            ]
        ).astype(float)
    if resolved_scheme == "liability":
        return simulate_liability_threshold_nulls(
            phenotype,
            np.asarray(prep["phylo_cov"], float),
            lam_hat,
            n_null,
            rng,
        )
    if resolved_scheme == "rank_match":
        return simulate_rank_matched_nulls(
            phenotype,
            np.asarray(prep["phylo_cov"], float),
            lam_hat,
            n_null,
            rng,
        )
    raise ValueError(f"Unsupported solver null scheme: {resolved_scheme}")


def _generate_solver_response_permutation_indices(
    *,
    n_species: int,
    resolved_scheme: str,
    n_null: int,
    clade_blocks: list[np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray | None:
    if not _is_response_null_scheme(resolved_scheme):
        return None
    if n_null <= 0:
        return np.empty((0, int(n_species)), dtype=int)
    if resolved_scheme == "fixed_trait_clade":
        if clade_blocks is None:
            raise ValueError(
                "--species-tree is required for --solver-null-scheme fixed_trait_clade"
            )
        return np.vstack(
            [
                _clade_permutation_indices(n_species, clade_blocks, rng)
                for _ in range(n_null)
            ]
        ).astype(int)
    raise ValueError(f"Unsupported solver response null scheme: {resolved_scheme}")


def _presence_bin_id(prevalence: float, n_bins: int) -> str:
    n_bins = max(1, int(n_bins))
    idx = int(np.floor(float(prevalence) * n_bins))
    idx = min(max(idx, 0), n_bins - 1)
    return f"p{idx:02d}"


def _quantile_edges(values: list[float], n_bins: int) -> list[float]:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if vals.size == 0:
        return [0.0, 1.0]
    n_bins = max(1, int(n_bins))
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(vals, qs).astype(float)
    return [float(x) for x in edges]


def _edge_bin(value: float, edges: list[float]) -> int:
    arr = np.asarray(edges, dtype=float)
    if arr.size <= 2 or not np.isfinite(value) or float(arr[-1]) <= float(arr[0]):
        return 0
    idx = int(np.searchsorted(arr[1:-1], float(value), side="right"))
    return min(max(idx, 0), arr.size - 2)


def _build_solver_bin_metadata(
    predictor_map: dict[str, object],
    candidate_ids: set[str],
    *,
    presence_bins: int,
    copy_bins: int,
    args: argparse.Namespace | None = None,
) -> tuple[dict[str, dict[str, dict]], dict[str, object]]:
    mode_meta: dict[str, dict[str, dict]] = {}
    count_stats: dict[str, dict[str, list[float]]] = {}

    for og_id, predictor in predictor_map.items():
        if og_id not in candidate_ids:
            continue
        for mode_name, (response, _) in _mode_responses_for_predictor(
            og_id, predictor, args
        ).items():
            mode_meta.setdefault(mode_name, {})
            values = np.asarray(response, dtype=float)
            n = max(int(values.size), 1)
            if is_presence_mode(mode_name):
                n_present = int(np.sum(values > 0))
                prevalence = float(n_present / n)
                mode_meta[mode_name][og_id] = {
                    "bin": _presence_bin_id(prevalence, presence_bins),
                    "prevalence": prevalence,
                    "n_present": n_present,
                    "valid_representative": bool(0 < n_present < n),
                }
            else:
                mean_count = float(np.nanmean(values)) if values.size else float("nan")
                zero_fraction = (
                    float(np.mean(values <= 0)) if values.size else float("nan")
                )
                count_stats.setdefault(mode_name, {"means": [], "zeros": []})
                count_stats[mode_name]["means"].append(mean_count)
                count_stats[mode_name]["zeros"].append(zero_fraction)
                mode_meta[mode_name][og_id] = {
                    "mean_count": mean_count,
                    "zero_fraction": zero_fraction,
                    "valid_representative": bool(
                        np.isfinite(mean_count) and np.nanvar(values) > 0
                    ),
                }

    bin_payload: dict[str, object] = {}
    for mode_name, entries in mode_meta.items():
        if is_presence_mode(mode_name):
            bin_payload[mode_name] = {
                "type": "fixed_prevalence",
                "n_bins": max(1, int(presence_bins)),
                "edges": np.linspace(0.0, 1.0, max(1, int(presence_bins)) + 1).tolist(),
            }
            continue
        stats = count_stats.get(mode_name, {"means": [], "zeros": []})
        mean_edges = _quantile_edges(stats["means"], copy_bins)
        zero_edges = _quantile_edges(stats["zeros"], copy_bins)
        for meta in entries.values():
            mean_bin = _edge_bin(float(meta["mean_count"]), mean_edges)
            zero_bin = _edge_bin(float(meta["zero_fraction"]), zero_edges)
            meta["bin"] = f"m{mean_bin:02d}_z{zero_bin:02d}"
        bin_payload[mode_name] = {
            "type": "quantile_mean_count_x_zero_fraction",
            "n_bins": max(1, int(copy_bins)),
            "mean_count_edges": mean_edges,
            "zero_fraction_edges": zero_edges,
        }
    return mode_meta, bin_payload


def _feature_matrix_paths_for_args(
    args: argparse.Namespace,
) -> tuple[str | None, str | None]:
    feature_matrix = getattr(args, "feature_matrix", None)
    feature_metadata = getattr(args, "feature_metadata", None)
    if getattr(args, "solver_meta", None) and Path(args.solver_meta).exists():
        with open(args.solver_meta) as fh:
            meta = json.load(fh)
        feature_matrix = feature_matrix or meta.get("feature_matrix")
        feature_metadata = feature_metadata or meta.get("feature_metadata")
    return feature_matrix, feature_metadata


def _stream_feature_solver_metadata(
    args: argparse.Namespace,
    species_list: list[str],
    candidate_ids: set[str],
    *,
    presence_bins: int,
    copy_bins: int,
) -> tuple[dict[str, dict[str, dict]], dict[str, object], list[dict[str, object]]]:
    """Summarize feature predictors for null representative selection."""

    feature_matrix, feature_metadata = _feature_matrix_paths_for_args(args)
    if not feature_matrix:
        raise ValueError("No feature matrix is available for streaming metadata")

    mode_meta: dict[str, dict[str, dict]] = {}
    count_stats: dict[str, dict[str, list[float]]] = {}
    global_meta: list[dict[str, object]] = []
    seen_global: set[str] = set()
    metadata_by_id: dict[str, dict] = {}
    if getattr(args, "matrix_cache", None):
        store = MatrixStore(
            matrix_path=None,
            cache_path=getattr(args, "matrix_cache", None),
            species_list=species_list,
            metadata_path=feature_metadata,
            sep=getattr(args, "feature_matrix_sep", "\t"),
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type=getattr(args, "feature_type", "orthogroup"),
        )
        feature_iter = store.iter_rows(row_ids=candidate_ids)
    else:
        feature_iter = iter_feature_matrix_rows(
            feature_matrix,
            species_list,
            metadata_path=feature_metadata,
            sep=getattr(args, "feature_matrix_sep", "\t"),
            chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
            feature_ids=candidate_ids,
        )

    for feature in feature_iter:
        feature_id = getattr(feature, "feature_id", None)
        if feature_id is None:
            feature_id = feature.row_id
        og_id = str(feature_id)
        metadata = feature.metadata
        counts = np.asarray(feature.counts, float)
        metadata_by_id[og_id] = metadata
        feature_type = str(metadata.get("feature_type", "orthogroup"))
        for mode_name, response, _family in mode_specs_for_feature(
            counts, feature_type
        ):
            values = np.asarray(response, dtype=float)
            n = max(int(values.size), 1)
            if og_id not in seen_global:
                first_present = int(np.sum(values > 0))
                if first_present > 0:
                    global_meta.append(
                        {
                            "og_id": og_id,
                            "n_present": first_present,
                            "prevalence": float(first_present / n),
                        }
                    )
                seen_global.add(og_id)
            mode_meta.setdefault(mode_name, {})
            if is_presence_mode(mode_name):
                n_present = int(np.sum(values > 0))
                prevalence = float(n_present / n)
                mode_meta[mode_name][og_id] = {
                    "bin": _presence_bin_id(prevalence, presence_bins),
                    "prevalence": prevalence,
                    "n_present": n_present,
                    "valid_representative": bool(0 < n_present < n),
                }
            else:
                mean_count = float(np.nanmean(values)) if values.size else float("nan")
                zero_fraction = (
                    float(np.mean(values <= 0)) if values.size else float("nan")
                )
                count_stats.setdefault(mode_name, {"means": [], "zeros": []})
                count_stats[mode_name]["means"].append(mean_count)
                count_stats[mode_name]["zeros"].append(zero_fraction)
                mode_meta[mode_name][og_id] = {
                    "mean_count": mean_count,
                    "zero_fraction": zero_fraction,
                    "valid_representative": bool(
                        np.isfinite(mean_count) and np.nanvar(values) > 0
                    ),
                }

    args._feature_metadata_by_id = metadata_by_id
    bin_payload: dict[str, object] = {}
    for mode_name, entries in mode_meta.items():
        if is_presence_mode(mode_name):
            bin_payload[mode_name] = {
                "type": "fixed_prevalence",
                "n_bins": max(1, int(presence_bins)),
                "edges": np.linspace(0.0, 1.0, max(1, int(presence_bins)) + 1).tolist(),
            }
            continue
        stats = count_stats.get(mode_name, {"means": [], "zeros": []})
        mean_edges = _quantile_edges(stats["means"], copy_bins)
        zero_edges = _quantile_edges(stats["zeros"], copy_bins)
        for meta in entries.values():
            mean_bin = _edge_bin(float(meta["mean_count"]), mean_edges)
            zero_bin = _edge_bin(float(meta["zero_fraction"]), zero_edges)
            meta["bin"] = f"m{mean_bin:02d}_z{zero_bin:02d}"
        bin_payload[mode_name] = {
            "type": "quantile_mean_count_x_zero_fraction",
            "n_bins": max(1, int(copy_bins)),
            "mean_count_edges": mean_edges,
            "zero_fraction_edges": zero_edges,
        }
    return mode_meta, bin_payload, global_meta


def _stream_count_solver_metadata(
    args: argparse.Namespace,
    species_list: list[str],
    candidate_ids: set[str],
    *,
    presence_bins: int,
    copy_bins: int,
) -> tuple[dict[str, dict[str, dict]], dict[str, object], list[dict[str, object]]]:
    """Summarize count-matrix predictors without materializing the matrix."""

    store = MatrixStore(
        matrix_path=getattr(args, "count_matrix", None),
        cache_path=getattr(args, "matrix_cache", None),
        species_list=species_list,
        sep=getattr(args, "count_matrix_sep", None),
        chunksize=getattr(args, "matrix_read_batch_size", 20000),
        default_feature_type="orthogroup",
    )
    predictor_map: dict[str, object] = {}
    for row in store.iter_rows(row_ids=candidate_ids):
        predictor_map[str(row.row_id)] = tuple(
            np.asarray(x, float) for x in matrix_to_predictors(row.counts)
        )
    return _build_solver_bin_metadata(
        predictor_map,
        candidate_ids,
        presence_bins=presence_bins,
        copy_bins=copy_bins,
        args=args,
    ) + (
        [
            {
                "og_id": og_id,
                "n_present": int(np.sum(pred[0] > 0)),
                "prevalence": float(np.mean(pred[0] > 0)),
            }
            for og_id, pred in predictor_map.items()
            if int(np.sum(pred[0] > 0)) > 0
        ],
    )


def _select_solver_null_orthogroups_from_meta(
    meta: list[dict[str, object]],
    n_select: int,
    seed: int,
) -> list[str]:
    if not meta:
        raise ValueError(
            "No overlapping orthogroups available for solver-permutation calibration"
        )
    if n_select <= 0 or n_select >= len(meta):
        return sorted(str(m["og_id"]) for m in meta)

    rng = np.random.default_rng(seed)
    p_vals = np.array([float(m["prevalence"]) for m in meta], dtype=float)
    n_vals = np.array([float(m["n_present"]) for m in meta], dtype=float)
    p_edges = np.quantile(p_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    n_edges = np.quantile(n_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])

    def _bin(value: float, edges: np.ndarray) -> int:
        for i in range(len(edges) - 1):
            if value <= edges[i + 1] or i == len(edges) - 2:
                return i
        return len(edges) - 2

    bins: dict[tuple[int, int], list[str]] = {}
    for item in meta:
        key = (
            _bin(float(item["prevalence"]), p_edges),
            _bin(float(item["n_present"]), n_edges),
        )
        bins.setdefault(key, []).append(str(item["og_id"]))

    non_empty = [k for k, v in bins.items() if v]
    base = n_select // len(non_empty)
    rem = n_select % len(non_empty)
    selected: list[str] = []
    for idx, key in enumerate(sorted(non_empty)):
        pool = bins[key][:]
        rng.shuffle(pool)
        quota = base + (1 if idx < rem else 0)
        selected.extend(pool[: min(len(pool), quota)])
    return sorted(set(selected))


def _attach_solver_raw_p_metadata(
    mode_meta: dict[str, dict[str, dict]],
    df: pd.DataFrame,
) -> None:
    p_col = None
    for candidate in ("p_value_raw", "wald_p", "p_value", "p_val"):
        if candidate in df.columns:
            p_col = candidate
            break
    if p_col is None or "orthogroup_id" not in df.columns:
        return

    mode_alias = {
        "presence": "presence_absence",
        "presence_absence": "presence_absence",
        "copy": "copy_number",
        "copynumber": "copy_number",
        "copy_number": "copy_number",
    }
    tmp = df.copy()
    tmp["_solver_mode"] = tmp.get(
        "test_mode", pd.Series("presence_absence", index=tmp.index)
    ).map(lambda x: mode_alias.get(str(x), str(x)))
    tmp["_solver_raw_p"] = pd.to_numeric(tmp[p_col], errors="coerce")
    grouped = tmp.groupby(["_solver_mode", tmp["orthogroup_id"].astype(str)])[
        "_solver_raw_p"
    ].min()
    for (mode_name, og_id), raw_p in grouped.items():
        meta = mode_meta.get(str(mode_name), {}).get(str(og_id))
        if meta is not None:
            meta["observed_raw_p"] = (
                float(raw_p) if np.isfinite(raw_p) else float("nan")
            )


def _select_representatives_by_bin(
    mode_meta: dict[str, dict],
    *,
    n_select: int,
    reps_per_bin: int,
    seed: int,
    min_raw_p: float = 0.0,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    pools: dict[str, list[str]] = {}
    threshold = max(0.0, float(min_raw_p))
    if threshold <= 0.0:
        for og_id, meta in mode_meta.items():
            if not meta.get("valid_representative", False):
                continue
            pools.setdefault(str(meta["bin"]), []).append(str(og_id))
        for pool in pools.values():
            rng.shuffle(pool)
    else:
        neutral: dict[str, list[str]] = {}
        fallback: dict[str, list[tuple[float, str]]] = {}
        for og_id, meta in mode_meta.items():
            if not meta.get("valid_representative", False):
                continue
            bin_id = str(meta["bin"])
            raw_p = float(meta.get("observed_raw_p", float("nan")))
            if np.isfinite(raw_p) and raw_p >= threshold:
                neutral.setdefault(bin_id, []).append(str(og_id))
            else:
                score = raw_p if np.isfinite(raw_p) else -1.0
                fallback.setdefault(bin_id, []).append((score, str(og_id)))
        for bin_id in sorted(set(neutral) | set(fallback)):
            pool = neutral.get(bin_id, [])[:]
            rng.shuffle(pool)
            fallback_pool = [
                og_id for _, og_id in sorted(fallback.get(bin_id, []), reverse=True)
            ]
            pools[bin_id] = pool + [
                og_id for og_id in fallback_pool if og_id not in set(pool)
            ]

    reps_per_bin = max(1, int(reps_per_bin))
    cap = (
        int(n_select)
        if int(n_select) > 0
        else sum(min(len(v), reps_per_bin) for v in pools.values())
    )
    selected: dict[str, list[str]] = {bin_id: [] for bin_id in sorted(pools)}
    while sum(len(v) for v in selected.values()) < cap:
        added = False
        for bin_id in sorted(pools):
            if len(selected[bin_id]) >= reps_per_bin:
                continue
            if len(selected[bin_id]) >= len(pools[bin_id]):
                continue
            selected[bin_id].append(pools[bin_id][len(selected[bin_id])])
            added = True
            if sum(len(v) for v in selected.values()) >= cap:
                break
        if not added:
            break
    return {k: v for k, v in selected.items() if v}


_SOLVER_DESIGN_CACHE: dict[
    tuple, tuple[np.ndarray, np.ndarray | None, np.ndarray | None]
] = {}


def _cached_solver_design(
    *,
    prep: dict,
    phenotype: np.ndarray,
    neff_threshold: float,
    bridge_scale: float,
    bridge_r2_disable: float,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Cache null-phenotype design matrices and bridge weights.

    Solver-permutation calibration reuses each null phenotype across many
    representative orthogroups. The phenotype-derived design and bridge weights
    are identical across those solves, so caching removes repeated matrix
    assembly and phylogenetic bridge-weight inversion without changing model
    inputs.
    """

    phenotype_arr = np.asarray(phenotype, dtype=np.float64).reshape(-1)
    scalable_backend = str(solver_backend) in {
        "pc_ridge",
        "ridge",
        "pc_score",
        "reverse_score",
    } or (
        str(solver_backend) == "auto"
        and int(max_pql_dim) > 0
        and phenotype_arr.shape[0] + 3 > int(max_pql_dim)
    )
    use_pc = _use_pc_fallback(
        prep,
        neff_threshold,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
    )
    pcs = prep.get("pc_covariates", None)
    base_covs = prep.get("covariates")
    busco = prep.get("busco")
    phylo_cov = prep.get("phylo_cov")
    key = (
        phenotype_arr.shape,
        phenotype_arr.tobytes(),
        bool(use_pc),
        id(pcs),
        id(base_covs),
        id(busco),
        id(phylo_cov),
        round(float(neff_threshold), 12),
        round(float(bridge_scale), 12),
        round(float(bridge_r2_disable), 12),
        str(solver_backend),
        int(max_pql_dim),
    )
    cached = _SOLVER_DESIGN_CACHE.get(key)
    if cached is not None:
        return cached

    extra_covs = pcs if use_pc else base_covs
    if use_pc and base_covs is not None:
        extra_covs = np.column_stack([base_covs, pcs])

    x_pheno, covs = assemble_design_matrix(
        phenotype_arr,
        busco_completeness=busco,
        extra_covariates=extra_covs,
    )
    weights = None
    if not use_pc and not scalable_backend:
        weights = compute_bridge_weights(
            phenotype_arr,
            np.asarray(phylo_cov, float),
            scale=bridge_scale,
            r2_disable=bridge_r2_disable,
        )

    cached = (x_pheno, covs, weights)
    _SOLVER_DESIGN_CACHE[key] = cached
    return cached


def _solver_result_for_mode(
    *,
    prep: dict,
    phenotype: np.ndarray,
    response: np.ndarray,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho_blend: float,
    pad_length: int,
    bridge_scale: float,
    bridge_r2_disable: float,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
) -> dict:
    x_pheno, covs, weights = _cached_solver_design(
        prep=prep,
        phenotype=phenotype,
        neff_threshold=neff_threshold,
        bridge_scale=bridge_scale,
        bridge_r2_disable=bridge_r2_disable,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
    )

    if str(solver_backend) in {"reverse_score", "pc_score"}:
        return solve_reverse_score(
            x_pheno,
            np.asarray(response, float),
            covariates=covs,
            sample_weight=weights,
            ridge_lambda=ridge_lambda,
            feature_family=family,
        )

    return solve_glmm_robust(
        x_pheno,
        np.asarray(response, float),
        np.asarray(prep["phylo_cov"], float),
        covariates=covs,
        weights=weights,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho_blend=rho_blend,
        pad_to_n=pad_length,
        solver_backend=solver_backend,
        options=SolverOptions(
            ridge_lambda=ridge_lambda,
            max_pql_dim=int(max_pql_dim),
            solver_backend=str(solver_backend),
            pql_iterations=int(pql_iterations),
            maxiter=int(solver_maxiter),
            firth_policy=str(firth_policy),
            use_firth=str(firth_policy).lower() != "never",
            firth_max_iter=int(firth_max_iter),
            firth_tol=float(firth_tol),
        ),
    )


def _load_predictor_map(
    args: argparse.Namespace,
    species_list: list[str],
    feature_id_subset: set[str] | list[str] | None = None,
) -> dict[str, object]:
    predictors: dict[str, object] = {}
    feature_matrix = getattr(args, "feature_matrix", None)
    feature_metadata = getattr(args, "feature_metadata", None)
    if getattr(args, "solver_meta", None) and Path(args.solver_meta).exists():
        with open(args.solver_meta) as fh:
            meta = json.load(fh)
        feature_matrix = feature_matrix or meta.get("feature_matrix")
        feature_metadata = feature_metadata or meta.get("feature_metadata")
    if feature_matrix:
        requested = (
            None if feature_id_subset is None else {str(x) for x in feature_id_subset}
        )
        if getattr(args, "matrix_cache", None):
            store = MatrixStore(
                matrix_path=None,
                cache_path=getattr(args, "matrix_cache", None),
                species_list=species_list,
                metadata_path=feature_metadata,
                sep=getattr(args, "feature_matrix_sep", "\t"),
                chunksize=getattr(args, "matrix_read_batch_size", 20000),
                default_feature_type=getattr(args, "feature_type", "orthogroup"),
            )
            metadata = {}
            for row in store.iter_rows(row_ids=requested):
                predictors[str(row.row_id)] = np.asarray(row.counts, float)
                metadata[str(row.row_id)] = row.metadata
            args._feature_metadata_by_id = metadata
            return predictors

        if requested is not None:
            metadata: dict[str, dict] = {}
            for feature in iter_feature_matrix_rows(
                feature_matrix,
                species_list,
                metadata_path=feature_metadata,
                sep=getattr(args, "feature_matrix_sep", "\t"),
                chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
                feature_ids=requested,
            ):
                predictors[str(feature.feature_id)] = np.asarray(feature.counts, float)
                metadata[str(feature.feature_id)] = feature.metadata
            args._feature_metadata_by_id = metadata
            return predictors

        feature_ids, counts, metadata = load_feature_bundle(
            feature_matrix,
            species_list,
            metadata_path=feature_metadata,
            sep=getattr(args, "feature_matrix_sep", "\t"),
        )
        args._feature_metadata_by_id = metadata
        for feature_id, row in zip(feature_ids, counts):
            predictors[str(feature_id)] = np.asarray(row, float)
        return predictors

    if getattr(args, "count_matrix", None):
        requested = (
            None if feature_id_subset is None else {str(x) for x in feature_id_subset}
        )
        if requested is not None or getattr(args, "matrix_cache", None):
            store = MatrixStore(
                matrix_path=(
                    args.count_matrix
                    if not getattr(args, "matrix_cache", None)
                    else None
                ),
                cache_path=getattr(args, "matrix_cache", None),
                species_list=species_list,
                sep=args.count_matrix_sep,
                chunksize=getattr(args, "matrix_read_batch_size", 20000),
                default_feature_type="orthogroup",
            )
            for row in store.iter_rows(row_ids=requested):
                predictors[str(row.row_id)] = tuple(
                    np.asarray(x, float) for x in matrix_to_predictors(row.counts)
                )
            return predictors
        family_ids, counts = load_count_matrix(
            args.count_matrix, species_list, sep=args.count_matrix_sep
        )
        for fam_id, row in zip(family_ids, counts):
            predictors[str(fam_id)] = tuple(
                np.asarray(x, float) for x in matrix_to_predictors(row)
            )
        return predictors

    if getattr(args, "gene_tree_list", None):
        with open(args.gene_tree_list, "r", encoding="utf-8") as fh:
            tree_paths = [Path(line.strip()) for line in fh if line.strip()]
    else:
        tree_paths = [Path(p) for p in glob.glob(args.gene_tree_glob)]

    for tree_path in sorted(tree_paths):
        try:
            tree = dendropy.Tree.get(
                path=str(tree_path),
                schema="newick",
                preserve_underscores=True,
                suppress_internal_node_taxa=True,
                suppress_leaf_node_taxa=True,
                rooting="force-rooted",
            )
            x_presence, x_copynumber = generate_predictors_from_tree(tree, species_list)
            predictors[tree_path.name.replace("_tree.txt", "")] = (
                np.asarray(x_presence, float),
                np.asarray(x_copynumber, float),
            )
        except Exception as exc:
            warnings.warn(
                "Skipping gene tree during solver calibration predictor loading: "
                f"path={tree_path}, error={type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
    return predictors


def _feature_metadata_for_args(args: argparse.Namespace) -> dict[str, dict]:
    return getattr(args, "_feature_metadata_by_id", {}) or {}


def _mode_responses_for_predictor(
    og_id: str, predictor: object, args: argparse.Namespace | None = None
) -> dict[str, tuple[np.ndarray, str]]:
    if isinstance(predictor, tuple):
        return {
            "presence_absence": (np.asarray(predictor[0], float), "bernoulli"),
            "copy_number": (np.asarray(predictor[1], float), "poisson"),
        }
    metadata = {}
    if args is not None:
        metadata = _feature_metadata_for_args(args).get(str(og_id), {})
    feature_type = str(metadata.get("feature_type", "orthogroup"))
    return {
        mode: (np.asarray(response, float), family)
        for mode, response, family in mode_specs_for_feature(
            np.asarray(predictor, float), feature_type
        )
    }


def _iter_predictor_batches(
    args: argparse.Namespace,
    species_list: list[str],
    feature_ids: set[str],
    *,
    batch_size: int,
):
    """Yield predictor batches without forcing large matrices fully into memory."""

    feature_matrix, feature_metadata = _feature_matrix_paths_for_args(args)
    requested = {str(x) for x in feature_ids}
    batch: list[tuple[str, object]] = []

    def _emit(item: tuple[str, object]):
        batch.append(item)
        if len(batch) >= max(1, int(batch_size)):
            out = batch[:]
            batch.clear()
            return out
        return None

    if feature_matrix:
        if getattr(args, "matrix_cache", None):
            store = MatrixStore(
                matrix_path=None,
                cache_path=getattr(args, "matrix_cache", None),
                species_list=species_list,
                metadata_path=feature_metadata,
                sep=getattr(args, "feature_matrix_sep", "\t"),
                chunksize=getattr(args, "matrix_read_batch_size", 20000),
                default_feature_type=getattr(args, "feature_type", "orthogroup"),
            )
            metadata = {}
            for row in store.iter_rows(row_ids=requested):
                row_id = str(row.row_id)
                metadata[row_id] = row.metadata
                emitted = _emit((row_id, np.asarray(row.counts, float)))
                if emitted is not None:
                    args._feature_metadata_by_id = metadata
                    yield emitted
            args._feature_metadata_by_id = metadata
        else:
            metadata = {}
            for feature in iter_feature_matrix_rows(
                feature_matrix,
                species_list,
                metadata_path=feature_metadata,
                sep=getattr(args, "feature_matrix_sep", "\t"),
                chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
                feature_ids=requested,
            ):
                row_id = str(feature.feature_id)
                metadata[row_id] = feature.metadata
                emitted = _emit((row_id, np.asarray(feature.counts, float)))
                if emitted is not None:
                    args._feature_metadata_by_id = metadata
                    yield emitted
            args._feature_metadata_by_id = metadata
    elif getattr(args, "count_matrix", None) or getattr(args, "matrix_cache", None):
        store = MatrixStore(
            matrix_path=(
                getattr(args, "count_matrix", None)
                if not getattr(args, "matrix_cache", None)
                else None
            ),
            cache_path=getattr(args, "matrix_cache", None),
            species_list=species_list,
            sep=getattr(args, "count_matrix_sep", None),
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type="orthogroup",
        )
        for row in store.iter_rows(row_ids=requested):
            emitted = _emit(
                (
                    str(row.row_id),
                    tuple(
                        np.asarray(x, float) for x in matrix_to_predictors(row.counts)
                    ),
                )
            )
            if emitted is not None:
                yield emitted
    else:
        predictor_map = _load_predictor_map(args, species_list, requested)
        for item in predictor_map.items():
            emitted = _emit(item)
            if emitted is not None:
                yield emitted

    if batch:
        yield batch


def _select_solver_null_orthogroups(
    predictor_map: dict[str, object],
    candidate_ids: set[str],
    n_select: int,
    seed: int,
) -> list[str]:
    meta = []
    for og_id, predictor in predictor_map.items():
        if og_id not in candidate_ids:
            continue
        responses = _mode_responses_for_predictor(og_id, predictor)
        first_response = next(iter(responses.values()))[0]
        n_present = int(np.sum(np.asarray(first_response) > 0))
        if n_present <= 0:
            continue
        prevalence = float(np.mean(np.asarray(first_response) > 0))
        meta.append({"og_id": og_id, "n_present": n_present, "prevalence": prevalence})

    if not meta:
        raise ValueError(
            "No overlapping orthogroups available for solver-permutation calibration"
        )

    if n_select <= 0 or n_select >= len(meta):
        return sorted(m["og_id"] for m in meta)

    rng = np.random.default_rng(seed)
    p_vals = np.array([m["prevalence"] for m in meta], dtype=float)
    n_vals = np.array([m["n_present"] for m in meta], dtype=float)
    p_edges = np.quantile(p_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    n_edges = np.quantile(n_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])

    def _bin(value: float, edges: np.ndarray) -> int:
        for i in range(len(edges) - 1):
            if value <= edges[i + 1] or i == len(edges) - 2:
                return i
        return len(edges) - 2

    bins: dict[tuple[int, int], list[str]] = {}
    for m in meta:
        key = (_bin(m["prevalence"], p_edges), _bin(m["n_present"], n_edges))
        bins.setdefault(key, []).append(m["og_id"])

    non_empty = [k for k, v in bins.items() if v]
    base = n_select // len(non_empty)
    rem = n_select % len(non_empty)
    selected: list[str] = []
    for idx, key in enumerate(sorted(non_empty)):
        pool = bins[key][:]
        rng.shuffle(pool)
        quota = base + (1 if idx < rem else 0)
        selected.extend(pool[: min(len(pool), quota)])
    return sorted(set(selected))


def _mid_p_from_abs(obs_z: float, null_z: np.ndarray) -> float:
    return mid_p_from_abs(obs_z, null_z)


def _calibrate_mode_from_pooled_null(
    obs_z: np.ndarray,
    null_z: np.ndarray,
    *,
    min_pool: int,
) -> tuple[np.ndarray, dict[str, object]]:
    obs = np.asarray(obs_z, dtype=float)
    null_pool = np.asarray(null_z, dtype=float)
    null_pool = null_pool[np.isfinite(null_pool)]
    abs_obs = np.abs(obs)

    if null_pool.size == 0:
        return np.full(obs.shape, np.nan, dtype=float), {
            "mode": "solver_permutation_unavailable",
            "z_input": "abs_z_score",
            "null_pool_size": 0,
            "z": [],
            "p": [],
        }

    p_emp = mid_p_from_abs_array(obs, null_pool)
    finite_pairs = np.isfinite(abs_obs) & np.isfinite(p_emp)
    unique_obs = (
        np.unique(abs_obs[finite_pairs])
        if np.any(finite_pairs)
        else np.array([], dtype=float)
    )

    if null_pool.size < min_pool or unique_obs.size < 2:
        return p_emp, {
            "mode": "solver_permutation_pooled_empirical",
            "z_input": "abs_z_score",
            "null_pool_size": int(null_pool.size),
            "z": [],
            "p": [],
        }

    z_grid, p_grid = isotonic_decreasing_fit(abs_obs[finite_pairs], p_emp[finite_pairs])
    p_cal = apply_isotonic_calibrator(abs_obs, {"z": z_grid, "p": p_grid})
    return p_cal, {
        "mode": "solver_permutation_pooled_isotonic",
        "z_input": "abs_z_score",
        "null_pool_size": int(null_pool.size),
        "z": z_grid.tolist(),
        "p": p_grid.tolist(),
    }


PVAL_ADD_COLUMNS = [
    "pval_adds_version",
    "score_beta",
    "score_se",
    "score_z",
    "score_p_asymptotic",
    "score_status",
    "score_p_empirical",
    "score_q_empirical",
    "score_null_pool_size",
    "score_empirical_status",
    "score_p_spa",
    "score_spa_status",
    "score_spa_iterations",
    "p_tail_extrapolated",
    "tail_fit_status",
    "tail_fit_n_exceedances",
    "tail_fit_threshold_abs_z",
    "rank_abs_z",
    "rank_score_p_asymptotic",
    "rank_score_p_spa",
    "rank_score_p_empirical",
    "rank_tail_extrapolated",
    "rank_empirical_then_abs_z",
]


def _empty_pval_add_columns(out: pd.DataFrame) -> pd.DataFrame:
    out["pval_adds_version"] = "v1"
    for col in [
        "score_beta",
        "score_se",
        "score_z",
        "score_p_asymptotic",
        "score_p_empirical",
        "score_q_empirical",
        "score_null_pool_size",
        "score_p_spa",
        "score_spa_iterations",
        "p_tail_extrapolated",
        "tail_fit_n_exceedances",
        "tail_fit_threshold_abs_z",
    ]:
        out[col] = np.nan
    out["score_status"] = "not_computed"
    out["score_empirical_status"] = "not_computed"
    out["score_spa_status"] = "not_computed"
    out["tail_fit_status"] = "not_computed"
    return out


def _add_observed_score_fields(
    out: pd.DataFrame,
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
) -> pd.DataFrame:
    species_list = prep.get("species_list")
    if not species_list or "orthogroup_id" not in out.columns:
        out["score_status"] = "feature_source_missing"
        return out
    feature_matrix, _feature_metadata = _feature_matrix_paths_for_args(args)
    has_feature_source = bool(
        feature_matrix
        or getattr(args, "count_matrix", None)
        or getattr(args, "matrix_cache", None)
        or getattr(args, "gene_tree_list", None)
        or getattr(args, "gene_tree_glob", None)
    )
    if not has_feature_source:
        out["score_status"] = "feature_source_missing"
        return out

    wanted_pairs = {
        (str(row.orthogroup_id), str(row.test_mode))
        for row in out[["orthogroup_id", "test_mode"]].itertuples(index=False)
    }
    wanted_ids = {og_id for og_id, _mode in wanted_pairs}
    observed: dict[tuple[str, str], dict[str, object]] = {}
    x_pheno, covs, weights = _cached_solver_design(
        prep=prep,
        phenotype=np.asarray(prep["phenotype"], float),
        neff_threshold=args.neff_threshold,
        bridge_scale=args.bridge_scale,
        bridge_r2_disable=args.bridge_r2_disable,
        solver_backend="reverse_score",
        max_pql_dim=getattr(args, "max_pql_dim", 512),
    )

    batch_size = max(1, int(getattr(args, "pval_adds_batch_size", 20000)))
    for predictor_batch in _iter_predictor_batches(
        args, species_list, wanted_ids, batch_size=batch_size
    ):
        by_mode: dict[str, list[tuple[str, np.ndarray, str]]] = {}
        for og_id, predictor in predictor_batch:
            for mode_name, (response, family) in _mode_responses_for_predictor(
                og_id, predictor, args
            ).items():
                if (og_id, mode_name) in wanted_pairs:
                    by_mode.setdefault(mode_name, []).append(
                        (og_id, np.asarray(response, float), family)
                    )
        for mode_name, rows in by_mode.items():
            features = np.vstack([row[1] for row in rows])
            families = [row[2] for row in rows]
            try:
                results = solve_reverse_score_batch(
                    x_pheno,
                    features,
                    covariates=covs,
                    sample_weight=weights,
                    ridge_lambda=args.ridge_lambda,
                    trait_family="auto",
                    feature_families=families,
                )
            except Exception as exc:
                for og_id, _response, _family in rows:
                    observed[(og_id, mode_name)] = {
                        "score_status": f"error:{type(exc).__name__}"
                    }
                continue
            for (og_id, _response, _family), res in zip(rows, results):
                z_val = float(res.get("z_beta", np.nan))
                observed[(og_id, mode_name)] = {
                    "score_beta": res.get("beta", np.nan),
                    "score_se": res.get("se_beta", np.nan),
                    "score_z": z_val,
                    "score_p_asymptotic": res.get("p_value", np.nan),
                    "score_p_spa": res.get("score_p_spa", np.nan),
                    "score_spa_status": res.get("score_spa_status", "not_computed"),
                    "score_spa_iterations": res.get("score_spa_iterations", 0),
                    "score_status": (
                        "ok"
                        if bool(res.get("success")) and np.isfinite(z_val)
                        else str(res.get("solver_condition", "failed"))
                    ),
                }

    keys = list(zip(out["orthogroup_id"].astype(str), out["test_mode"].astype(str)))
    for col in [
        "score_beta",
        "score_se",
        "score_z",
        "score_p_asymptotic",
        "score_p_spa",
        "score_spa_iterations",
    ]:
        out[col] = [observed.get(key, {}).get(col, np.nan) for key in keys]
    out["score_status"] = [
        observed.get(key, {}).get("score_status", "feature_missing") for key in keys
    ]
    out["score_spa_status"] = [
        observed.get(key, {}).get("score_spa_status", "feature_missing") for key in keys
    ]
    return out


def _load_solver_null_pools_for_column(
    paths: list[Path],
    expected_hash: str | set[str] | list[str],
    *,
    column: str,
    expected_compatibility_hash: str | set[str] | list[str] | None = None,
) -> dict[str, dict[str, list[float]]] | None:
    pools: dict[str, dict[str, list[float]]] = {
        "presence_absence": {},
        "copy_number": {},
    }
    found = False
    for path in paths:
        sub = _read_solver_null_shard(path)
        _validate_solver_null_shard(
            sub, path, expected_hash, expected_compatibility_hash
        )
        if column not in sub.columns:
            continue
        found = True
        for row in sub.itertuples(index=False):
            mode = str(getattr(row, "mode"))
            bin_id = str(getattr(row, "bin_id"))
            value = float(getattr(row, column))
            if np.isfinite(value):
                pools.setdefault(mode, {}).setdefault(bin_id, []).append(value)
    return pools if found else None


def _pool_for_calibration_row(
    pools: dict[str, dict[str, list[float]]] | None,
    mode_name: str,
    calibration_bin: object,
) -> np.ndarray:
    if pools is None:
        return np.asarray([], dtype=float)
    mode_pools = pools.get(str(mode_name), {})
    label = "" if pd.isna(calibration_bin) else str(calibration_bin)
    if label == "global":
        return np.asarray(mode_pools.get("global", []), dtype=float)
    if "global_fallback" in label or label.endswith(":global"):
        return _flatten_mode_null_pool(pools, str(mode_name))
    prefix = f"{mode_name}:"
    if label.startswith(prefix):
        bin_id = label[len(prefix) :].split(":", 1)[0]
        return np.asarray(mode_pools.get(bin_id, []), dtype=float)
    if label in mode_pools:
        return np.asarray(mode_pools.get(label, []), dtype=float)
    return _flatten_mode_null_pool(pools, str(mode_name))


def _apply_score_empirical_fields(
    out: pd.DataFrame,
    *,
    score_pools: dict[str, dict[str, list[float]]] | None,
) -> pd.DataFrame:
    if score_pools is None:
        out["score_empirical_status"] = "null_score_missing"
        return out
    p_emp = np.full(len(out), np.nan, dtype=float)
    pool_sizes = np.zeros(len(out), dtype=float)
    statuses = np.full(len(out), "null_score_missing", dtype=object)
    for pos, row in enumerate(out.itertuples(index=False)):
        obs = float(getattr(row, "score_z", np.nan))
        mode_name = str(getattr(row, "test_mode"))
        cal_bin = getattr(row, "calibration_bin", "")
        pool = _pool_for_calibration_row(score_pools, mode_name, cal_bin)
        pool = pool[np.isfinite(pool)]
        pool_sizes[pos] = float(pool.size)
        if not np.isfinite(obs):
            statuses[pos] = "score_missing"
        elif pool.size == 0:
            statuses[pos] = "null_score_missing"
        else:
            p_emp[pos] = _mid_p_from_abs(obs, pool)
            statuses[pos] = "ok"
    out["score_p_empirical"] = p_emp
    out["score_null_pool_size"] = pool_sizes
    out["score_empirical_status"] = statuses
    q_emp = np.full(len(out), np.nan, dtype=float)
    ok = statuses == "ok"
    if np.any(ok):
        q_emp[ok] = bh_fdr(p_emp[ok])
    out["score_q_empirical"] = q_emp
    return out


def _tail_extrapolated_p(
    abs_obs: float, null_pool: np.ndarray
) -> tuple[float, str, int, float]:
    pool = np.abs(np.asarray(null_pool, dtype=float))
    pool = pool[np.isfinite(pool)]
    if pool.size < 1000:
        return np.nan, "insufficient_null_pool", 0, np.nan
    threshold = float(np.quantile(pool, 0.95))
    exceed = pool[pool > threshold] - threshold
    if exceed.size < 100:
        return np.nan, "insufficient_tail_exceedances", int(exceed.size), threshold
    if not np.isfinite(abs_obs):
        return np.nan, "observed_stat_missing", int(exceed.size), threshold
    if abs_obs <= threshold:
        return np.nan, "below_tail_threshold", int(exceed.size), threshold
    try:
        from scipy.stats import genpareto

        shape, loc, scale = genpareto.fit(exceed, floc=0.0)
        if not np.isfinite(scale) or scale <= 0:
            return np.nan, "tail_fit_failed", int(exceed.size), threshold
        tail_fraction = exceed.size / pool.size
        tail_p = tail_fraction * genpareto.sf(
            abs_obs - threshold, shape, loc=loc, scale=scale
        )
        tail_p = float(min(max(tail_p, np.nextafter(0.0, 1.0)), 1.0))
        return tail_p, "ok_gpd_95pct", int(exceed.size), threshold
    except Exception:
        return np.nan, "tail_fit_failed", int(exceed.size), threshold


def _apply_tail_fields(
    out: pd.DataFrame,
    *,
    z_pools: dict[str, dict[str, list[float]]] | None,
) -> pd.DataFrame:
    p_tail = np.full(len(out), np.nan, dtype=float)
    statuses = np.full(len(out), "null_pool_missing", dtype=object)
    n_exceed = np.full(len(out), np.nan, dtype=float)
    thresholds = np.full(len(out), np.nan, dtype=float)
    model_cache: dict[
        tuple[str, str],
        tuple[str, int, float, tuple[float, float, float] | None, float],
    ] = {}
    for pos, row in enumerate(out.itertuples(index=False)):
        mode_name = str(getattr(row, "test_mode"))
        cal_bin = getattr(row, "calibration_bin", "")
        obs = abs(float(getattr(row, "z_score", np.nan)))
        label = "" if pd.isna(cal_bin) else str(cal_bin)
        key = (mode_name, label)
        if key not in model_cache:
            pool = _pool_for_calibration_row(z_pools, mode_name, cal_bin)
            abs_pool = np.abs(np.asarray(pool, dtype=float))
            abs_pool = abs_pool[np.isfinite(abs_pool)]
            if abs_pool.size < 1000:
                model_cache[key] = ("insufficient_null_pool", 0, np.nan, None, np.nan)
            else:
                threshold = float(np.quantile(abs_pool, 0.95))
                exceed = abs_pool[abs_pool > threshold] - threshold
                if exceed.size < 100:
                    model_cache[key] = (
                        "insufficient_tail_exceedances",
                        int(exceed.size),
                        threshold,
                        None,
                        np.nan,
                    )
                else:
                    try:
                        from scipy.stats import genpareto

                        shape, loc, scale = genpareto.fit(exceed, floc=0.0)
                        if not np.isfinite(scale) or scale <= 0:
                            model_cache[key] = (
                                "tail_fit_failed",
                                int(exceed.size),
                                threshold,
                                None,
                                np.nan,
                            )
                        else:
                            model_cache[key] = (
                                "ok_gpd_95pct",
                                int(exceed.size),
                                threshold,
                                (float(shape), float(loc), float(scale)),
                                float(exceed.size / abs_pool.size),
                            )
                    except Exception:
                        model_cache[key] = (
                            "tail_fit_failed",
                            int(exceed.size),
                            threshold,
                            None,
                            np.nan,
                        )
        status, n_tail, threshold, params, tail_fraction = model_cache[key]
        p_val = np.nan
        if status == "ok_gpd_95pct":
            if not np.isfinite(obs):
                status = "observed_stat_missing"
            elif obs <= threshold:
                status = "below_tail_threshold"
            else:
                from scipy.stats import genpareto

                shape, loc, scale = params or (np.nan, np.nan, np.nan)
                p_val = tail_fraction * genpareto.sf(
                    obs - threshold, shape, loc=loc, scale=scale
                )
                p_val = float(min(max(p_val, np.nextafter(0.0, 1.0)), 1.0))
        p_tail[pos] = p_val
        statuses[pos] = status
        n_exceed[pos] = float(n_tail) if n_tail else np.nan
        thresholds[pos] = threshold
    out["p_tail_extrapolated"] = p_tail
    out["tail_fit_status"] = statuses
    out["tail_fit_n_exceedances"] = n_exceed
    out["tail_fit_threshold_abs_z"] = thresholds
    return out


def _add_pval_fields(
    df: pd.DataFrame,
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict | None = None,
    z_pools: dict[str, dict[str, list[float]]] | None = None,
    score_pools: dict[str, dict[str, list[float]]] | None = None,
) -> pd.DataFrame:
    out = _empty_pval_add_columns(df.copy())
    if state is None:
        state = {
            "pad_length": (
                args.pad_length if args.pad_length > 0 else int(len(prep["phenotype"]))
            )
        }
    out = _add_observed_score_fields(out, prep=prep, args=args, state=state)
    out = _apply_score_empirical_fields(out, score_pools=score_pools)
    out = _apply_tail_fields(out, z_pools=z_pools)
    return out


def _expand_paths(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        matches = [Path(p) for p in glob.glob(pattern)]
        if not matches:
            matches = [Path(pattern)]
        for path in matches:
            if path.exists() and path.is_file():
                key = path.resolve()
                if key not in seen:
                    seen.add(key)
                    out.append(path)
    return sorted(out)


def _validate_solver_null_chunk(chunk_index: int, n_chunks: int) -> None:
    if chunk_index < 0 or chunk_index >= n_chunks:
        raise ValueError(
            "--solver-null-chunk-index must be in [0, --solver-null-n-chunks)"
        )


def _parse_solver_null_chunk_indices(spec: str) -> list[int]:
    """Parse comma/range chunk specs like ``0,1,5-9``."""

    if spec is None or str(spec).strip() == "":
        raise ValueError("--solver-null-chunk-indices must not be empty")
    indices: list[int] = []
    seen: set[int] = set()
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError("--solver-null-chunk-indices contains an empty item")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0] or not bounds[1]:
                raise ValueError(f"Invalid --solver-null-chunk-indices range: {part!r}")
            try:
                start = int(bounds[0])
                end = int(bounds[1])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid --solver-null-chunk-indices range: {part!r}"
                ) from exc
            if start < 0 or end < 0 or end < start:
                raise ValueError(f"Invalid --solver-null-chunk-indices range: {part!r}")
            values = range(start, end + 1)
        else:
            try:
                value = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid --solver-null-chunk-indices item: {part!r}"
                ) from exc
            if value < 0:
                raise ValueError(f"Invalid --solver-null-chunk-indices item: {part!r}")
            values = [value]
        for value in values:
            if value not in seen:
                seen.add(value)
                indices.append(int(value))
    return indices


def _resolve_solver_null_chunk_indices(args: argparse.Namespace) -> list[int]:
    n_chunks = max(1, int(args.solver_null_n_chunks))
    spec = getattr(args, "solver_null_chunk_indices", None)
    indices = (
        _parse_solver_null_chunk_indices(spec)
        if spec is not None
        else [int(args.solver_null_chunk_index)]
    )
    for idx in indices:
        _validate_solver_null_chunk(idx, n_chunks)
    return indices


def _solver_null_chunk_task_count(
    total_task_count: int, n_chunks: int, chunk_index: int
) -> int:
    _validate_solver_null_chunk(chunk_index, n_chunks)
    if chunk_index >= total_task_count:
        return 0
    return ((total_task_count - 1 - chunk_index) // n_chunks) + 1


def _task_belongs_to_solver_null_chunk(
    task_index: int, n_chunks: int, chunk_index: int
) -> bool:
    _validate_solver_null_chunk(chunk_index, n_chunks)
    return int(task_index) % int(n_chunks) == int(chunk_index)


def _selected_ogs_for_settings_hash(state: dict) -> list[str]:
    if state["resolved_binning"] == "global":
        return list(state.get("selected_ogs", []))
    return [
        og_id
        for by_bin in state.get("selected_by_mode", {}).values()
        for og_ids in by_bin.values()
        for og_id in og_ids
    ]


def _solver_settings_payload(
    *,
    args: argparse.Namespace,
    state: dict,
    predictor_map: dict[str, tuple[np.ndarray, np.ndarray]],
    clade_blocks: list[np.ndarray] | None,
    resolved_scheme: str,
    resolved_binning: str,
) -> dict[str, object]:
    selected_for_hash = _selected_ogs_for_settings_hash(state)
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
        "clade_blocks": _clade_blocks_payload(clade_blocks),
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
        "selected_predictor_fingerprint": _selected_predictor_fingerprint(
            predictor_map, selected_for_hash
        ),
    }


def _solver_compatibility_payload(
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


def _load_solver_null_pool_plan_payload(path: str | Path | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_solver_null_pool_plan(path: str | Path | None) -> dict[str, int]:
    payload = _load_solver_null_pool_plan_payload(path)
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


def _pool_key_for_solver_task(state: dict, task: dict[str, object]) -> str:
    mode_name = str(task["mode"])
    bin_id = str(task["bin_id"])
    if _mode_uses_global_solver_pool(str(state["resolved_binning"]), mode_name):
        return f"{mode_name}:global"
    return f"{mode_name}:{bin_id}"


def _task_allowed_by_pool_plan(state: dict, task: dict[str, object]) -> bool:
    pool_plan = state.get("solver_null_pool_plan") or {}
    if not pool_plan:
        return True
    pool_key = _pool_key_for_solver_task(state, task)
    n_perms = int(pool_plan.get(pool_key, 0))
    return n_perms > 0 and int(task.get("perm_index", -1)) < n_perms


def _solver_apply_expected_hashes(args: argparse.Namespace, state: dict) -> set[str]:
    """Return acceptable null-shard hashes for solver-null apply mode.

    Hybrid calibration reuses the same representative-bin fit tasks as matched
    calibration; only copy-number application pools those bins globally. Accept
    legacy matched shards so users can re-apply hybrid calibration without
    refitting already-compatible null z-scores.
    """

    import copy as _copy

    hashes = {str(state["settings_hash"])}
    if bool(getattr(args, "add_pval_fields", False)):
        legacy_args = _copy.copy(args)
        legacy_args.add_pval_fields = False
        legacy_payload = _solver_settings_payload(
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

    matched_args = _copy.copy(args)
    matched_args.solver_null_binning = "matched"
    matched_state = dict(state)
    matched_state["resolved_binning"] = "matched"
    matched_payload = _solver_settings_payload(
        args=matched_args,
        state=matched_state,
        predictor_map=state["predictor_map"],
        clade_blocks=state.get("clade_blocks"),
        resolved_scheme=str(state["resolved_scheme"]),
        resolved_binning="matched",
    )
    hashes.add(str(hash_jsonable(matched_payload)))
    if bool(getattr(args, "add_pval_fields", False)):
        legacy_matched_args = _copy.copy(matched_args)
        legacy_matched_args.add_pval_fields = False
        legacy_matched_payload = _solver_settings_payload(
            args=legacy_matched_args,
            state=matched_state,
            predictor_map=state["predictor_map"],
            clade_blocks=state.get("clade_blocks"),
            resolved_scheme=str(state["resolved_scheme"]),
            resolved_binning="matched",
        )
        hashes.add(str(hash_jsonable(legacy_matched_payload)))
    return hashes


def _solver_apply_expected_compatibility_hashes(
    args: argparse.Namespace, state: dict
) -> set[str]:
    hashes = {str(state["compatibility_hash"])}
    if state.get("resolved_binning") != "hybrid":
        return hashes

    import copy as _copy

    matched_args = _copy.copy(args)
    matched_args.solver_null_binning = "matched"
    matched_state = dict(state)
    matched_state["resolved_binning"] = "matched"
    matched_payload = _solver_settings_payload(
        args=matched_args,
        state=matched_state,
        predictor_map=state["predictor_map"],
        clade_blocks=state.get("clade_blocks"),
        resolved_scheme=str(state["resolved_scheme"]),
        resolved_binning="matched",
    )
    hashes.add(str(hash_jsonable(_solver_compatibility_payload(matched_payload))))
    return hashes


def _ensure_test_mode_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "test_mode" not in out.columns:
        if "test" in out.columns:
            out["test_mode"] = out["test"]
        else:
            out["test_mode"] = "presence_absence"
    return out


def _calibration_input_paths(args: argparse.Namespace) -> list[str | Path]:
    input_paths: list[str | Path] = [args.genome_wide, args.prep_npz]
    if getattr(args, "count_matrix", None):
        input_paths.append(args.count_matrix)
    elif getattr(args, "feature_matrix", None):
        input_paths.append(args.feature_matrix)
        if getattr(args, "feature_metadata", None):
            input_paths.append(args.feature_metadata)
    elif getattr(args, "solver_meta", None):
        input_paths.append(args.solver_meta)
    elif getattr(args, "gene_tree_list", None):
        input_paths.append(args.gene_tree_list)
    elif getattr(args, "gene_tree_glob", None):
        input_paths.append(args.gene_tree_glob)
    input_paths.extend(getattr(args, "solver_null_input", None) or [])
    return input_paths


def _solver_fit_input_paths(args: argparse.Namespace) -> list[str | Path]:
    input_paths: list[str | Path] = [args.genome_wide, args.prep_npz]
    if getattr(args, "count_matrix", None):
        input_paths.append(args.count_matrix)
    elif getattr(args, "feature_matrix", None):
        input_paths.append(args.feature_matrix)
        if getattr(args, "feature_metadata", None):
            input_paths.append(args.feature_metadata)
    elif getattr(args, "solver_meta", None):
        input_paths.append(args.solver_meta)
    elif getattr(args, "gene_tree_list", None):
        input_paths.append(args.gene_tree_list)
    else:
        input_paths.append(args.gene_tree_glob)
    if getattr(args, "solver_null_pool_plan", None):
        input_paths.append(args.solver_null_pool_plan)
    return input_paths


def _add_calibration_diagnostics(
    df: pd.DataFrame,
    mode_payload: dict[str, dict],
    lambda_raw_map: dict[str, float],
    lambda_cal_map: dict[str, float],
) -> pd.DataFrame:
    out = df.copy()
    if "wald_p" in out.columns:
        out["p_value_raw"] = out["wald_p"]
    elif "p_value" in out.columns:
        out["p_value_raw"] = out["p_value"]
    else:
        out["p_value_raw"] = np.nan
    out["p_value_calibrated"] = out["p_val_calibrated"]
    out["lambda_gc_raw"] = out["test_mode"].map(lambda_raw_map)
    out["lambda_gc_calibrated"] = out["test_mode"].map(lambda_cal_map)

    ks_raw_map: dict[str, dict[str, float | int]] = {}
    ks_cal_map: dict[str, dict[str, float | int]] = {}
    lambda90_raw_map: dict[str, float] = {}
    lambda90_cal_map: dict[str, float] = {}
    for mode_name, sub in out.groupby("test_mode"):
        testable_sub = sub.loc[_result_testable_mask(sub)]
        raw_stats = uniform_ks(testable_sub["p_value_raw"])
        cal_stats = uniform_ks(testable_sub["p_value_calibrated"])
        if "z_score" in sub.columns:
            lambda90_raw = lambda_gc_tail90_from_chi2(
                testable_sub["z_score"].to_numpy(dtype=float) ** 2
            )
        else:
            lambda90_raw = lambda_gc_tail90_from_p(testable_sub["p_value_raw"])
        lambda90_cal = lambda_gc_tail90_from_p(testable_sub["p_value_calibrated"])

        ks_raw_map[mode_name] = raw_stats
        ks_cal_map[mode_name] = cal_stats
        lambda90_raw_map[mode_name] = lambda90_raw
        lambda90_cal_map[mode_name] = lambda90_cal

        payload = mode_payload.get(mode_name)
        if payload is not None:
            payload["not_testable_rows"] = int(len(sub) - len(testable_sub))
            payload["ks_d_raw"] = raw_stats["ks_d"]
            payload["ks_p_raw"] = raw_stats["ks_p"]
            payload["ks_n_raw"] = raw_stats["ks_n"]
            payload["ks_d_calibrated"] = cal_stats["ks_d"]
            payload["ks_p_calibrated"] = cal_stats["ks_p"]
            payload["ks_n_calibrated"] = cal_stats["ks_n"]
            payload["lambda_gc_90_raw"] = lambda90_raw
            payload["lambda_gc_90_calibrated"] = lambda90_cal

    out["ks_d_raw"] = out["test_mode"].map(
        lambda mode: ks_raw_map.get(mode, {}).get("ks_d", np.nan)
    )
    out["ks_p_raw"] = out["test_mode"].map(
        lambda mode: ks_raw_map.get(mode, {}).get("ks_p", np.nan)
    )
    out["ks_n_raw"] = out["test_mode"].map(
        lambda mode: ks_raw_map.get(mode, {}).get("ks_n", 0)
    )
    out["ks_d_calibrated"] = out["test_mode"].map(
        lambda mode: ks_cal_map.get(mode, {}).get("ks_d", np.nan)
    )
    out["ks_p_calibrated"] = out["test_mode"].map(
        lambda mode: ks_cal_map.get(mode, {}).get("ks_p", np.nan)
    )
    out["ks_n_calibrated"] = out["test_mode"].map(
        lambda mode: ks_cal_map.get(mode, {}).get("ks_n", 0)
    )
    out["lambda_gc_90_raw"] = out["test_mode"].map(lambda90_raw_map)
    out["lambda_gc_90_calibrated"] = out["test_mode"].map(lambda90_cal_map)
    return out


def _safe_numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def _effect_direction_series(effect: pd.Series, z_score: pd.Series) -> pd.Series:
    basis = effect.where(np.isfinite(effect), z_score)
    return pd.Series(
        np.select(
            [basis > 0, basis < 0, basis == 0],
            ["enriched", "depleted", "neutral"],
            default="unknown",
        ),
        index=effect.index,
    )


def _orthoglmm_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("orthoglmm")
    except Exception:
        return None


def _optional_numeric_array_hash(value: object) -> str:
    if value is None:
        return ""
    arr = np.asarray(value)
    if arr.size == 0:
        return "empty"
    return _array_sha256(arr)


def _path_hash_payload(paths: list[Path]) -> list[dict[str, str | None]]:
    return [
        {"path": str(path), "sha256": _file_sha256(path) if path.exists() else None}
        for path in sorted(paths, key=lambda p: str(p))
    ]


def _calibration_result_provenance_fields(
    args: argparse.Namespace, prep: dict
) -> dict[str, object]:
    solver_inputs = _expand_paths(getattr(args, "solver_null_input", None) or [])
    task_manifest_hash = (
        hash_jsonable(_path_hash_payload(solver_inputs)) if solver_inputs else ""
    )
    if getattr(args, "feature_matrix", None):
        feature_paths = [Path(args.feature_matrix)]
        if getattr(args, "feature_metadata", None):
            feature_paths.append(Path(args.feature_metadata))
    elif getattr(args, "count_matrix", None):
        feature_paths = [Path(args.count_matrix)]
    elif getattr(args, "solver_meta", None):
        feature_paths = [Path(args.solver_meta)]
    elif getattr(args, "gene_tree_list", None):
        feature_paths = [Path(args.gene_tree_list)]
    elif getattr(args, "gene_tree_glob", None):
        feature_paths = _expand_paths([args.gene_tree_glob])
    else:
        feature_paths = []
    settings_payload = {
        "calibration_backend": args.calibration_backend,
        "n_null": getattr(args, "n_null", None),
        "null_batch_size": getattr(args, "null_batch_size", None),
        "null_mode": getattr(args, "null_mode", None),
        "null_mix": getattr(args, "null_mix", None),
        "rho_blend": getattr(args, "rho_blend", None),
        "auto_rho": getattr(args, "auto_rho", None),
        "solver_null_task": getattr(args, "solver_null_task", None),
        "solver_null_scheme": getattr(args, "solver_null_scheme", None),
        "solver_null_binning": getattr(args, "solver_null_binning", None),
        "solver_null_ogs": getattr(args, "solver_null_ogs", None),
        "solver_null_perms": getattr(args, "solver_null_perms", None),
        "solver_null_min_pool": getattr(args, "solver_null_min_pool", None),
        "solver_presence_bins": getattr(args, "solver_presence_bins", None),
        "solver_copy_bins": getattr(args, "solver_copy_bins", None),
        "solver_reps_per_bin": getattr(args, "solver_reps_per_bin", None),
        "solver_representative_min_raw_p": getattr(
            args, "solver_representative_min_raw_p", None
        ),
        "add_pval_fields": bool(getattr(args, "add_pval_fields", False)),
        "pval_adds_batch_size": getattr(args, "pval_adds_batch_size", None),
        "ridge_lambda": getattr(args, "ridge_lambda", None),
        "neff_threshold": getattr(args, "neff_threshold", None),
        "pad_length": getattr(args, "pad_length", None),
        "seed": getattr(args, "seed", None),
    }
    phenotype = np.asarray(prep.get("phenotype", []), dtype=float)
    return {
        "settings_hash": hash_jsonable(settings_payload),
        "task_manifest_hash": task_manifest_hash,
        "tree_hash": _optional_numeric_array_hash(prep.get("phylo_cov")),
        "trait_hash": _optional_numeric_array_hash(phenotype),
        "covariate_hash": _optional_numeric_array_hash(prep.get("covariates")),
        "species_mask_hash": _optional_numeric_array_hash(np.isfinite(phenotype)),
        "feature_matrix_hash": (
            hash_jsonable(_path_hash_payload(feature_paths)) if feature_paths else ""
        ),
        "n_chunks": int(getattr(args, "solver_null_n_chunks", 1)),
        "chunk_index": "",
        "worker_count": int(getattr(args, "solver_null_workers", 1)),
        "resume_used": bool(getattr(args, "resume", False)),
        "dedup_enabled": bool(getattr(args, "solver_null_dedup", True)),
        "orthoglmm_version": _orthoglmm_version() or "",
    }


def _calibration_status_series(args: argparse.Namespace, df: pd.DataFrame) -> pd.Series:
    if args.calibration_backend == "parametric":
        return pd.Series("diagnostic_only", index=df.index)
    p_cal = _safe_numeric_series(df, "p_val_calibrated")
    pool = _safe_numeric_series(df, "calibration_null_pool_size")
    bins = (
        df["calibration_bin"].astype(str)
        if "calibration_bin" in df.columns
        else pd.Series("", index=df.index)
    )
    testable = _result_testable_mask(df)
    status = pd.Series("ok", index=df.index)
    status.loc[bins.str.contains("global_fallback", na=False)] = "global_fallback"
    status.loc[bins.str.contains("unavailable", na=False)] = "unavailable"
    status.loc[testable & ((pool <= 0) | ~np.isfinite(p_cal))] = "failed"
    status.loc[~testable] = "not_testable"
    return status


def _standardize_v1_result_columns(
    df: pd.DataFrame, *, args: argparse.Namespace, prep: dict
) -> pd.DataFrame:
    out = df.copy()
    beta = _safe_numeric_series(out, "beta")
    z_score = _safe_numeric_series(out, "z_score")
    _ensure_v1_identity_columns(out, args=args, beta=beta, z_score=z_score)
    _ensure_v1_trait_and_null_counts(out, args=args, prep=prep)
    _ensure_v1_calibration_columns(out, args=args)
    _ensure_v1_solver_status_columns(out, args=args, z_score=z_score)
    _ensure_v1_firth_columns(out, beta=beta)
    _ensure_v1_score_columns(out)
    _ensure_v1_rank_columns(out)
    provenance_fields = _calibration_result_provenance_fields(args, prep)
    for key, value in provenance_fields.items():
        out[key] = value
    out["species_mask_id"] = out["species_mask_hash"]
    return out


def _ensure_v1_identity_columns(
    out: pd.DataFrame,
    *,
    args: argparse.Namespace,
    beta: pd.Series,
    z_score: pd.Series,
) -> None:
    if "feature_id" not in out.columns:
        out["feature_id"] = out.get("orthogroup_id", pd.Series("", index=out.index))
    if "feature_type" not in out.columns:
        out["feature_type"] = "orthogroup"
    if "trait" not in out.columns:
        out["trait"] = getattr(args, "trait_name", None) or ""
    if "model_family" not in out.columns:
        mode = (
            out["test_mode"].astype(str)
            if "test_mode" in out.columns
            else pd.Series("", index=out.index)
        )
        out["model_family"] = np.select(
            [
                mode.str.contains("presence", case=False, na=False),
                mode.str.contains(
                    "copy|count|number|duplication|xenolog", case=False, na=False
                ),
            ],
            ["bernoulli", "poisson"],
            default="unknown",
        )
    if "effect" not in out.columns:
        out["effect"] = beta
    if "direction" not in out.columns:
        out["direction"] = _effect_direction_series(
            _safe_numeric_series(out, "effect"), z_score
        )
    if "wald_p" not in out.columns:
        out["wald_p"] = _safe_numeric_series(out, "p_value")
    out["empirical_p"] = out["p_val_calibrated"]
    out["empirical_q"] = out["fdr"]


def _ensure_v1_trait_and_null_counts(
    out: pd.DataFrame, *, args: argparse.Namespace, prep: dict
) -> None:
    if "n_species" not in out.columns:
        out["n_species"] = int(len(np.asarray(prep.get("phenotype", []))))
    phenotype = np.asarray(prep.get("phenotype", []), dtype=float)
    finite_pheno = phenotype[np.isfinite(phenotype)]
    if "n_trait_positive" not in out.columns:
        out["n_trait_positive"] = int(np.sum(finite_pheno > 0.5))
    if "n_trait_negative" not in out.columns:
        out["n_trait_negative"] = int(np.sum(finite_pheno <= 0.5))
    for col in ["feature_prevalence", "copy_number_mean", "copy_number_variance"]:
        if col not in out.columns:
            out[col] = np.nan
    if "calibration_null_pool_size" in out.columns:
        out["n_null_replicates"] = out["calibration_null_pool_size"]
    else:
        out["n_null_replicates"] = (
            int(getattr(args, "n_null", 0))
            if args.calibration_backend == "parametric"
            else 0
        )
    null_pool = _safe_numeric_series(out, "n_null_replicates")
    out["empirical_p_floor"] = np.where(
        np.isfinite(null_pool) & (null_pool >= 0.0),
        1.0 / (np.floor(null_pool) + 1.0),
        np.nan,
    )
    empirical_p = _safe_numeric_series(out, "empirical_p")
    out["empirical_p_floor_censored"] = (
        np.isfinite(empirical_p)
        & np.isfinite(out["empirical_p_floor"])
        & (empirical_p <= out["empirical_p_floor"] * (1.0 + 1e-12))
    )


def _ensure_v1_calibration_columns(
    out: pd.DataFrame, *, args: argparse.Namespace
) -> None:
    out["calibration_mode"] = args.calibration_backend
    out["calibration_status"] = _calibration_status_series(args, out)
    if "convergence_status" not in out.columns:
        if "converged" in out.columns:
            converged = out["converged"]
            out["convergence_status"] = np.where(
                converged.eq(True),
                "converged",
                np.where(converged.eq(False), "warning", "unknown"),
            )
        else:
            out["convergence_status"] = "unknown"
    if "signature_id" not in out.columns:
        out["signature_id"] = pd.NA
    if "signature_member_count" not in out.columns:
        out["signature_member_count"] = 1
    out["dedup_signature"] = out["signature_id"].notna()


def _ensure_v1_solver_status_columns(
    out: pd.DataFrame,
    *,
    args: argparse.Namespace,
    z_score: pd.Series,
) -> None:
    testable_default = np.isfinite(_safe_numeric_series(out, "wald_p")) & np.isfinite(
        z_score
    )
    if "testable" not in out.columns:
        out["testable"] = testable_default
    if "too_rare" not in out.columns:
        out["too_rare"] = False
    if "nearly_fixed" not in out.columns:
        out["nearly_fixed"] = False
    if "low_effective_sample" not in out.columns:
        n_eff = _safe_numeric_series(out, "n_eff")
        out["low_effective_sample"] = np.isfinite(n_eff) & (
            n_eff < float(getattr(args, "neff_threshold", 15.0))
        )
    if "high_missingness" not in out.columns:
        out["high_missingness"] = False
    out["calibration_failed"] = out["calibration_status"].isin(
        ["failed", "unavailable"]
    )
    if "solver_failed" not in out.columns:
        out["solver_failed"] = ~testable_default
    if "convergence_warning" not in out.columns:
        out["convergence_warning"] = out["convergence_status"].eq("warning")


def _ensure_v1_firth_columns(out: pd.DataFrame, *, beta: pd.Series) -> None:
    solver_method = (
        out["solver_method"].astype(str)
        if "solver_method" in out.columns
        else pd.Series("", index=out.index)
    )
    if "firth_status" not in out.columns:
        out["firth_status"] = np.where(
            solver_method.eq("firth"), "firth_refit", "not_applied"
        )
    if "firth_p" not in out.columns:
        out["firth_p"] = np.where(
            out["firth_status"].eq("firth_refit"),
            _safe_numeric_series(out, "wald_p"),
            np.nan,
        )
    if "firth_beta" not in out.columns:
        out["firth_beta"] = np.where(
            out["firth_status"].eq("firth_refit"), beta, np.nan
        )


def _ensure_v1_score_columns(out: pd.DataFrame) -> None:
    if "score_p_spa" not in out.columns:
        out["score_p_spa"] = np.nan
    if "score_spa_status" not in out.columns:
        out["score_spa_status"] = "not_computed"
    if "score_spa_iterations" not in out.columns:
        out["score_spa_iterations"] = np.nan


def _rank_by_mode(
    out: pd.DataFrame, source_col: str, output_col: str, *, ascending: bool
) -> None:
    if output_col in out.columns:
        return
    values = _safe_numeric_series(out, source_col)
    if not ascending:
        values = values.abs()
    out[output_col] = (
        values.groupby(out["test_mode"])
        .rank(method="first", ascending=ascending, na_option="bottom")
        .astype("Int64")
    )


def _ensure_v1_rank_columns(out: pd.DataFrame) -> None:
    _rank_by_mode(out, "z_score", "rank_abs_z", ascending=False)
    _rank_by_mode(out, "score_p_asymptotic", "rank_score_p_asymptotic", ascending=True)
    _rank_by_mode(out, "score_p_spa", "rank_score_p_spa", ascending=True)
    _rank_by_mode(out, "score_p_empirical", "rank_score_p_empirical", ascending=True)
    _rank_by_mode(out, "p_tail_extrapolated", "rank_tail_extrapolated", ascending=True)
    if "rank_empirical_then_abs_z" not in out.columns:
        rank_series = pd.Series(pd.NA, index=out.index, dtype="Int64")
        q_rank = _safe_numeric_series(out, "empirical_q")
        p_rank = _safe_numeric_series(out, "p_value_calibrated")
        abs_z_rank = _safe_numeric_series(out, "z_score").abs()
        sort_frame = pd.DataFrame(
            {
                "test_mode": out["test_mode"],
                "q": q_rank,
                "p": p_rank,
                "neg_abs_z": -abs_z_rank,
                "orthogroup_id": out.get(
                    "orthogroup_id", pd.Series("", index=out.index)
                ).astype(str),
                "index": out.index,
            }
        )
        for _mode, sub in sort_frame.groupby("test_mode", sort=False):
            ordered = sub.sort_values(
                ["q", "p", "neg_abs_z", "orthogroup_id", "index"],
                na_position="last",
            )
            rank_series.loc[ordered["index"].to_numpy()] = np.arange(
                1, len(ordered) + 1
            )
        out["rank_empirical_then_abs_z"] = rank_series


def _build_calibrator_payload(
    *,
    args: argparse.Namespace,
    prep: dict,
    mode_payload: dict[str, dict],
    lam_hat: float,
) -> tuple[dict[str, object], dict]:
    cal_payload: dict[str, object] = {
        "stat": "z_beta",
        "calibration_backend": args.calibration_backend,
        "diagnostic_only": bool(args.calibration_backend == "parametric"),
        "lambda_hat": lam_hat,
        "n_eff": float(prep.get("n_eff", np.nan)),
        "rho_blend": args.rho_blend,
        "auto_rho": args.auto_rho,
        "modes": {k: v for k, v in mode_payload.items() if not k.startswith("_")},
    }
    if args.calibration_backend == "parametric":
        meta = mode_payload.get("_meta", {})
        cal_payload["n_null"] = meta.get("n_null", args.n_null)
        cal_payload["null_batch_size"] = meta.get(
            "null_batch_size", args.null_batch_size
        )
        cal_payload["null_modes"] = meta.get("null_modes", [args.null_mode])
        parquet_map = mode_payload.get("_parquet", {})
    else:
        cal_payload["solver_null_ogs"] = args.solver_null_ogs
        cal_payload["solver_null_perms"] = args.solver_null_perms
        cal_payload["solver_null_scheme"] = args.solver_null_scheme
        cal_payload["solver_null_binning"] = args.solver_null_binning
        cal_payload["solver_presence_bins"] = args.solver_presence_bins
        cal_payload["solver_copy_bins"] = args.solver_copy_bins
        cal_payload["solver_reps_per_bin"] = args.solver_reps_per_bin
        cal_payload["solver_representative_min_raw_p"] = (
            args.solver_representative_min_raw_p
        )
        parquet_map = {}

    alias_map = {
        "presence": "presence",
        "presence_absence": "presence",
        "copy": "copynumber",
        "copynumber": "copynumber",
        "copy_number": "copynumber",
    }
    for key, payload in mode_payload.items():
        alias = alias_map.get(key)
        if alias:
            cal_payload[alias] = payload
    return cal_payload, parquet_map


def _null_archive_payload(
    *,
    args: argparse.Namespace,
    prep: dict,
    cal_payload: dict[str, object],
    parquet_map: dict,
) -> dict[str, object]:
    return {
        "calibration_backend": args.calibration_backend,
        "n_null": args.n_null if args.calibration_backend == "parametric" else None,
        "n_species": len(prep["phenotype"]),
        "batch_size": (
            args.null_batch_size if args.calibration_backend == "parametric" else None
        ),
        "null_modes": (
            cal_payload.get("null_modes")
            if args.calibration_backend == "parametric"
            else None
        ),
        "solver_null_ogs": (
            args.solver_null_ogs
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "solver_null_perms": (
            args.solver_null_perms
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "solver_null_scheme": (
            args.solver_null_scheme
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "solver_null_binning": (
            args.solver_null_binning
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "parquet": parquet_map,
    }


def _apply_auto_rho(args: argparse.Namespace, prep: dict) -> None:
    """Resolve --auto-rho in place from solver metadata or phylogenetic covariance."""

    if not args.auto_rho:
        return
    if args.solver_meta and Path(args.solver_meta).exists():
        with open(args.solver_meta) as fh:
            solver_meta = json.load(fh)
        args.rho_blend = solver_meta["rho_blend"]
        print(f"Auto-rho: read rho={args.rho_blend:.4f} from {args.solver_meta}")
        return
    n = len(prep.get("phenotype", []))
    pql_dim = n + 3
    if getattr(args, "solver_backend", "auto") in {
        "pc_ridge",
        "ridge",
        "pc_score",
        "reverse_score",
    } or (
        getattr(args, "solver_backend", "auto") == "auto"
        and int(getattr(args, "max_pql_dim", 512)) > 0
        and pql_dim > int(getattr(args, "max_pql_dim", 512))
    ):
        print(
            "Auto-rho: skipped dense tuning because scalable solver backend is active"
        )
        return
    rho_opt = find_optimal_rho(
        np.asarray(prep["phylo_cov"], float), target_neff=args.neff_threshold
    )
    args.rho_blend = min(1.0, rho_opt + 0.05)
    print(
        f"Auto-rho: optimal={rho_opt:.4f}, using={args.rho_blend:.4f} (with +0.05 margin)"
    )


def _validate_solver_permutation_args(args: argparse.Namespace) -> None:
    """Validate inputs required by solver-permutation calibration."""

    solver_meta_has_features = False
    if getattr(args, "solver_meta", None) and Path(args.solver_meta).exists():
        try:
            meta = json.loads(Path(args.solver_meta).read_text())
            solver_meta_has_features = bool(meta.get("feature_matrix"))
        except Exception:
            solver_meta_has_features = False
    if not (
        args.gene_tree_glob
        or args.gene_tree_list
        or args.count_matrix
        or getattr(args, "feature_matrix", None)
        or solver_meta_has_features
    ):
        raise ValueError(
            "solver-permutation calibration requires --gene-tree-glob/--gene-tree-list, "
            "--count-matrix, --feature-matrix, or solver_meta.json with feature_matrix"
        )
    if args.solver_null_perms <= 0:
        raise ValueError(
            "--solver-null-perms must be > 0 for solver-permutation calibration"
        )
    if (
        getattr(args, "solver_null_pool_plan", None)
        and not Path(args.solver_null_pool_plan).exists()
    ):
        raise ValueError(
            f"--solver-null-pool-plan not found: {args.solver_null_pool_plan}"
        )
    if int(getattr(args, "solver_null_workers", 1)) <= 0:
        raise ValueError("--solver-null-workers must be > 0")
    if int(getattr(args, "solver_null_n_chunks", 1)) <= 0:
        raise ValueError("--solver-null-n-chunks must be > 0")


def _calibration_output_paths(out_prefix: str) -> dict[str, Path | str]:
    """Return standard calibration artifact paths for an output prefix."""

    return {
        "genome_wide": Path(out_prefix + "_genome_wide_stats.csv"),
        "genome_wide_parquet": Path(out_prefix + "_genome_wide_stats.parquet"),
        "top_candidates": Path(out_prefix + "_top_candidates.csv"),
        "top_candidates_parquet": Path(out_prefix + "_top_candidates.parquet"),
        "calibrator": Path(out_prefix + "_calibrator.json"),
        "null_archive": out_prefix + "_null_z.npy",
        "provenance": out_prefix + "_provenance.json",
    }


def _read_result_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet result table based on suffix."""

    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def _write_calibration_artifacts(
    *,
    args: argparse.Namespace,
    prep: dict,
    df: pd.DataFrame,
    top: pd.DataFrame,
    mode_payload: dict[str, dict],
    lam_hat: float,
) -> tuple[dict[str, Path | str], dict[str, object], dict]:
    """Write calibrated tables, calibrator JSON, and null archive."""

    paths = _calibration_output_paths(args.out_prefix)
    df.to_csv(paths["genome_wide"], index=False)
    df.to_parquet(paths["genome_wide_parquet"], index=False)
    top.to_csv(paths["top_candidates"], index=False)
    top.to_parquet(paths["top_candidates_parquet"], index=False)
    cal_payload, parquet_map = _build_calibrator_payload(
        args=args, prep=prep, mode_payload=mode_payload, lam_hat=lam_hat
    )
    Path(paths["calibrator"]).write_text(json.dumps(cal_payload, indent=2))
    np.save(
        paths["null_archive"],
        _null_archive_payload(
            args=args, prep=prep, cal_payload=cal_payload, parquet_map=parquet_map
        ),
    )
    return paths, cal_payload, parquet_map


def _calibration_provenance_outputs(paths: dict[str, Path | str]) -> list[Path | str]:
    """Return calibration artifacts that should be recorded in provenance."""
    return [
        paths["genome_wide"],
        paths["genome_wide_parquet"],
        paths["top_candidates"],
        paths["top_candidates_parquet"],
        paths["calibrator"],
        paths["null_archive"],
    ]


def _solver_fit_provenance_outputs(out_null: Path | list[Path]) -> list[Path | str]:
    """Return solver-null fit artifacts that should be recorded in provenance."""
    outputs: list[Path | str] = []
    paths = out_null if isinstance(out_null, list) else [out_null]
    for path in paths:
        outputs.extend([path, str(path) + ".json"])
    if paths:
        manifest = paths[0].parent / "manifest.json"
        if manifest.exists():
            outputs.append(manifest)
    return outputs


def _solver_fit_provenance_path(
    out_null: Path | list[Path], args: argparse.Namespace
) -> Path:
    if getattr(args, "solver_null_output_dir", None):
        return Path(args.solver_null_output_dir) / "solver_null_fit.provenance.json"
    first = out_null[0] if isinstance(out_null, list) else out_null
    return Path(str(first) + ".provenance.json")


def _finalize_calibration_results(
    *,
    args: argparse.Namespace,
    prep: dict,
    df: pd.DataFrame,
    mode_payload: dict[str, dict],
    lambda_raw_map: dict[str, float],
    lambda_cal_map: dict[str, float],
    lam_hat: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path | str]]:
    """Attach diagnostics, compute FDR/top rows, and write calibration outputs."""
    df = _add_calibration_diagnostics(df, mode_payload, lambda_raw_map, lambda_cal_map)
    df["fdr"] = bh_fdr_testable_neutral(
        df["p_val_calibrated"].to_numpy(), _result_testable_mask(df).to_numpy()
    )
    df = _standardize_v1_result_columns(df, args=args, prep=prep)
    top = rank_top_candidates(df, args.top_n)
    paths, _, _ = _write_calibration_artifacts(
        args=args,
        prep=prep,
        df=df,
        top=top,
        mode_payload=mode_payload,
        lam_hat=lam_hat,
    )
    return df, top, paths


def _solver_state(
    df: pd.DataFrame, prep: dict, args: argparse.Namespace, *, include_nulls: bool
) -> dict:
    species_list = prep.get("species_list")
    if not species_list:
        raise ValueError(
            "prep NPZ must include species_list for solver-permutation calibration"
        )
    candidate_ids = set(df["orthogroup_id"].astype(str))
    feature_matrix, _feature_metadata = _feature_matrix_paths_for_args(args)
    stream_feature_selection = bool(feature_matrix)
    stream_count_selection = bool(
        getattr(args, "count_matrix", None) or getattr(args, "matrix_cache", None)
    )
    predictor_map: dict[str, object] = {}
    lam_hat, _ = estimate_pagels_lambda(
        np.asarray(prep["phenotype"], float), np.asarray(prep["phylo_cov"], float)
    )
    resolved_scheme = _resolve_solver_null_scheme(
        args.solver_null_scheme, np.asarray(prep["phenotype"], float)
    )
    resolved_binning = _resolve_solver_null_binning(
        args.solver_null_binning, resolved_scheme
    )
    clade_blocks = None
    if resolved_scheme in {"clade", "fixed_trait_clade"}:
        if not args.species_tree:
            raise ValueError(
                f"--species-tree is required for --solver-null-scheme {resolved_scheme}"
            )
        clade_blocks = derive_clade_blocks(
            args.species_tree, species_list, target_blocks=args.clade_blocks
        )

    pool_plan_path = getattr(args, "solver_null_pool_plan", None)
    pool_plan_payload = _load_solver_null_pool_plan_payload(pool_plan_path)
    pool_plan = _load_solver_null_pool_plan(pool_plan_path) if pool_plan_path else {}
    pool_plan_seed_offset = int(pool_plan_payload.get("null_seed_offset", 0) or 0)

    null_phenotypes = None
    null_response_permutation_indices = None
    if include_nulls:
        rng = np.random.default_rng(int(args.seed) + pool_plan_seed_offset)
        if _is_response_null_scheme(resolved_scheme):
            null_phenotypes = np.repeat(
                np.asarray(prep["phenotype"], float)[None, :],
                int(args.solver_null_perms),
                axis=0,
            )
            null_response_permutation_indices = (
                _generate_solver_response_permutation_indices(
                    n_species=len(species_list),
                    resolved_scheme=resolved_scheme,
                    n_null=args.solver_null_perms,
                    clade_blocks=clade_blocks,
                    rng=rng,
                )
            )
        else:
            null_phenotypes = _generate_solver_null_batch(
                prep=prep,
                resolved_scheme=resolved_scheme,
                n_null=args.solver_null_perms,
                lam_hat=float(lam_hat),
                clade_blocks=clade_blocks,
                rng=rng,
            )

    state: dict[str, object] = {
        "species_list": species_list,
        "predictor_map": predictor_map,
        "candidate_ids": candidate_ids,
        "lam_hat": float(lam_hat),
        "resolved_scheme": resolved_scheme,
        "resolved_binning": resolved_binning,
        "null_phenotypes": null_phenotypes,
        "null_response_permutation_indices": null_response_permutation_indices,
        "pad_length": (
            args.pad_length if args.pad_length > 0 else int(len(prep["phenotype"]))
        ),
        "args": args,
    }
    if pool_plan_path:
        state["solver_null_pool_plan"] = pool_plan
        state["solver_null_pool_plan_hash"] = _file_sha256(Path(pool_plan_path))
        state["solver_null_pool_plan_seed_offset"] = pool_plan_seed_offset
    else:
        state["solver_null_pool_plan"] = {}
        state["solver_null_pool_plan_hash"] = None
        state["solver_null_pool_plan_seed_offset"] = 0

    if resolved_binning == "global":
        if stream_feature_selection:
            _mode_meta_unused, _bin_payload_unused, global_meta = (
                _stream_feature_solver_metadata(
                    args,
                    species_list,
                    candidate_ids,
                    presence_bins=args.solver_presence_bins,
                    copy_bins=args.solver_copy_bins,
                )
            )
            selected_ogs = _select_solver_null_orthogroups_from_meta(
                global_meta, args.solver_null_ogs, args.seed
            )
            predictor_map = _load_predictor_map(args, species_list, selected_ogs)
        elif stream_count_selection:
            _mode_meta_unused, _bin_payload_unused, global_meta = (
                _stream_count_solver_metadata(
                    args,
                    species_list,
                    candidate_ids,
                    presence_bins=args.solver_presence_bins,
                    copy_bins=args.solver_copy_bins,
                )
            )
            selected_ogs = _select_solver_null_orthogroups_from_meta(
                global_meta, args.solver_null_ogs, args.seed
            )
            predictor_map = _load_predictor_map(args, species_list, selected_ogs)
        else:
            predictor_map = _load_predictor_map(args, species_list)
            selected_ogs = _select_solver_null_orthogroups(
                predictor_map,
                candidate_ids,
                args.solver_null_ogs,
                args.seed,
            )
        if not selected_ogs:
            raise ValueError(
                "Solver-permutation calibration did not select any orthogroups"
            )
        state["selected_ogs"] = selected_ogs
    elif resolved_binning in {"matched", "hybrid"}:
        if stream_feature_selection:
            mode_meta, bin_payload, _global_meta = _stream_feature_solver_metadata(
                args,
                species_list,
                candidate_ids,
                presence_bins=args.solver_presence_bins,
                copy_bins=args.solver_copy_bins,
            )
        elif stream_count_selection:
            mode_meta, bin_payload, _global_meta = _stream_count_solver_metadata(
                args,
                species_list,
                candidate_ids,
                presence_bins=args.solver_presence_bins,
                copy_bins=args.solver_copy_bins,
            )
        else:
            predictor_map = _load_predictor_map(args, species_list)
            mode_meta, bin_payload = _build_solver_bin_metadata(
                predictor_map,
                candidate_ids,
                presence_bins=args.solver_presence_bins,
                copy_bins=args.solver_copy_bins,
                args=args,
            )
        _attach_solver_raw_p_metadata(mode_meta, df)
        selected_by_mode: dict[str, dict[str, list[str]]] = {}
        for mode_offset, (mode_name, meta_by_id) in enumerate(
            sorted(mode_meta.items())
        ):
            selected_by_mode[mode_name] = _select_representatives_by_bin(
                meta_by_id,
                n_select=args.solver_null_ogs,
                reps_per_bin=args.solver_reps_per_bin,
                seed=args.seed + mode_offset,
                min_raw_p=args.solver_representative_min_raw_p,
            )
        if not any(selected_by_mode[mode] for mode in selected_by_mode):
            raise ValueError(
                "Matched solver-permutation calibration did not select any representative orthogroups"
            )
        state["mode_meta"] = mode_meta
        state["bin_payload"] = bin_payload
        state["selected_by_mode"] = selected_by_mode
        if stream_feature_selection or stream_count_selection:
            selected_ids = {
                og_id
                for by_bin in selected_by_mode.values()
                for ogs in by_bin.values()
                for og_id in ogs
            }
            predictor_map = _load_predictor_map(args, species_list, selected_ids)
    else:
        raise ValueError(f"Unsupported solver null binning mode: {resolved_binning}")

    state["predictor_map"] = predictor_map
    settings_payload = _solver_settings_payload(
        args=args,
        state=state,
        predictor_map=predictor_map,
        clade_blocks=clade_blocks,
        resolved_scheme=resolved_scheme,
        resolved_binning=resolved_binning,
    )
    state["settings_payload"] = settings_payload
    state["settings_hash"] = hash_jsonable(settings_payload)
    state["compatibility_payload"] = _solver_compatibility_payload(settings_payload)
    state["compatibility_hash"] = hash_jsonable(state["compatibility_payload"])
    state["clade_blocks"] = clade_blocks
    return state


def _solve_z_for_fit(
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    response: np.ndarray,
    family: str,
    null_pheno: np.ndarray,
) -> float:
    res = _solver_result_for_mode(
        prep=prep,
        phenotype=null_pheno,
        response=response,
        family=family,
        ridge_lambda=args.ridge_lambda,
        neff_threshold=args.neff_threshold,
        rho_blend=args.rho_blend,
        pad_length=int(state["pad_length"]),
        bridge_scale=args.bridge_scale,
        bridge_r2_disable=args.bridge_r2_disable,
        solver_backend=getattr(args, "solver_backend", "auto"),
        max_pql_dim=getattr(args, "max_pql_dim", 512),
        pql_iterations=getattr(args, "pql_iterations", 3),
        solver_maxiter=getattr(args, "solver_maxiter", 1000),
        firth_policy=getattr(args, "firth_policy", "always"),
        firth_max_iter=getattr(args, "firth_max_iter", 25),
        firth_tol=getattr(args, "firth_tol", 1e-5),
    )
    return float(res.get("z_beta", float("nan")))


def _iter_solver_null_tasks(state: dict):
    predictor_map = state["predictor_map"]
    null_phenotypes = state["null_phenotypes"]
    if null_phenotypes is None:
        raise ValueError("Null phenotypes were not generated")
    null_response_permutation_indices = state.get("null_response_permutation_indices")
    if state["resolved_binning"] == "global":
        for og_id in state["selected_ogs"]:
            predictor = predictor_map.get(og_id)
            if predictor is None:
                continue
            responses = _mode_responses_for_predictor(
                og_id, predictor, state.get("args")
            )
            for perm_index, null_pheno in enumerate(null_phenotypes):
                perm_idx = (
                    None
                    if null_response_permutation_indices is None
                    else null_response_permutation_indices[perm_index]
                )
                for mode_name, (response, family) in responses.items():
                    task = {
                        "mode": mode_name,
                        "bin_id": "global",
                        "og_id": og_id,
                        "perm_index": perm_index,
                        "response": (
                            response if perm_idx is None else response[perm_idx]
                        ),
                        "family": family,
                        "null_pheno": null_pheno,
                    }
                    if _task_allowed_by_pool_plan(state, task):
                        yield task
        return

    for mode_name, by_bin in state["selected_by_mode"].items():
        for bin_id, og_ids in by_bin.items():
            for og_id in og_ids:
                predictor = predictor_map.get(og_id)
                if predictor is None:
                    continue
                responses = _mode_responses_for_predictor(
                    og_id, predictor, state.get("args")
                )
                if mode_name not in responses:
                    continue
                for perm_index, null_pheno in enumerate(null_phenotypes):
                    perm_idx = (
                        None
                        if null_response_permutation_indices is None
                        else null_response_permutation_indices[perm_index]
                    )
                    response, family = responses[mode_name]
                    if perm_idx is not None:
                        response = response[perm_idx]
                    task = {
                        "mode": mode_name,
                        "bin_id": str(bin_id),
                        "og_id": og_id,
                        "perm_index": perm_index,
                        "response": response,
                        "family": family,
                        "null_pheno": null_pheno,
                    }
                    if _task_allowed_by_pool_plan(state, task):
                        yield task


def _solver_null_tasks(state: dict) -> list[dict[str, object]]:
    return list(_iter_solver_null_tasks(state))


def _solver_null_task_count(state: dict) -> int:
    if state.get("solver_null_pool_plan"):
        return sum(1 for _task in _iter_solver_null_tasks(state))
    predictor_map = state["predictor_map"]
    null_phenotypes = state["null_phenotypes"]
    if null_phenotypes is None:
        raise ValueError("Null phenotypes were not generated")
    n_perms = int(np.asarray(null_phenotypes).shape[0])
    if state["resolved_binning"] == "global":
        total_modes = 0
        for og_id in state["selected_ogs"]:
            predictor = predictor_map.get(og_id)
            if predictor is not None:
                total_modes += len(
                    _mode_responses_for_predictor(og_id, predictor, state.get("args"))
                )
        return total_modes * n_perms
    return n_perms * sum(
        1
        for by_bin in state["selected_by_mode"].values()
        for og_ids in by_bin.values()
        for og_id in og_ids
        if predictor_map.get(og_id) is not None
    )


def _solver_null_pool_container(resolved_binning: str) -> dict:
    return {}


def _selected_solver_og_count_for_mode(state: dict, mode_name: str) -> int:
    if state.get("resolved_binning") == "global":
        return int(len(state.get("selected_ogs", [])))
    return int(
        sum(
            len(v)
            for v in state.get("selected_by_mode", {}).get(str(mode_name), {}).values()
        )
    )


def _flatten_mode_null_pool(
    bin_pools: dict[str, dict[str, list[float]]], mode_name: str
) -> np.ndarray:
    return np.asarray(
        [z for vals in bin_pools.get(mode_name, {}).values() for z in vals],
        dtype=float,
    )


def _mode_uses_global_solver_pool(resolved_binning: str, mode_name: str) -> bool:
    return resolved_binning == "global" or (
        resolved_binning == "hybrid" and not is_presence_mode(mode_name)
    )


def _collect_solver_null_pools(
    *,
    tasks,
    resolved_binning: str,
    solve_task,
    total_tasks: int,
    progress_started_at: float,
    failure_message: str,
    progress_every: int = 50,
) -> tuple[dict, Counter]:
    """Solve null tasks into global or matched-bin null pools."""

    import time as _time

    pools = _solver_null_pool_container(resolved_binning)
    solve_errors = Counter()
    solves_done = 0
    for task in tasks:
        mode_name = task["mode"]
        try:
            z_val = solve_task(task)
            if np.isfinite(z_val):
                if resolved_binning == "global":
                    pools.setdefault(mode_name, []).append(float(z_val))
                else:
                    pool = pools.setdefault(mode_name, {}).setdefault(
                        str(task["bin_id"]), []
                    )
                    pool.append(float(z_val))
        except Exception as exc:
            err_key = f"{mode_name}:{type(exc).__name__}"
            solve_errors[err_key] += 1
            if sum(solve_errors.values()) <= 3:
                details = (
                    f"og_id={task.get('og_id')}, "
                    f"bin_id={task.get('bin_id')}, "
                    f"perm_index={task.get('perm_index')}, "
                    f"mode={mode_name}, "
                    f"error={type(exc).__name__}: {exc}"
                )
                warnings.warn(
                    f"{failure_message}; emitting NaN and continuing: {details}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        solves_done += 1
        if progress_every > 0 and solves_done % progress_every == 0:
            elapsed = _time.time() - progress_started_at
            rate = solves_done / max(elapsed, 1e-6)
            eta = (total_tasks - solves_done) / max(rate, 1e-6)
            print(
                f"[calibrate] solves {solves_done}/{total_tasks} "
                f"({elapsed:.0f}s elapsed, {rate:.2f}/s, ETA {eta/60:.1f}min, {_memory_status_mb()})",
                flush=True,
            )
    return pools, solve_errors


_SOLVER_NULL_COLUMNS = [
    "mode",
    "bin_id",
    "orthogroup_id",
    "perm_index",
    "task_index",
    "z",
    "score_z",
    "score_p_asymptotic",
    "score_p_spa",
    "score_spa_status",
    "score_spa_iterations",
    "settings_hash",
    "compatibility_hash",
    "signature_id",
    "signature_member_count",
]


def _solver_null_output_path(args: argparse.Namespace, chunk_index: int) -> Path:
    output_dir = getattr(args, "solver_null_output_dir", None)
    if output_dir:
        return Path(output_dir) / f"chunk{int(chunk_index)}.parquet"
    return Path(
        args.solver_null_output or f"{args.out_prefix}_null_chunk{chunk_index}.parquet"
    )


def _write_solver_null_rows(
    rows: list[dict], output: Path, *, atomic: bool = False
) -> pd.DataFrame:
    output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows, columns=_SOLVER_NULL_COLUMNS)
    write_path = output
    tmp_path: Path | None = None
    if atomic:
        suffix = output.suffix or ".parquet"
        fd, raw_tmp = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=f"{suffix}.tmp", dir=str(output.parent)
        )
        os.close(fd)
        tmp_path = Path(raw_tmp)
        write_path = tmp_path
    try:
        if output.suffix.lower() == ".csv":
            out_df.to_csv(write_path, index=False)
        else:
            out_df.to_parquet(write_path, index=False)
        if tmp_path is not None:
            os.replace(tmp_path, output)
            tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
    return out_df


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def _solver_null_fit_metadata(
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


def _write_solver_null_fit_metadata(
    output: Path, metadata: dict[str, object], *, atomic: bool = False
) -> Path:
    meta_path = output.with_suffix(output.suffix + ".json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metadata, indent=2)
    if not atomic:
        meta_path.write_text(payload)
        return meta_path
    fd, raw_tmp = tempfile.mkstemp(
        prefix=f".{meta_path.name}.", suffix=".tmp", dir=str(meta_path.parent)
    )
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_path, meta_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return meta_path


def _read_solver_null_fit_metadata(output: Path) -> dict[str, object] | None:
    meta_path = output.with_suffix(output.suffix + ".json")
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid solver-null metadata JSON: {meta_path}") from exc


def _validate_completed_solver_null_chunk(
    *,
    output: Path,
    state: dict,
    n_chunks: int,
    chunk_index: int,
) -> bool:
    """Return True only when a completed shard is valid for resume."""

    if not output.exists():
        return False
    metadata = _read_solver_null_fit_metadata(output)
    if metadata is None:
        return False
    actual_hash = str(metadata.get("settings_hash", ""))
    expected_hash = str(state["settings_hash"])
    if actual_hash and actual_hash != expected_hash:
        raise ValueError(
            f"Existing solver-null chunk has settings hash {actual_hash}, expected {expected_hash}: {output}"
        )
    if metadata.get("chunk_index") is not None and int(metadata["chunk_index"]) != int(
        chunk_index
    ):
        raise ValueError(
            f"Existing solver-null chunk metadata has wrong chunk index: {output}"
        )
    if metadata.get("n_chunks") is not None and int(metadata["n_chunks"]) != int(
        n_chunks
    ):
        raise ValueError(
            f"Existing solver-null chunk metadata has wrong chunk count: {output}"
        )
    shard = _read_solver_null_shard(output)
    _validate_solver_null_shard(shard, output, expected_hash)
    expected_output_hash = metadata.get("output_hash_sha256")
    if expected_output_hash:
        observed_output_hash = _file_sha256(output)
        if str(expected_output_hash) != observed_output_hash:
            raise ValueError(
                f"Existing solver-null chunk output hash mismatch: {output}"
            )
    return True


def _optional_array_sha256(value: object) -> str | None:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return "empty"
    return _array_sha256(arr)


def _solver_null_response_signature(
    *,
    prep: dict,
    args: argparse.Namespace,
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
        "covariates_hash": _optional_array_sha256(prep.get("covariates")),
        "pc_covariates_hash": _optional_array_sha256(prep.get("pc_covariates")),
        "busco_hash": _optional_array_sha256(prep.get("busco")),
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


def _selected_solver_null_chunk_tasks(
    state: dict, *, n_chunks: int, chunk_index: int
) -> list[tuple[int, dict[str, object]]]:
    return [
        (task_index, task)
        for task_index, task in enumerate(_iter_solver_null_tasks(state))
        if _task_belongs_to_solver_null_chunk(task_index, n_chunks, chunk_index)
    ]


_SOLVER_NULL_WORKER_CONTEXT: dict[str, object] | None = None


def _init_solver_null_worker(
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    total_task_count: int,
) -> None:
    global _SOLVER_NULL_WORKER_CONTEXT
    _SOLVER_NULL_WORKER_CONTEXT = {
        "prep": prep,
        "args": args,
        "state": state,
        "total_task_count": int(total_task_count),
    }


def _solver_null_fit_chunk_worker(payload: tuple[int, str, dict[str, object]]) -> Path:
    if _SOLVER_NULL_WORKER_CONTEXT is None:
        raise RuntimeError("Solver-null worker context was not initialized")
    chunk_index, output_str, worker_info = payload
    return _write_solver_null_fit_chunk(
        prep=_SOLVER_NULL_WORKER_CONTEXT["prep"],
        args=_SOLVER_NULL_WORKER_CONTEXT["args"],
        state=_SOLVER_NULL_WORKER_CONTEXT["state"],
        total_task_count=int(_SOLVER_NULL_WORKER_CONTEXT["total_task_count"]),
        n_chunks=int(_SOLVER_NULL_WORKER_CONTEXT["args"].solver_null_n_chunks),
        chunk_index=int(chunk_index),
        output=Path(output_str),
        worker_info=worker_info,
    )


def _write_solver_null_fit_chunk(
    *,
    prep: dict,
    args: argparse.Namespace,
    state: dict,
    total_task_count: int,
    n_chunks: int,
    chunk_index: int,
    output: Path,
    worker_info: dict[str, object] | None = None,
) -> Path:
    _validate_solver_null_chunk(chunk_index, n_chunks)
    if getattr(args, "resume", False) and _validate_completed_solver_null_chunk(
        output=output, state=state, n_chunks=n_chunks, chunk_index=chunk_index
    ):
        print(
            f"[calibrate] resume: skipping completed solver-null chunk {chunk_index}: {output}"
        )
        return output

    rows = []
    import time as _time
    import queue as _queue
    import threading as _threading

    t0 = _time.time()
    selected_tasks = _selected_solver_null_chunk_tasks(
        state, n_chunks=n_chunks, chunk_index=chunk_index
    )
    selected_task_count = len(selected_tasks)
    finite_by_mode: Counter[str] = Counter()
    nonfinite_by_mode: Counter[str] = Counter()
    error_by_mode: Counter[str] = Counter()
    selected_by_mode: Counter[str] = Counter()
    selected_by_bin: Counter[str] = Counter()
    dedup_enabled = bool(getattr(args, "solver_null_dedup", True))

    signature_by_pos: list[str] = []
    signature_counts: Counter[str] = Counter()
    for _, task in selected_tasks:
        mode_key = str(task["mode"])
        bin_key = f"{mode_key}:{task['bin_id']}"
        selected_by_mode[mode_key] += 1
        selected_by_bin[bin_key] += 1
        sig = (
            _solver_null_response_signature(
                prep=prep, args=args, state=state, task=task
            )
            if dedup_enabled
            else ""
        )
        signature_by_pos.append(sig)
        if dedup_enabled:
            signature_counts[sig] += 1

    _log_q: _queue.Queue = _queue.Queue(maxsize=512)

    def _log_writer():
        while True:
            msg = _log_q.get()
            if msg is None:
                break
            try:
                print(msg, flush=True)
            except Exception as exc:
                warnings.warn(
                    f"Could not write calibration progress log message: {exc}",
                    RuntimeWarning,
                )

    _log_thread = _threading.Thread(target=_log_writer, daemon=True)
    _log_thread.start()

    def _emit(msg):
        try:
            _log_q.put_nowait(msg)
        except _queue.Full:
            pass

    _emit(
        f"[calibrate] solver_permutation fit chunk {chunk_index}/{n_chunks}: "
        f"{selected_task_count} of {total_task_count} null-solver tasks"
    )

    z_by_signature: dict[str, float] = {}
    score_by_signature: dict[str, tuple[float, float, float, str, int]] = {}
    solves_done = 0
    for pos, (task_index, task) in enumerate(selected_tasks):
        mode_key = str(task["mode"])
        sig = signature_by_pos[pos]
        member_count = int(signature_counts[sig]) if dedup_enabled else 1
        if dedup_enabled and sig in z_by_signature:
            z_val = z_by_signature[sig]
            (
                score_z_val,
                score_p_val,
                score_spa_val,
                score_spa_status,
                score_spa_iterations,
            ) = score_by_signature.get(
                sig, (float("nan"), float("nan"), float("nan"), "not_computed", 0)
            )
        else:
            score_z_val = float("nan")
            score_p_val = float("nan")
            score_spa_val = float("nan")
            score_spa_status = "not_computed"
            score_spa_iterations = 0
            try:
                z_val = _solve_z_for_fit(
                    prep,
                    args,
                    state,
                    task["response"],
                    task["family"],
                    task["null_pheno"],
                )
            except Exception as exc:
                error_by_mode[mode_key] += 1
                z_val = float("nan")
                if error_by_mode[mode_key] <= 3:
                    _emit(
                        f"[calibrate] solve warning mode={mode_key} bin={task['bin_id']} "
                        f"og={task['og_id']} perm={task['perm_index']}: {type(exc).__name__}: {exc}"
                    )
            if dedup_enabled:
                z_by_signature[sig] = float(z_val)
            if bool(getattr(args, "add_pval_fields", False)):
                try:
                    score_res = _solver_result_for_mode(
                        prep=prep,
                        phenotype=task["null_pheno"],
                        response=task["response"],
                        family=task["family"],
                        ridge_lambda=args.ridge_lambda,
                        neff_threshold=args.neff_threshold,
                        rho_blend=args.rho_blend,
                        pad_length=int(state["pad_length"]),
                        bridge_scale=args.bridge_scale,
                        bridge_r2_disable=args.bridge_r2_disable,
                        solver_backend="reverse_score",
                        max_pql_dim=getattr(args, "max_pql_dim", 512),
                        pql_iterations=getattr(args, "pql_iterations", 3),
                        solver_maxiter=getattr(args, "solver_maxiter", 1000),
                        firth_policy=getattr(args, "firth_policy", "always"),
                        firth_max_iter=getattr(args, "firth_max_iter", 25),
                        firth_tol=getattr(args, "firth_tol", 1e-5),
                    )
                    score_z_val = float(score_res.get("z_beta", float("nan")))
                    score_p_val = float(score_res.get("p_value", float("nan")))
                    score_spa_val = float(score_res.get("score_p_spa", float("nan")))
                    score_spa_status = str(
                        score_res.get("score_spa_status", "not_computed")
                    )
                    score_spa_iterations = int(
                        score_res.get("score_spa_iterations", 0) or 0
                    )
                except Exception as exc:
                    if error_by_mode[mode_key] <= 3:
                        _emit(
                            f"[calibrate] score warning mode={mode_key} bin={task['bin_id']} "
                            f"og={task['og_id']} perm={task['perm_index']}: {type(exc).__name__}: {exc}"
                        )
                if dedup_enabled:
                    score_by_signature[sig] = (
                        score_z_val,
                        score_p_val,
                        score_spa_val,
                        score_spa_status,
                        score_spa_iterations,
                    )
            solves_done += 1
        if np.isfinite(z_val):
            finite_by_mode[mode_key] += 1
            rows.append(
                {
                    "mode": task["mode"],
                    "bin_id": task["bin_id"],
                    "orthogroup_id": task["og_id"],
                    "perm_index": int(task["perm_index"]),
                    "task_index": int(task_index),
                    "z": float(z_val),
                    "score_z": float(score_z_val),
                    "score_p_asymptotic": float(score_p_val),
                    "score_p_spa": float(score_spa_val),
                    "score_spa_status": score_spa_status,
                    "score_spa_iterations": int(score_spa_iterations),
                    "settings_hash": state["settings_hash"],
                    "compatibility_hash": state.get("compatibility_hash"),
                    "signature_id": sig if dedup_enabled else None,
                    "signature_member_count": member_count,
                }
            )
        else:
            nonfinite_by_mode[mode_key] += 1
        if solves_done > 0 and solves_done % 50 == 0:
            elapsed = _time.time() - t0
            rate = solves_done / max(elapsed, 1e-6)
            eta = (max(selected_task_count - pos - 1, 0)) / max(rate, 1e-6)
            _emit(
                f"[calibrate] fit solves {solves_done}/{selected_task_count} "
                f"({elapsed:.0f}s elapsed, {rate:.2f}/s, ETA {eta/60:.1f}min, {_memory_status_mb()})"
            )
    _log_q.put(None)
    _log_thread.join(timeout=10)

    _write_solver_null_rows(rows, output, atomic=True)
    output_hash = _file_sha256(output)
    unique_signatures = (
        int(len(signature_counts)) if dedup_enabled else int(selected_task_count)
    )
    dedup_ratio = (
        float(unique_signatures / selected_task_count)
        if selected_task_count > 0
        else float("nan")
    )
    _write_solver_null_fit_metadata(
        output,
        _solver_null_fit_metadata(
            state=state,
            total_task_count=total_task_count,
            selected_task_count=selected_task_count,
            finite_z=len(rows),
            finite_by_mode=finite_by_mode,
            nonfinite_by_mode=nonfinite_by_mode,
            error_by_mode=error_by_mode,
            selected_by_mode=selected_by_mode,
            selected_by_bin=selected_by_bin,
            chunk_index=chunk_index,
            n_chunks=n_chunks,
            worker_info=worker_info,
            dedup_enabled=dedup_enabled,
            unique_signatures=unique_signatures,
            expanded_rows=len(rows),
            dedup_ratio=dedup_ratio,
            output_hash=output_hash,
        ),
        atomic=True,
    )
    print(f"Wrote {output} ({len(rows)} finite null z rows)")
    return output


def _write_solver_null_fit(
    df: pd.DataFrame, prep: dict, args: argparse.Namespace
) -> Path | list[Path]:
    state = _solver_state(df, prep, args, include_nulls=True)
    total_task_count = _solver_null_task_count(state)
    n_chunks = max(1, int(args.solver_null_n_chunks))
    chunk_indices = _resolve_solver_null_chunk_indices(args)
    if len(chunk_indices) > 1 and getattr(args, "solver_null_output", None):
        raise ValueError("--solver-null-output is only valid for single-chunk fit runs")
    if len(chunk_indices) > 1 and not getattr(args, "solver_null_output_dir", None):
        raise ValueError(
            "--solver-null-output-dir is required for packed multi-chunk fit runs"
        )
    outputs = [_solver_null_output_path(args, idx) for idx in chunk_indices]
    workers = max(1, int(getattr(args, "solver_null_workers", 1)))
    workers = min(workers, max(1, len(chunk_indices)))

    if workers == 1:
        written = [
            _write_solver_null_fit_chunk(
                prep=prep,
                args=args,
                state=state,
                total_task_count=total_task_count,
                n_chunks=n_chunks,
                chunk_index=idx,
                output=output,
                worker_info={
                    "worker_count": workers,
                    "worker_slot": 0,
                    "packed_chunk_count": len(chunk_indices),
                    "pid": os.getpid(),
                },
            )
            for idx, output in zip(chunk_indices, outputs)
        ]
    else:
        from concurrent.futures import ProcessPoolExecutor

        worker_payloads = [
            (
                idx,
                str(output),
                {
                    "worker_count": workers,
                    "worker_slot": pos % workers,
                    "packed_chunk_count": len(chunk_indices),
                },
            )
            for pos, (idx, output) in enumerate(zip(chunk_indices, outputs))
        ]
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_solver_null_worker,
            initargs=(prep, args, state, total_task_count),
        ) as pool:
            written = list(pool.map(_solver_null_fit_chunk_worker, worker_payloads))

    if getattr(args, "solver_null_output_dir", None):
        manifest = {
            "settings_hash": state["settings_hash"],
            "compatibility_hash": state.get("compatibility_hash"),
            "n_chunks": n_chunks,
            "chunk_indices": chunk_indices,
            "solver_null_workers": workers,
            "resume": bool(getattr(args, "resume", False)),
            "outputs": [str(path) for path in written],
        }
        manifest_path = Path(args.solver_null_output_dir) / "manifest.json"
        _write_json_atomic(manifest_path, manifest)

    return written[0] if len(written) == 1 else written


def _read_solver_null_shard(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _validate_solver_null_shard(
    shard: pd.DataFrame,
    path: Path,
    expected_hash: str | set[str] | list[str],
    expected_compatibility_hash: str | set[str] | list[str] | None = None,
) -> None:
    required = {"settings_hash", "mode", "bin_id", "z"}
    missing = sorted(required.difference(shard.columns))
    if missing:
        raise ValueError(f"Null shard lacks required columns {missing}: {path}")
    expected_hashes = (
        {str(expected_hash)}
        if isinstance(expected_hash, str)
        else {str(x) for x in expected_hash}
    )
    hashes = {str(x) for x in shard["settings_hash"].dropna().unique()}
    if hashes and hashes.issubset(expected_hashes):
        return
    if (
        expected_compatibility_hash is not None
        and "compatibility_hash" in shard.columns
    ):
        expected_compat = (
            {str(expected_compatibility_hash)}
            if isinstance(expected_compatibility_hash, str)
            else {str(x) for x in expected_compatibility_hash}
        )
        compat_hashes = {str(x) for x in shard["compatibility_hash"].dropna().unique()}
        if compat_hashes and compat_hashes.issubset(expected_compat):
            return
    raise ValueError(
        f"Null shard settings hash mismatch for {path}: {hashes} not in {expected_hashes}"
    )


def _load_solver_null_pools(
    paths: list[Path],
    expected_hash: str | set[str] | list[str],
    expected_compatibility_hash: str | set[str] | list[str] | None = None,
) -> dict[str, dict[str, list[float]]]:
    pools: dict[str, dict[str, list[float]]] = {
        "presence_absence": {},
        "copy_number": {},
    }
    if not paths:
        raise ValueError(
            "--solver-null-input is required when --solver-null-task=apply"
        )
    for path in paths:
        sub = _read_solver_null_shard(path)
        _validate_solver_null_shard(
            sub, path, expected_hash, expected_compatibility_hash
        )
        for row in sub.itertuples(index=False):
            mode = str(getattr(row, "mode"))
            bin_id = str(getattr(row, "bin_id"))
            z_val = float(getattr(row, "z"))
            if np.isfinite(z_val):
                pools.setdefault(mode, {}).setdefault(bin_id, []).append(z_val)
    return pools


def _init_solver_calibration_columns(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    out_df = df.copy()
    out_df["calibration_bin"] = None
    out_df["calibration_null_pool_size"] = 0
    out_df["calibration_null_scheme"] = state["resolved_scheme"]
    out_df["calibration_null_binning"] = state["resolved_binning"]
    return out_df


def _solver_pool_payload_common(
    payload: dict,
    *,
    args: argparse.Namespace,
    state: dict,
    lambda_gc: float,
    lambda_gc_cal: float,
) -> dict:
    payload.update(
        {
            "solver_null_scheme": args.solver_null_scheme,
            "solver_null_scheme_resolved": state["resolved_scheme"],
            "solver_null_binning": state["resolved_binning"],
            "solver_null_perms": args.solver_null_perms,
            "lambda_gc": lambda_gc,
            "lambda_gc_raw": lambda_gc,
            "lambda_gc_calibrated": lambda_gc_cal,
        }
    )
    return payload


def _calibrate_global_solver_pool(
    obs_z: np.ndarray,
    null_pool: np.ndarray,
    *,
    args: argparse.Namespace,
    state: dict,
    mode_name: str,
) -> tuple[np.ndarray, dict, float, float]:
    lambda_gc = lambda_gc_from_z(obs_z)
    p_cal, payload = _calibrate_mode_from_pooled_null(
        obs_z, null_pool, min_pool=args.solver_null_min_pool
    )
    lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
    _solver_pool_payload_common(
        payload,
        args=args,
        state=state,
        lambda_gc=lambda_gc,
        lambda_gc_cal=lambda_gc_cal,
    )
    payload["solver_null_ogs"] = _selected_solver_og_count_for_mode(state, mode_name)
    if payload["solver_null_ogs"] == 0 and state.get("resolved_binning") == "global":
        payload["solver_null_ogs"] = len(state.get("selected_ogs", []))
    return p_cal, payload, lambda_gc, lambda_gc_cal


def _calibrate_binned_solver_rows(
    sub: pd.DataFrame,
    *,
    mode_name: str,
    mode_meta: dict[str, dict],
    bin_pools: dict[str, dict[str, list[float]]],
    min_pool: int,
) -> tuple[np.ndarray, list[str], list[int], int, int, np.ndarray]:
    obs_z = sub["z_score"].to_numpy(dtype=float)
    p_cal = np.full(obs_z.shape, np.nan, dtype=float)
    row_bins: list[str] = []
    row_pool_sizes: list[int] = []
    fallback_count = 0
    unavailable_count = 0
    global_pool = np.asarray(
        [z for vals in bin_pools.get(mode_name, {}).values() for z in vals],
        dtype=float,
    )
    for pos, (_, row) in enumerate(sub.iterrows()):
        og_id = str(row["orthogroup_id"])
        bin_id = mode_meta.get(mode_name, {}).get(og_id, {}).get("bin")
        if bin_id is None:
            row_bins.append("unavailable")
            row_pool_sizes.append(0)
            unavailable_count += 1
            continue
        bin_pool = np.asarray(
            bin_pools.get(mode_name, {}).get(str(bin_id), []), dtype=float
        )
        if bin_pool.size >= min_pool:
            pool = bin_pool
            row_bins.append(f"{mode_name}:{bin_id}")
        elif global_pool.size >= min_pool:
            pool = global_pool
            row_bins.append(f"{mode_name}:{bin_id}:global_fallback")
            fallback_count += 1
        else:
            row_bins.append(f"{mode_name}:{bin_id}:unavailable")
            row_pool_sizes.append(int(bin_pool.size))
            unavailable_count += 1
            continue
        row_pool_sizes.append(int(pool.size))
        p_cal[pos] = _mid_p_from_abs(float(row["z_score"]), pool)
    return (
        p_cal,
        row_bins,
        row_pool_sizes,
        fallback_count,
        unavailable_count,
        global_pool,
    )


def _binned_solver_pool_payload(
    *,
    args: argparse.Namespace,
    state: dict,
    mode_name: str,
    selected_by_mode: dict[str, dict[str, list[str]]],
    bin_payload: dict[str, object],
    bin_pools: dict[str, dict[str, list[float]]],
    global_pool: np.ndarray,
    fallback_count: int,
    unavailable_count: int,
    lambda_gc: float,
    lambda_gc_cal: float,
) -> dict:
    payload = {
        "mode": "solver_permutation_binned_empirical",
        "z_input": "abs_z_score",
        "null_pool_size": int(global_pool.size),
        "z": [],
        "p": [],
        "solver_null_ogs": int(
            sum(len(v) for v in selected_by_mode.get(mode_name, {}).values())
        ),
        "solver_reps_per_bin": args.solver_reps_per_bin,
        "solver_representative_min_raw_p": args.solver_representative_min_raw_p,
        "bin_edges": bin_payload.get(mode_name, {}),
        "bins": {
            bin_id: {
                "representative_ogs": selected_by_mode.get(mode_name, {}).get(
                    bin_id, []
                ),
                "null_pool_size": int(len(vals)),
            }
            for bin_id, vals in sorted(bin_pools.get(mode_name, {}).items())
        },
        "global_fallback_rows": int(fallback_count),
        "unavailable_rows": int(unavailable_count),
        "min_p_resolution": float(
            1.0
            / (
                1.0
                + max(
                    [len(vals) for vals in bin_pools.get(mode_name, {}).values()] or [0]
                )
            )
        ),
    }
    return _solver_pool_payload_common(
        payload,
        args=args,
        state=state,
        lambda_gc=lambda_gc,
        lambda_gc_cal=lambda_gc_cal,
    )


def _apply_solver_pools_to_df(
    df: pd.DataFrame,
    args: argparse.Namespace,
    state: dict,
    bin_pools: dict[str, dict[str, list[float]]],
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, float], dict[str, float], float]:
    out_df = _init_solver_calibration_columns(df, state)
    mode_payload: dict[str, dict] = {}
    lambda_raw_map: dict[str, float] = {}
    lambda_cal_map: dict[str, float] = {}

    resolved_binning = str(state["resolved_binning"])
    mode_meta = state.get("mode_meta", {})
    bin_payload = state.get("bin_payload", {})
    selected_by_mode = state.get("selected_by_mode", {})

    for mode_name, sub in out_df.groupby("test_mode"):
        sub_testable, not_testable_count = _mark_not_testable_calibration(out_df, sub)
        obs_z = sub_testable["z_score"].to_numpy(dtype=float)
        if _mode_uses_global_solver_pool(resolved_binning, mode_name):
            null_pool = (
                np.asarray(bin_pools.get(mode_name, {}).get("global", []), dtype=float)
                if resolved_binning == "global"
                else _flatten_mode_null_pool(bin_pools, mode_name)
            )
            p_cal, payload, lambda_gc, lambda_gc_cal = _calibrate_global_solver_pool(
                obs_z,
                null_pool,
                args=args,
                state=state,
                mode_name=mode_name,
            )
            out_df.loc[sub_testable.index, "p_val_calibrated"] = p_cal
            out_df.loc[sub_testable.index, "calibration_bin"] = (
                "global" if resolved_binning == "global" else f"{mode_name}:global"
            )
            out_df.loc[sub_testable.index, "calibration_null_pool_size"] = int(
                null_pool.size
            )
            payload["mode_null_binning"] = "global"
            payload["not_testable_rows"] = not_testable_count
            if resolved_binning == "hybrid":
                payload["source_bins"] = {
                    bin_id: int(len(vals))
                    for bin_id, vals in sorted(bin_pools.get(mode_name, {}).items())
                }
            lambda_raw_map[mode_name] = lambda_gc
            lambda_cal_map[mode_name] = lambda_gc_cal
            mode_payload[mode_name] = payload
            continue

        lambda_gc = lambda_gc_from_z(obs_z)
        lambda_raw_map[mode_name] = lambda_gc
        (
            p_cal,
            row_bins,
            row_pool_sizes,
            fallback_count,
            unavailable_count,
            global_pool,
        ) = _calibrate_binned_solver_rows(
            sub_testable,
            mode_name=mode_name,
            mode_meta=mode_meta,
            bin_pools=bin_pools,
            min_pool=args.solver_null_min_pool,
        )
        out_df.loc[sub_testable.index, "p_val_calibrated"] = p_cal
        out_df.loc[sub_testable.index, "calibration_bin"] = row_bins
        out_df.loc[sub_testable.index, "calibration_null_pool_size"] = row_pool_sizes
        lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
        payload = _binned_solver_pool_payload(
            args=args,
            state=state,
            mode_name=mode_name,
            selected_by_mode=selected_by_mode,
            bin_payload=bin_payload,
            bin_pools=bin_pools,
            global_pool=global_pool,
            fallback_count=fallback_count,
            unavailable_count=unavailable_count,
            lambda_gc=lambda_gc,
            lambda_gc_cal=lambda_gc_cal,
        )
        payload["mode_null_binning"] = "matched"
        payload["not_testable_rows"] = not_testable_count
        lambda_cal_map[mode_name] = lambda_gc_cal
        mode_payload[mode_name] = payload
    return out_df, mode_payload, lambda_raw_map, lambda_cal_map, float(state["lam_hat"])


def _resolve_parametric_null_modes(args: argparse.Namespace) -> list[str]:
    """Resolve and validate diagnostic parametric null-mode sequence."""

    allowed_modes = {"pagel", "iid", "clade"}

    def _norm_mode(name: str) -> str:
        return name.strip().lower()

    if args.null_mode == "mix":
        if not args.null_mix:
            raise ValueError("--null-mix must be provided when --null-mode=mix")
        mode_sequence = [_norm_mode(m) for m in args.null_mix.split(",") if m.strip()]
    else:
        mode_sequence = [_norm_mode(args.null_mode)]
    if not mode_sequence:
        raise ValueError("At least one null mode must be specified")
    for mode in mode_sequence:
        if mode not in allowed_modes:
            raise ValueError(
                f"Unsupported null mode '{mode}'. Choose from {sorted(allowed_modes)}"
            )
    return mode_sequence


def _parametric_clade_block_map(
    *,
    args: argparse.Namespace,
    species_list: list[str] | None,
    n_species: int,
    mode_sequence: list[str],
) -> tuple[np.ndarray | None, int]:
    """Build per-species clade block ids for clade-mode parametric nulls."""

    if "clade" not in mode_sequence:
        return None, 0
    if species_list is None or not species_list:
        raise ValueError(
            "prep NPZ must include species_list when using clade null mode"
        )
    if not args.species_tree:
        raise ValueError("--species-tree is required when using clade null mode")
    blocks = derive_clade_blocks(
        args.species_tree, species_list, target_blocks=args.clade_blocks
    )
    block_map = np.full(n_species, -1, dtype=int)
    for idx, blk in enumerate(blocks):
        for sp_idx in blk:
            block_map[sp_idx] = idx
    if np.any(block_map < 0):
        missing = np.where(block_map < 0)[0]
        for sp_idx in missing:
            block_map[sp_idx] = int(block_map.max() + 1)
    n_blocks = int(block_map.max() + 1) if block_map.size else 0
    return block_map, n_blocks


def _parametric_guard_info(
    obs_z: np.ndarray,
    n_eff: float,
    *,
    guard_neff: float = 25.0,
    guard_sd_hi: float = 2.0,
) -> tuple[float, dict[str, object]]:
    """Return diagnostic guard scale and metadata for parametric null calibration."""

    obs_sd = float(np.std(obs_z))
    reasons = []
    if n_eff < guard_neff:
        reasons.append("low_neff")
    if obs_sd > guard_sd_hi:
        reasons.append("inflated_sd")
    guard_scale = obs_sd if reasons else 1.0
    return obs_sd, {
        "enabled": bool(reasons),
        "reasons": reasons,
        "scale_factor": guard_scale,
    }


def _accumulate_midp_counts_from_chunk(
    *,
    gt: np.ndarray,
    eq: np.ndarray,
    abs_obs: np.ndarray,
    chunk_scaled: np.ndarray,
) -> None:
    """Update greater-than/equal mid-p counts from one sorted null chunk."""

    abs_norm = np.abs(chunk_scaled)
    abs_norm.sort()
    m = abs_norm.size
    hi = np.searchsorted(abs_norm, abs_obs, side="right")
    lo = np.searchsorted(abs_norm, abs_obs, side="left")
    gt += m - hi
    eq += hi - lo


def _solver_permutation_calibration(
    df: pd.DataFrame,
    prep: dict,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, float], dict[str, float], float]:
    species_list = prep.get("species_list")
    if not species_list:
        raise ValueError(
            "prep NPZ must include species_list for solver-permutation calibration"
        )
    candidate_ids = set(df["orthogroup_id"].astype(str))
    feature_matrix, _feature_metadata = _feature_matrix_paths_for_args(args)
    stream_feature_selection = bool(feature_matrix)
    stream_count_selection = bool(
        getattr(args, "count_matrix", None) or getattr(args, "matrix_cache", None)
    )
    predictor_map: dict[str, object] = {}
    lam_hat, _ = estimate_pagels_lambda(
        np.asarray(prep["phenotype"], float), np.asarray(prep["phylo_cov"], float)
    )
    resolved_scheme = _resolve_solver_null_scheme(
        args.solver_null_scheme, np.asarray(prep["phenotype"], float)
    )
    resolved_binning = _resolve_solver_null_binning(
        args.solver_null_binning, resolved_scheme
    )

    clade_blocks = None
    if resolved_scheme in {"clade", "fixed_trait_clade"}:
        if not args.species_tree:
            raise ValueError(
                f"--species-tree is required for --solver-null-scheme {resolved_scheme}"
            )
        clade_blocks = derive_clade_blocks(
            args.species_tree, species_list, target_blocks=args.clade_blocks
        )

    rng = np.random.default_rng(args.seed)
    pad_length = args.pad_length if args.pad_length > 0 else int(len(prep["phenotype"]))
    null_response_permutation_indices = None
    if _is_response_null_scheme(resolved_scheme):
        null_phenotypes = np.repeat(
            np.asarray(prep["phenotype"], float)[None, :],
            int(args.solver_null_perms),
            axis=0,
        )
        null_response_permutation_indices = (
            _generate_solver_response_permutation_indices(
                n_species=len(species_list),
                resolved_scheme=resolved_scheme,
                n_null=args.solver_null_perms,
                clade_blocks=clade_blocks,
                rng=rng,
            )
        )
    else:
        null_phenotypes = _generate_solver_null_batch(
            prep=prep,
            resolved_scheme=resolved_scheme,
            n_null=args.solver_null_perms,
            lam_hat=float(lam_hat),
            clade_blocks=clade_blocks,
            rng=rng,
        )

    import time as _time

    _t_start = _time.time()

    mode_payload: dict[str, dict] = {}
    lambda_raw_map: dict[str, float] = {}
    lambda_cal_map: dict[str, float] = {}
    out_df = df.copy()
    out_df["calibration_bin"] = None
    out_df["calibration_null_pool_size"] = 0
    out_df["calibration_null_scheme"] = resolved_scheme
    out_df["calibration_null_binning"] = resolved_binning

    def _solve_z(response: np.ndarray, family: str, null_pheno: np.ndarray) -> float:
        res = _solver_result_for_mode(
            prep=prep,
            phenotype=null_pheno,
            response=response,
            family=family,
            ridge_lambda=args.ridge_lambda,
            neff_threshold=args.neff_threshold,
            rho_blend=args.rho_blend,
            pad_length=pad_length,
            bridge_scale=args.bridge_scale,
            bridge_r2_disable=args.bridge_r2_disable,
            solver_backend=getattr(args, "solver_backend", "auto"),
            max_pql_dim=getattr(args, "max_pql_dim", 512),
            pql_iterations=getattr(args, "pql_iterations", 3),
            solver_maxiter=getattr(args, "solver_maxiter", 1000),
            firth_policy=getattr(args, "firth_policy", "always"),
            firth_max_iter=getattr(args, "firth_max_iter", 25),
            firth_tol=getattr(args, "firth_tol", 1e-5),
        )
        return float(res.get("z_beta", float("nan")))

    if resolved_binning == "global":
        if stream_feature_selection:
            _mode_meta_unused, _bin_payload_unused, global_meta = (
                _stream_feature_solver_metadata(
                    args,
                    species_list,
                    candidate_ids,
                    presence_bins=args.solver_presence_bins,
                    copy_bins=args.solver_copy_bins,
                )
            )
            selected_ogs = _select_solver_null_orthogroups_from_meta(
                global_meta, args.solver_null_ogs, args.seed
            )
            predictor_map = _load_predictor_map(args, species_list, selected_ogs)
        elif stream_count_selection:
            _mode_meta_unused, _bin_payload_unused, global_meta = (
                _stream_count_solver_metadata(
                    args,
                    species_list,
                    candidate_ids,
                    presence_bins=args.solver_presence_bins,
                    copy_bins=args.solver_copy_bins,
                )
            )
            selected_ogs = _select_solver_null_orthogroups_from_meta(
                global_meta, args.solver_null_ogs, args.seed
            )
            predictor_map = _load_predictor_map(args, species_list, selected_ogs)
        else:
            predictor_map = _load_predictor_map(args, species_list)
            selected_ogs = _select_solver_null_orthogroups(
                predictor_map,
                candidate_ids,
                args.solver_null_ogs,
                args.seed,
            )
        if not selected_ogs:
            raise ValueError(
                "Solver-permutation calibration did not select any orthogroups"
            )

        selected_mode_count = sum(
            len(_mode_responses_for_predictor(og_id, predictor_map[og_id], args))
            for og_id in selected_ogs
            if og_id in predictor_map
        )
        _solves_total = selected_mode_count * int(null_phenotypes.shape[0])
        print(
            f"[calibrate] solver_permutation global loop: {len(selected_ogs)} OGs x "
            f"{null_phenotypes.shape[0]} null phenotypes x dynamic modes = {_solves_total} solves",
            flush=True,
        )

        task_state = {
            "predictor_map": predictor_map,
            "null_phenotypes": null_phenotypes,
            "null_response_permutation_indices": null_response_permutation_indices,
            "resolved_binning": "global",
            "selected_ogs": selected_ogs,
            "args": args,
        }
        pooled_nulls, solve_errors = _collect_solver_null_pools(
            tasks=_iter_solver_null_tasks(task_state),
            resolved_binning="global",
            solve_task=lambda task: _solve_z(
                task["response"], task["family"], task["null_pheno"]
            ),
            total_tasks=_solves_total,
            progress_started_at=_t_start,
            failure_message="Solver-permutation null solve failed",
        )

        for mode_name, sub in out_df.groupby("test_mode"):
            sub_testable, not_testable_count = _mark_not_testable_calibration(
                out_df, sub
            )
            obs_z = sub_testable["z_score"].to_numpy(dtype=float)
            lambda_gc = lambda_gc_from_z(obs_z)
            lambda_raw_map[mode_name] = lambda_gc
            null_pool = np.asarray(pooled_nulls.get(mode_name, []), dtype=float)
            p_cal, payload = _calibrate_mode_from_pooled_null(
                obs_z,
                null_pool,
                min_pool=args.solver_null_min_pool,
            )
            payload.update(
                {
                    "solver_null_scheme": args.solver_null_scheme,
                    "solver_null_scheme_resolved": resolved_scheme,
                    "solver_null_binning": resolved_binning,
                    "solver_null_ogs": len(selected_ogs),
                    "solver_null_perms": int(null_phenotypes.shape[0]),
                    "solver_null_error_count": int(sum(solve_errors.values())),
                    "solver_null_errors_by_mode": dict(solve_errors),
                    "not_testable_rows": not_testable_count,
                }
            )
            out_df.loc[sub_testable.index, "p_val_calibrated"] = p_cal
            out_df.loc[sub_testable.index, "calibration_bin"] = "global"
            out_df.loc[sub_testable.index, "calibration_null_pool_size"] = int(
                null_pool.size
            )
            lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
            payload["lambda_gc"] = lambda_gc
            payload["lambda_gc_raw"] = lambda_gc
            payload["lambda_gc_calibrated"] = lambda_gc_cal
            lambda_cal_map[mode_name] = lambda_gc_cal
            mode_payload[mode_name] = payload
        return out_df, mode_payload, lambda_raw_map, lambda_cal_map, float(lam_hat)

    if resolved_binning not in {"matched", "hybrid"}:
        raise ValueError(f"Unsupported solver null binning mode: {resolved_binning}")

    if stream_feature_selection:
        mode_meta, bin_payload, _global_meta = _stream_feature_solver_metadata(
            args,
            species_list,
            candidate_ids,
            presence_bins=args.solver_presence_bins,
            copy_bins=args.solver_copy_bins,
        )
    elif stream_count_selection:
        mode_meta, bin_payload, _global_meta = _stream_count_solver_metadata(
            args,
            species_list,
            candidate_ids,
            presence_bins=args.solver_presence_bins,
            copy_bins=args.solver_copy_bins,
        )
    else:
        predictor_map = _load_predictor_map(args, species_list)
        mode_meta, bin_payload = _build_solver_bin_metadata(
            predictor_map,
            candidate_ids,
            presence_bins=args.solver_presence_bins,
            copy_bins=args.solver_copy_bins,
            args=args,
        )
    _attach_solver_raw_p_metadata(mode_meta, df)
    selected_by_mode: dict[str, dict[str, list[str]]] = {}
    for mode_offset, (mode_name, meta_by_id) in enumerate(sorted(mode_meta.items())):
        selected_by_mode[mode_name] = _select_representatives_by_bin(
            meta_by_id,
            n_select=args.solver_null_ogs,
            reps_per_bin=args.solver_reps_per_bin,
            seed=args.seed + mode_offset,
            min_raw_p=args.solver_representative_min_raw_p,
        )
    if not any(selected_by_mode[mode] for mode in selected_by_mode):
        raise ValueError(
            "Matched solver-permutation calibration did not select any representative orthogroups"
        )
    if stream_feature_selection or stream_count_selection:
        selected_ids = {
            og_id
            for by_bin in selected_by_mode.values()
            for ogs in by_bin.values()
            for og_id in ogs
        }
        predictor_map = _load_predictor_map(args, species_list, selected_ids)

    _solves_total = int(null_phenotypes.shape[0]) * sum(
        len(ogs) for by_bin in selected_by_mode.values() for ogs in by_bin.values()
    )
    print(
        f"[calibrate] solver_permutation {resolved_binning} loop: "
        f"{sum(len(ogs) for by_bin in selected_by_mode.values() for ogs in by_bin.values())} representative mode-OGs "
        f"x {null_phenotypes.shape[0]} null phenotypes = {_solves_total} solves",
        flush=True,
    )
    task_state = {
        "predictor_map": predictor_map,
        "null_phenotypes": null_phenotypes,
        "null_response_permutation_indices": null_response_permutation_indices,
        "resolved_binning": resolved_binning,
        "selected_by_mode": selected_by_mode,
        "args": args,
    }
    bin_pools, solve_errors_by_mode = _collect_solver_null_pools(
        tasks=_iter_solver_null_tasks(task_state),
        resolved_binning=resolved_binning,
        solve_task=lambda task: _solve_z(
            task["response"], task["family"], task["null_pheno"]
        ),
        total_tasks=_solves_total,
        progress_started_at=_t_start,
        failure_message=f"Solver-permutation {resolved_binning}-bin null solve failed",
    )

    apply_state = {
        "resolved_scheme": resolved_scheme,
        "resolved_binning": resolved_binning,
        "lam_hat": float(lam_hat),
        "mode_meta": mode_meta,
        "bin_payload": bin_payload,
        "selected_by_mode": selected_by_mode,
    }
    out_df, mode_payload, lambda_raw_map, lambda_cal_map, lam_out = (
        _apply_solver_pools_to_df(df, args, apply_state, bin_pools)
    )
    for mode_name, payload in mode_payload.items():
        payload["solver_null_error_count"] = int(
            sum(
                count
                for key, count in solve_errors_by_mode.items()
                if key.startswith(f"{mode_name}:")
            )
        )
        payload["solver_null_errors_by_mode"] = {
            key: count
            for key, count in solve_errors_by_mode.items()
            if key.startswith(f"{mode_name}:")
        }
    return out_df, mode_payload, lambda_raw_map, lambda_cal_map, lam_out


def _parametric_calibration(
    df: pd.DataFrame,
    prep: dict,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, float], dict[str, float], float]:
    """DIAGNOSTIC ONLY — do not use for inference.

    This approach has a fundamental statistical flaw: it compares solver-produced
    z_beta statistics (which encode gene tree structure, phylogenetic random effects,
    and optimization artifacts) against normalized random phenotype draws from
    MVN(0, V_lambda).  These are on completely different scales and have different
    distributional properties, so the resulting p-values do NOT have a valid
    uniform-under-null guarantee.

    The guard scaling (by observed SD) attempts to match first moments but cannot
    fix the distributional mismatch.

    Use ``--calibration-backend solver_permutation`` instead, which re-runs the
    actual solver under permuted phenotypes and produces valid null z-scores.
    """
    pheno = prep["phenotype"]
    phylo_cov = prep["phylo_cov"]
    n_eff = float(prep["n_eff"])
    species_list = prep.get("species_list")
    mode_sequence = _resolve_parametric_null_modes(args)
    block_map, n_blocks = _parametric_clade_block_map(
        args=args,
        species_list=species_list,
        n_species=len(pheno),
        mode_sequence=mode_sequence,
    )

    lam_hat, _ = estimate_pagels_lambda(pheno, phylo_cov)
    ctx = {
        "phylo_cov": phylo_cov,
        "lam_hat": lam_hat,
        "n_species": len(pheno),
        "block_map": block_map,
        "n_blocks": n_blocks,
        "clade_noise": max(0.0, args.clade_noise),
    }

    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        pa = pq = None  # type: ignore

    parquet_enabled = (not args.skip_null_parquet) and (
        pa is not None and pq is not None
    )
    out_df = df.copy()
    mode_payload: dict[str, dict] = {}
    lambda_raw_map: dict[str, float] = {}
    lambda_cal_map: dict[str, float] = {}
    parquet_map: dict[str, str | None] = {}

    grouped = list(out_df.groupby("test_mode"))
    if not grouped:
        raise ValueError("No test_mode column found in genome-wide stats")

    for offset, (mode_name, sub) in enumerate(grouped):
        sub_testable, not_testable_count = _mark_not_testable_calibration(out_df, sub)
        obs_z = sub_testable["z_score"].to_numpy(dtype=float)
        if obs_z.size == 0:
            mode_payload[mode_name] = {
                "mode": "no_testable_rows",
                "z_input": "abs_z_score",
                "not_testable_rows": not_testable_count,
            }
            lambda_raw_map[mode_name] = float("nan")
            lambda_cal_map[mode_name] = float("nan")
            continue

        plan_seed = args.seed + offset
        plan, mode_counts = _build_plan(
            mode_sequence, args.n_null, args.null_batch_size, plan_seed
        )
        mode_stats = _compute_null_stats(plan, ctx)
        pool_size = len(pheno) * args.n_null

        obs_sd, guard_info = _parametric_guard_info(obs_z, n_eff)
        guard_scale = float(guard_info["scale_factor"])

        pq_writer = None
        pq_path = None
        if parquet_enabled:
            pq_path = Path(f"{args.out_prefix}_{mode_name}_null_chunks.parquet")
            if pq_path.exists():
                pq_path.unlink()
            pq_writer = pq.ParquetWriter(
                str(pq_path), pa.schema([("chunk", pa.int32()), ("z", pa.float32())])
            )

        gt = np.zeros(obs_z.size, dtype=np.int64)
        eq = np.zeros(obs_z.size, dtype=np.int64)
        abs_obs = np.abs(obs_z)

        chunk_counter = 0
        for entry in plan:
            chunk = _generate_chunk(entry, ctx)
            stats = mode_stats[entry["mode"]]
            chunk_norm = (chunk - stats["mean"]) / stats["std"]
            chunk_scaled = chunk_norm * guard_scale

            if pq_writer is not None:
                chunk_col = np.full(chunk_scaled.size, chunk_counter, dtype=np.int32)
                table = pa.Table.from_pydict(
                    {"chunk": chunk_col, "z": chunk_scaled.astype(np.float32)}
                )
                pq_writer.write_table(table)

            _accumulate_midp_counts_from_chunk(
                gt=gt,
                eq=eq,
                abs_obs=abs_obs,
                chunk_scaled=chunk_scaled,
            )
            chunk_counter += 1

        if pq_writer is not None:
            pq_writer.close()

        mid = (1.0 + gt + 0.5 * eq) / (1.0 + pool_size)
        payload: dict[str, object]
        try:
            z_grid, p_grid = isotonic_decreasing_fit(np.abs(obs_z), mid)
            p_cal = apply_isotonic_calibrator(np.abs(obs_z), {"z": z_grid, "p": p_grid})
            payload = {
                "mode": "isotonic",
                "z_input": "abs_z_score",
                "obs_sd": obs_sd,
                "guard": guard_info,
                "z": z_grid.tolist(),
                "p": p_grid.tolist(),
            }
        except Exception as exc:
            warnings.warn(
                f"Isotonic calibration failed for mode {mode_name}; "
                f"falling back to empirical mid-p values: {exc}",
                RuntimeWarning,
            )
            p_cal = mid
            payload = {
                "mode": "empirical",
                "z_input": "abs_z_score",
                "obs_sd": obs_sd,
                "guard": guard_info,
                "z": [],
                "p": [],
            }

        out_df.loc[sub_testable.index, "p_val_calibrated"] = p_cal
        lambda_gc = lambda_gc_from_z(obs_z)
        payload["lambda_gc"] = lambda_gc
        payload["lambda_gc_raw"] = lambda_gc
        lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
        payload["lambda_gc_calibrated"] = lambda_gc_cal
        lambda_raw_map[mode_name] = lambda_gc
        lambda_cal_map[mode_name] = lambda_gc_cal
        if pq_path is not None:
            payload["null_chunks_parquet"] = str(pq_path)
            parquet_map[mode_name] = str(pq_path)
        else:
            parquet_map[mode_name] = None
        payload["null_mode_counts"] = mode_counts
        payload["pool_size"] = pool_size
        payload["not_testable_rows"] = not_testable_count
        mode_payload[mode_name] = payload

    mode_payload["_parquet"] = (
        parquet_map  # internal helper removed before JSON aliases
    )
    mode_payload["_meta"] = {
        "n_null": args.n_null,
        "null_batch_size": args.null_batch_size,
        "null_modes": mode_sequence,
        "n_eff": n_eff,
    }
    return out_df, mode_payload, lambda_raw_map, lambda_cal_map, float(lam_hat)


def main(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    df = _ensure_test_mode_column(_read_result_table(args.genome_wide))
    prep = _load_prep_bundle(args.prep_npz)

    _apply_auto_rho(args, prep)

    if args.calibration_backend == "solver_permutation":
        _validate_solver_permutation_args(args)
        if args.solver_null_task == "fit":
            out_null = _write_solver_null_fit(df, prep, args)
            write_provenance(
                _solver_fit_provenance_path(out_null, args),
                repo_root=repo_root,
                argv=sys.argv,
                inputs=_solver_fit_input_paths(args),
                outputs=_solver_fit_provenance_outputs(out_null),
                extra={"stage": "calibrate_fit", "solver_null_task": "fit"},
            )
            return
        if args.solver_null_task == "apply":
            state = _solver_state(df, prep, args, include_nulls=False)
            inputs = _expand_paths(args.solver_null_input or [])
            expected_hashes = _solver_apply_expected_hashes(args, state)
            expected_compatibility_hashes = _solver_apply_expected_compatibility_hashes(
                args, state
            )
            bin_pools = _load_solver_null_pools(
                inputs, expected_hashes, expected_compatibility_hashes
            )
            df, mode_payload, lambda_raw_map, lambda_cal_map, lam_hat = (
                _apply_solver_pools_to_df(df, args, state, bin_pools)
            )
            if bool(getattr(args, "add_pval_fields", False)):
                score_pools = _load_solver_null_pools_for_column(
                    inputs,
                    expected_hashes,
                    column="score_z",
                    expected_compatibility_hash=expected_compatibility_hashes,
                )
                df = _add_pval_fields(
                    df,
                    prep=prep,
                    args=args,
                    state=state,
                    z_pools=bin_pools,
                    score_pools=score_pools,
                )
        else:
            df, mode_payload, lambda_raw_map, lambda_cal_map, lam_hat = (
                _solver_permutation_calibration(df, prep, args)
            )
            if bool(getattr(args, "add_pval_fields", False)):
                df = _add_pval_fields(df, prep=prep, args=args)
    else:
        if args.solver_null_task != "full":
            raise ValueError(
                "--solver-null-task is only supported with --calibration-backend solver_permutation"
            )
        print(
            "WARNING: --calibration-backend=parametric is diagnostic-only during the calibration repair; "
            "do not treat its p-values/FDR as final inference.",
            file=sys.stderr,
        )
        df, mode_payload, lambda_raw_map, lambda_cal_map, lam_hat = (
            _parametric_calibration(df, prep, args)
        )
        if bool(getattr(args, "add_pval_fields", False)):
            df = _add_pval_fields(df, prep=prep, args=args)

    df, top, paths = _finalize_calibration_results(
        args=args,
        prep=prep,
        df=df,
        mode_payload=mode_payload,
        lambda_raw_map=lambda_raw_map,
        lambda_cal_map=lambda_cal_map,
        lam_hat=lam_hat,
    )
    write_provenance(
        paths["provenance"],
        repo_root=repo_root,
        argv=sys.argv,
        inputs=_calibration_input_paths(args),
        outputs=_calibration_provenance_outputs(paths),
        extra={
            "stage": "calibrate",
            "calibration_backend": args.calibration_backend,
            "solver_null_task": args.solver_null_task,
        },
    )
    print(f"Wrote {paths['genome_wide']} and {paths['top_candidates']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate deterministic ridge outputs")
    p.add_argument("--genome-wide", required=True)
    p.add_argument("--prep-npz", required=True)
    p.add_argument(
        "--trait-name",
        default=None,
        help="Optional trait label to write into calibrated result rows when the input table lacks a trait column",
    )
    p.add_argument(
        "--calibration-backend",
        choices=["parametric", "solver_permutation"],
        default="parametric",
        help="Calibration backend; preferred current choice is explicit solver_permutation, while parametric remains legacy diagnostic-only",
    )
    p.add_argument(
        "--n-null",
        type=int,
        default=200000,
        help="Number of Pagel-λ null phenotypes to draw (shared across test modes)",
    )
    p.add_argument(
        "--top-n",
        type=int,
        default=2000,
        help="Number of rows to keep in the top-candidates CSV (full genome-wide CSV always emitted)",
    )
    p.add_argument(
        "--null-batch-size",
        type=int,
        default=10000,
        help="Number of phenotypes to simulate per batch when streaming null draws",
    )
    p.add_argument(
        "--skip-null-parquet",
        action="store_true",
        help="Disable writing streamed normalized null chunks to Parquet",
    )
    p.add_argument(
        "--null-mode",
        choices=["pagel", "iid", "clade", "mix"],
        default="pagel",
        help="Null draw strategy; mix lets you specify multiple modes via --null-mix",
    )
    p.add_argument(
        "--null-mix",
        default=None,
        help="Comma-separated list of null modes when --null-mode=mix (e.g., pagel,iid,clade)",
    )
    p.add_argument(
        "--species-tree",
        default=None,
        help="Species tree (Newick) required for clade null mode",
    )
    p.add_argument(
        "--clade-blocks",
        type=int,
        default=16,
        help="Target number of monophyletic blocks for clade null mode",
    )
    p.add_argument(
        "--clade-noise",
        type=float,
        default=0.1,
        help="Extra iid noise added to clade null draws",
    )
    p.add_argument(
        "--solver-null-ogs",
        type=int,
        default=400,
        help="Number of orthogroups to sample for solver-permutation calibration",
    )
    p.add_argument(
        "--solver-null-perms",
        type=int,
        default=0,
        help="Permutations per sampled orthogroup for solver-permutation calibration",
    )
    p.add_argument(
        "--solver-null-task",
        choices=["full", "fit", "apply"],
        default="full",
        help="Run calibration end-to-end, write null z shards only, or apply precomputed null z shards",
    )
    p.add_argument(
        "--solver-null-chunk-index",
        type=int,
        default=0,
        help="0-based null task chunk index for --solver-null-task=fit",
    )
    p.add_argument(
        "--solver-null-n-chunks",
        type=int,
        default=1,
        help="Total null task chunks for --solver-null-task=fit",
    )
    p.add_argument(
        "--solver-null-workers",
        type=int,
        default=1,
        help="Local worker processes for packed --solver-null-task=fit chunk execution",
    )
    p.add_argument(
        "--solver-null-output-dir",
        default=None,
        help="Directory for deterministic packed fit outputs named chunk{index}.parquet",
    )
    p.add_argument(
        "--solver-null-chunk-indices",
        default=None,
        help="Comma/range chunk indices for packed fit runs, e.g. 0,1,5-9",
    )
    p.add_argument(
        "--solver-null-output",
        default=None,
        help="Null z shard output path for --solver-null-task=fit (.parquet or .csv)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip valid completed solver-null fit chunks with matching metadata",
    )
    p.add_argument(
        "--solver-null-dedup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable exact response-vector deduplication within solver-null fit chunks",
    )
    p.add_argument(
        "--solver-null-pool-plan",
        default=None,
        help="Advanced JSON pool plan limiting fit tasks to requested mode:bin null depths",
    )
    p.add_argument(
        "--solver-null-input",
        action="append",
        default=None,
        help="Null z shard input/glob for --solver-null-task=apply (.parquet or .csv); may be repeated",
    )
    p.add_argument(
        "--solver-null-scheme",
        choices=[
            "iid",
            "clade",
            "fixed_trait_clade",
            "phylo_matched",
            "liability",
            "rank_match",
        ],
        default="iid",
        help="Null scheme for solver-permutation calibration; fixed_trait_clade keeps the phenotype fixed and clade-shuffles OG responses",
    )
    p.add_argument(
        "--solver-null-binning",
        choices=["auto", "global", "matched", "hybrid"],
        default="auto",
        help=(
            "Pool solver nulls globally, by representative OG bins, or hybrid "
            "(matched presence/absence, global copy-number); auto uses hybrid "
            "for fixed_trait_clade, matched for phylo_matched, and global otherwise"
        ),
    )
    p.add_argument(
        "--solver-null-min-pool",
        type=int,
        default=10,
        help="Minimum pooled null z count required before fitting isotonic in solver-permutation mode",
    )
    p.add_argument(
        "--solver-presence-bins",
        type=int,
        default=20,
        help="Prevalence bins for matched presence/absence calibration",
    )
    p.add_argument(
        "--solver-copy-bins",
        type=int,
        default=3,
        help="Mean-count and zero-fraction bins per axis for matched copy-number calibration",
    )
    p.add_argument(
        "--solver-reps-per-bin",
        type=int,
        default=3,
        help="Maximum representative orthogroups per non-empty calibration bin",
    )
    p.add_argument(
        "--solver-representative-min-raw-p",
        type=float,
        default=0.0,
        help="For matched solver nulls, prefer representative OGs with raw p at or above this threshold within each bin; fallback uses highest raw p available",
    )
    p.add_argument(
        "--add-pval-fields",
        action="store_true",
        help=(
            "Append pragmatic v1 score, Firth-status, tail, and ranking fields. "
            "Fit shards also include score null statistics for later empirical score calibration."
        ),
    )
    p.add_argument(
        "--pval-adds-batch-size",
        type=int,
        default=20000,
        help="Feature rows per batch when adding observed score-test fields",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--gene-tree-glob",
        help="Glob for *_tree.txt files used to rebuild predictors for solver-permutation calibration",
    )
    group.add_argument(
        "--gene-tree-list",
        help="Text file listing gene tree paths for solver-permutation calibration",
    )
    group.add_argument(
        "--count-matrix",
        help="Gene-family-by-species count matrix for solver-permutation calibration",
    )
    group.add_argument(
        "--feature-matrix",
        help="Normalized feature-by-species matrix for solver-permutation calibration",
    )
    p.add_argument(
        "--count-matrix-sep", default=None, help="Field separator for --count-matrix"
    )
    p.add_argument(
        "--feature-matrix-sep",
        default="\t",
        help="Field separator for --feature-matrix",
    )
    p.add_argument(
        "--feature-metadata",
        default=None,
        help="Optional feature metadata TSV for --feature-matrix",
    )
    p.add_argument(
        "--feature-matrix-read-chunksize",
        type=int,
        default=20000,
        help="Rows per pandas chunk when streaming --feature-matrix predictors",
    )
    p.add_argument(
        "--matrix-cache",
        default=None,
        help="Optional Parquet matrix cache directory for solver-permutation predictors",
    )
    p.add_argument(
        "--matrix-read-batch-size",
        type=int,
        default=20000,
        help="Rows per batch when streaming text matrices or reading matrix caches",
    )
    p.add_argument(
        "--matrix-cache-layout",
        choices=["dense", "sparse"],
        default="dense",
        help="Matrix cache layout expected when a cache is built by an upstream step",
    )
    p.add_argument(
        "--ridge-lambda",
        type=float,
        default=0.25,
        help="Solver ridge penalty for solver-permutation calibration",
    )
    p.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
        help=(
            "Solver backend for solver-permutation calibration. "
            "reverse_score/pc_score calibrate the fast trait-as-response score screen."
        ),
    )
    p.add_argument(
        "--max-pql-dim",
        type=int,
        default=512,
        help="Maximum dense PQL parameter dimension before auto uses scalable PC/ridge",
    )
    p.add_argument("--pql-iterations", type=int, default=3)
    p.add_argument("--solver-maxiter", type=int, default=1000)
    p.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
        help="When to run Bernoulli Firth refits for exact PQL calibration fits",
    )
    p.add_argument("--firth-max-iter", type=int, default=25)
    p.add_argument("--firth-tol", type=float, default=1e-5)
    p.add_argument(
        "--rho-blend",
        type=float,
        default=0.0,
        help="Solver rho_blend for solver-permutation calibration",
    )
    p.add_argument(
        "--auto-rho",
        action="store_true",
        help="Auto-tune rho_blend to achieve target n_eff; reads from --solver-meta if available, otherwise computes from prep phylo_cov",
    )
    p.add_argument(
        "--solver-meta",
        default="solver_meta.json",
        help="Path to solver_meta.json written by run_ridge_solver.py (used by --auto-rho to match rho)",
    )
    p.add_argument(
        "--neff-threshold",
        type=float,
        default=15.0,
        help="Solver n_eff threshold for solver-permutation calibration",
    )
    p.add_argument(
        "--pad-length",
        type=int,
        default=0,
        help="Optional pad length for solver-permutation calibration",
    )
    p.add_argument(
        "--bridge-scale",
        type=float,
        default=5.0,
        help="Bridge-weight scale for solver-permutation calibration",
    )
    p.add_argument(
        "--bridge-r2-disable",
        type=float,
        default=0.95,
        help="Bridge-weight disable threshold for solver-permutation calibration",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-prefix", default="calibrated")
    return p


if __name__ == "__main__":
    import os
    import jax

    _jax_cache = os.path.expanduser("~/.jax_cache")
    os.makedirs(_jax_cache, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", _jax_cache)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)
    main(build_parser().parse_args())
