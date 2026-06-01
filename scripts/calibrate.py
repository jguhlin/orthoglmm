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
import warnings
from pathlib import Path

import dendropy
import numpy as np
import pandas as pd
import jax

from orthoglmm.statistics import (
    CHI2_MEDIAN_1DF as _CHI2_MEDIAN_1DF,
    bh_fdr as _bh_fdr,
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
from orthoglmm.feature_matrix import (
    is_presence_mode,
    load_feature_bundle,
    mode_specs_for_feature,
)
from orthoglmm.predictors import generate_predictors_from_tree
from orthoglmm.provenance import hash_jsonable, write_provenance
from orthoglmm.solver_robust import solve_glmm_robust
from orthoglmm.solver_utils import assemble_design_matrix, find_optimal_rho


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    return _bh_fdr(pvals)


def rank_top_candidates(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Rank calibrated hits with deterministic tie-breaking at empirical floors."""
    ranked = df.copy()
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


def _use_pc_fallback(prep: dict, neff_threshold: float) -> bool:
    pcs = prep.get("pc_covariates", None)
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
                "edges": np.linspace(
                    0.0, 1.0, max(1, int(presence_bins)) + 1
                ).tolist(),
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
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Cache null-phenotype design matrices and bridge weights.

    Solver-permutation calibration reuses each null phenotype across many
    representative orthogroups. The phenotype-derived design and bridge weights
    are identical across those solves, so caching removes repeated matrix
    assembly and phylogenetic bridge-weight inversion without changing model
    inputs.
    """

    phenotype_arr = np.asarray(phenotype, dtype=np.float64).reshape(-1)
    use_pc = _use_pc_fallback(prep, neff_threshold)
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
    if not use_pc:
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
) -> dict:
    x_pheno, covs, weights = _cached_solver_design(
        prep=prep,
        phenotype=phenotype,
        neff_threshold=neff_threshold,
        bridge_scale=bridge_scale,
        bridge_r2_disable=bridge_r2_disable,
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
    )


def _load_predictor_map(
    args: argparse.Namespace, species_list: list[str]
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
        "solver_presence_bins": args.solver_presence_bins,
        "solver_copy_bins": args.solver_copy_bins,
        "solver_reps_per_bin": args.solver_reps_per_bin,
        "solver_representative_min_raw_p": args.solver_representative_min_raw_p,
        "clade_blocks": _clade_blocks_payload(clade_blocks),
        "clade_blocks_target": args.clade_blocks,
        "seed": args.seed,
        "rho_blend": args.rho_blend,
        "ridge_lambda": args.ridge_lambda,
        "neff_threshold": args.neff_threshold,
        "pad_length": state["pad_length"],
        "bridge_scale": args.bridge_scale,
        "bridge_r2_disable": args.bridge_r2_disable,
        "selected_ogs": state.get("selected_ogs"),
        "selected_by_mode": state.get("selected_by_mode"),
        "selected_predictor_fingerprint": _selected_predictor_fingerprint(
            predictor_map, selected_for_hash
        ),
    }


def _solver_apply_expected_hashes(args: argparse.Namespace, state: dict) -> set[str]:
    """Return acceptable null-shard hashes for solver-null apply mode.

    Hybrid calibration reuses the same representative-bin fit tasks as matched
    calibration; only copy-number application pools those bins globally. Accept
    legacy matched shards so users can re-apply hybrid calibration without
    refitting already-compatible null z-scores.
    """

    hashes = {str(state["settings_hash"])}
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
    hashes.add(str(hash_jsonable(matched_payload)))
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
        raw_stats = uniform_ks(sub["p_value_raw"])
        cal_stats = uniform_ks(sub["p_value_calibrated"])
        if "z_score" in sub.columns:
            lambda90_raw = lambda_gc_tail90_from_chi2(
                sub["z_score"].to_numpy(dtype=float) ** 2
            )
        else:
            lambda90_raw = lambda_gc_tail90_from_p(sub["p_value_raw"])
        lambda90_cal = lambda_gc_tail90_from_p(sub["p_value_calibrated"])

        ks_raw_map[mode_name] = raw_stats
        ks_cal_map[mode_name] = cal_stats
        lambda90_raw_map[mode_name] = lambda90_raw
        lambda90_cal_map[mode_name] = lambda90_cal

        payload = mode_payload.get(mode_name)
        if payload is not None:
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


def _calibration_output_paths(out_prefix: str) -> dict[str, Path | str]:
    """Return standard calibration artifact paths for an output prefix."""

    return {
        "genome_wide": Path(out_prefix + "_genome_wide_stats.csv"),
        "top_candidates": Path(out_prefix + "_top_candidates.csv"),
        "calibrator": Path(out_prefix + "_calibrator.json"),
        "null_archive": out_prefix + "_null_z.npy",
        "provenance": out_prefix + "_provenance.json",
    }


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
    top.to_csv(paths["top_candidates"], index=False)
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
        paths["top_candidates"],
        paths["calibrator"],
        paths["null_archive"],
    ]


def _solver_fit_provenance_outputs(out_null: Path) -> list[Path | str]:
    """Return solver-null fit artifacts that should be recorded in provenance."""
    return [out_null, str(out_null) + ".json"]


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
    df["fdr"] = bh_fdr(df["p_val_calibrated"].to_numpy())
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
    predictor_map = _load_predictor_map(args, species_list)
    candidate_ids = set(df["orthogroup_id"].astype(str))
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

    null_phenotypes = None
    null_response_permutation_indices = None
    if include_nulls:
        rng = np.random.default_rng(args.seed)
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

    if resolved_binning == "global":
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
        state["mode_meta"] = mode_meta
        state["bin_payload"] = bin_payload
        state["selected_by_mode"] = selected_by_mode
    else:
        raise ValueError(f"Unsupported solver null binning mode: {resolved_binning}")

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
                    yield {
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
                    yield {
                        "mode": mode_name,
                        "bin_id": str(bin_id),
                        "og_id": og_id,
                        "perm_index": perm_index,
                        "response": response,
                        "family": family,
                        "null_pheno": null_pheno,
                    }


def _solver_null_tasks(state: dict) -> list[dict[str, object]]:
    return list(_iter_solver_null_tasks(state))


def _solver_null_task_count(state: dict) -> int:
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
                    _mode_responses_for_predictor(
                        og_id, predictor, state.get("args")
                    )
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
    "settings_hash",
]


def _solver_null_output_path(args: argparse.Namespace, chunk_index: int) -> Path:
    return Path(
        args.solver_null_output or f"{args.out_prefix}_null_chunk{chunk_index}.parquet"
    )


def _write_solver_null_rows(rows: list[dict], output: Path) -> pd.DataFrame:
    output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows, columns=_SOLVER_NULL_COLUMNS)
    if output.suffix.lower() == ".csv":
        out_df.to_csv(output, index=False)
    else:
        out_df.to_parquet(output, index=False)
    return out_df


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
) -> dict[str, object]:
    return {
        "settings_hash": state["settings_hash"],
        "settings": state["settings_payload"],
        "task_count_total": total_task_count,
        "task_count_chunk": selected_task_count,
        "finite_z": finite_z,
        "finite_by_mode": dict(finite_by_mode),
        "nonfinite_by_mode": dict(nonfinite_by_mode),
        "error_by_mode": dict(error_by_mode),
        "selected_by_mode": dict(selected_by_mode),
        "selected_by_bin": dict(selected_by_bin),
    }


def _write_solver_null_fit_metadata(output: Path, metadata: dict[str, object]) -> Path:
    meta_path = output.with_suffix(output.suffix + ".json")
    meta_path.write_text(json.dumps(metadata, indent=2))
    return meta_path


def _write_solver_null_fit(
    df: pd.DataFrame, prep: dict, args: argparse.Namespace
) -> Path:
    state = _solver_state(df, prep, args, include_nulls=True)
    total_task_count = _solver_null_task_count(state)
    n_chunks = max(1, int(args.solver_null_n_chunks))
    chunk_index = int(args.solver_null_chunk_index)
    _validate_solver_null_chunk(chunk_index, n_chunks)
    output = _solver_null_output_path(args, chunk_index)
    rows = []
    import time as _time
    import queue as _queue
    import threading as _threading

    t0 = _time.time()
    selected_task_count = _solver_null_chunk_task_count(
        total_task_count, n_chunks, chunk_index
    )
    finite_by_mode: Counter[str] = Counter()
    nonfinite_by_mode: Counter[str] = Counter()
    error_by_mode: Counter[str] = Counter()
    selected_by_mode: Counter[str] = Counter()
    selected_by_bin: Counter[str] = Counter()

    # Background daemon thread for all progress logging. A WekaFS stall on
    # stdout/file flush will only block the daemon thread; the main solve
    # loop drops messages on a full queue and never touches stdout itself.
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
    done = 0
    for task_index, task in enumerate(_iter_solver_null_tasks(state)):
        if not _task_belongs_to_solver_null_chunk(task_index, n_chunks, chunk_index):
            continue
        done += 1
        mode_key = str(task["mode"])
        bin_key = f"{mode_key}:{task['bin_id']}"
        selected_by_mode[mode_key] += 1
        selected_by_bin[bin_key] += 1
        try:
            z_val = _solve_z_for_fit(
                prep, args, state, task["response"], task["family"], task["null_pheno"]
            )
        except Exception as exc:
            error_by_mode[mode_key] += 1
            z_val = float("nan")
            if error_by_mode[mode_key] <= 3:
                _emit(
                    f"[calibrate] solve warning mode={mode_key} bin={task['bin_id']} "
                    f"og={task['og_id']} perm={task['perm_index']}: {type(exc).__name__}: {exc}"
                )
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
                    "settings_hash": state["settings_hash"],
                }
            )
        else:
            nonfinite_by_mode[mode_key] += 1
        if done % 50 == 0:
            elapsed = _time.time() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (selected_task_count - done) / max(rate, 1e-6)
            _emit(
                f"[calibrate] fit solves {done}/{selected_task_count} "
                f"({elapsed:.0f}s elapsed, {rate:.2f}/s, ETA {eta/60:.1f}min, {_memory_status_mb()})"
            )
    _log_q.put(None)
    _log_thread.join(timeout=10)
    _write_solver_null_rows(rows, output)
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
        ),
    )
    print(f"Wrote {output} ({len(rows)} finite null z rows)")
    return output


def _read_solver_null_shard(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _validate_solver_null_shard(
    shard: pd.DataFrame, path: Path, expected_hash: str | set[str] | list[str]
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
    if hashes and not hashes.issubset(expected_hashes):
        raise ValueError(
            f"Null shard settings hash mismatch for {path}: {hashes} not in {expected_hashes}"
        )


def _load_solver_null_pools(
    paths: list[Path], expected_hash: str | set[str] | list[str]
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
        _validate_solver_null_shard(sub, path, expected_hash)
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
        obs_z = sub["z_score"].to_numpy(dtype=float)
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
            out_df.loc[sub.index, "p_val_calibrated"] = p_cal
            out_df.loc[sub.index, "calibration_bin"] = (
                "global" if resolved_binning == "global" else f"{mode_name}:global"
            )
            out_df.loc[sub.index, "calibration_null_pool_size"] = int(null_pool.size)
            payload["mode_null_binning"] = "global"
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
            sub,
            mode_name=mode_name,
            mode_meta=mode_meta,
            bin_pools=bin_pools,
            min_pool=args.solver_null_min_pool,
        )
        out_df.loc[sub.index, "p_val_calibrated"] = p_cal
        out_df.loc[sub.index, "calibration_bin"] = row_bins
        out_df.loc[sub.index, "calibration_null_pool_size"] = row_pool_sizes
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
    predictor_map = _load_predictor_map(args, species_list)
    candidate_ids = set(df["orthogroup_id"].astype(str))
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
        )
        return float(res.get("z_beta", float("nan")))

    if resolved_binning == "global":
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
            obs_z = sub["z_score"].to_numpy(dtype=float)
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
                }
            )
            out_df.loc[sub.index, "p_val_calibrated"] = p_cal
            out_df.loc[sub.index, "calibration_bin"] = "global"
            out_df.loc[sub.index, "calibration_null_pool_size"] = int(null_pool.size)
            lambda_gc_cal = float(lambda_gc_from_p(p_cal, empty=float("nan")))
            payload["lambda_gc"] = lambda_gc
            payload["lambda_gc_raw"] = lambda_gc
            payload["lambda_gc_calibrated"] = lambda_gc_cal
            lambda_cal_map[mode_name] = lambda_gc_cal
            mode_payload[mode_name] = payload
        return out_df, mode_payload, lambda_raw_map, lambda_cal_map, float(lam_hat)

    if resolved_binning not in {"matched", "hybrid"}:
        raise ValueError(f"Unsupported solver null binning mode: {resolved_binning}")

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
        obs_z = sub["z_score"].to_numpy(dtype=float)
        if obs_z.size == 0:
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

        out_df.loc[sub.index, "p_val_calibrated"] = p_cal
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
    df = _ensure_test_mode_column(pd.read_csv(args.genome_wide))
    prep = _load_prep_bundle(args.prep_npz)

    _apply_auto_rho(args, prep)

    if args.calibration_backend == "solver_permutation":
        _validate_solver_permutation_args(args)
        if args.solver_null_task == "fit":
            out_null = _write_solver_null_fit(df, prep, args)
            write_provenance(
                Path(str(out_null) + ".provenance.json"),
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
            bin_pools = _load_solver_null_pools(
                inputs, _solver_apply_expected_hashes(args, state)
            )
            df, mode_payload, lambda_raw_map, lambda_cal_map, lam_hat = (
                _apply_solver_pools_to_df(df, args, state, bin_pools)
            )
        else:
            df, mode_payload, lambda_raw_map, lambda_cal_map, lam_hat = (
                _solver_permutation_calibration(df, prep, args)
            )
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
        "--solver-null-output",
        default=None,
        help="Null z shard output path for --solver-null-task=fit (.parquet or .csv)",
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
        "--ridge-lambda",
        type=float,
        default=0.25,
        help="Solver ridge penalty for solver-permutation calibration",
    )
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
