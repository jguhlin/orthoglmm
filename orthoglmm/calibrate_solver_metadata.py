"""Solver-null metadata, binning, and representative selection helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.feature_matrix import is_presence_mode, mode_specs_for_feature


def presence_bin_id(prevalence: float, n_bins: int) -> str:
    n_bins = max(1, int(n_bins))
    idx = int(np.floor(float(prevalence) * n_bins))
    idx = min(max(idx, 0), n_bins - 1)
    return f"p{idx:02d}"


def quantile_edges(values: list[float], n_bins: int) -> list[float]:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if vals.size == 0:
        return [0.0, 1.0]
    n_bins = max(1, int(n_bins))
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(vals, qs).astype(float)
    return [float(x) for x in edges]


def edge_bin(value: float, edges: list[float]) -> int:
    arr = np.asarray(edges, dtype=float)
    if arr.size <= 2 or not np.isfinite(value) or float(arr[-1]) <= float(arr[0]):
        return 0
    idx = int(np.searchsorted(arr[1:-1], float(value), side="right"))
    return min(max(idx, 0), arr.size - 2)


def feature_metadata_for_args(args: argparse.Namespace) -> dict[str, dict]:
    return getattr(args, "_feature_metadata_by_id", {}) or {}


def mode_responses_for_predictor(
    og_id: str, predictor: object, args: argparse.Namespace | None = None
) -> dict[str, tuple[np.ndarray, str]]:
    if isinstance(predictor, tuple):
        return {
            "presence_absence": (np.asarray(predictor[0], float), "bernoulli"),
            "copy_number": (np.asarray(predictor[1], float), "poisson"),
        }
    metadata = {}
    if args is not None:
        metadata = feature_metadata_for_args(args).get(str(og_id), {})
    feature_type = str(metadata.get("feature_type", "orthogroup"))
    return {
        mode: (np.asarray(response, float), family)
        for mode, response, family in mode_specs_for_feature(
            np.asarray(predictor, float), feature_type
        )
    }


def build_solver_bin_metadata(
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
        for mode_name, (response, _) in mode_responses_for_predictor(
            og_id, predictor, args
        ).items():
            _record_mode_metadata(
                mode_meta,
                count_stats,
                mode_name=mode_name,
                og_id=og_id,
                values=np.asarray(response, dtype=float),
                presence_bins=presence_bins,
            )

    return mode_meta, bin_payload_for_mode_metadata(
        mode_meta, count_stats, presence_bins=presence_bins, copy_bins=copy_bins
    )


def _record_mode_metadata(
    mode_meta: dict[str, dict[str, dict]],
    count_stats: dict[str, dict[str, list[float]]],
    *,
    mode_name: str,
    og_id: str,
    values: np.ndarray,
    presence_bins: int,
) -> None:
    mode_meta.setdefault(mode_name, {})
    if is_presence_mode(mode_name):
        mode_meta[mode_name][og_id] = presence_mode_metadata(values, presence_bins)
    else:
        mode_meta[mode_name][og_id] = count_mode_metadata(values)
        count_stats.setdefault(mode_name, {"means": [], "zeros": []})
        count_stats[mode_name]["means"].append(mode_meta[mode_name][og_id]["mean_count"])
        count_stats[mode_name]["zeros"].append(
            mode_meta[mode_name][og_id]["zero_fraction"]
        )


def presence_mode_metadata(values: np.ndarray, presence_bins: int) -> dict[str, object]:
    n = max(int(values.size), 1)
    n_present = int(np.sum(values > 0))
    prevalence = float(n_present / n)
    return {
        "bin": presence_bin_id(prevalence, presence_bins),
        "prevalence": prevalence,
        "n_present": n_present,
        "valid_representative": bool(0 < n_present < n),
    }


def count_mode_metadata(values: np.ndarray) -> dict[str, object]:
    mean_count = float(np.nanmean(values)) if values.size else float("nan")
    zero_fraction = float(np.mean(values <= 0)) if values.size else float("nan")
    return {
        "mean_count": mean_count,
        "zero_fraction": zero_fraction,
        "valid_representative": bool(np.isfinite(mean_count) and np.nanvar(values) > 0),
    }


def bin_payload_for_mode_metadata(
    mode_meta: dict[str, dict[str, dict]],
    count_stats: dict[str, dict[str, list[float]]],
    *,
    presence_bins: int,
    copy_bins: int,
) -> dict[str, object]:
    bin_payload: dict[str, object] = {}
    for mode_name, entries in mode_meta.items():
        if is_presence_mode(mode_name):
            bin_payload[mode_name] = presence_bin_payload(presence_bins)
            continue
        bin_payload[mode_name] = _assign_count_bins(
            entries,
            count_stats.get(mode_name, {"means": [], "zeros": []}),
            copy_bins=copy_bins,
        )
    return bin_payload


def presence_bin_payload(presence_bins: int) -> dict[str, object]:
    n_bins = max(1, int(presence_bins))
    return {
        "type": "fixed_prevalence",
        "n_bins": n_bins,
        "edges": np.linspace(0.0, 1.0, n_bins + 1).tolist(),
    }


def _assign_count_bins(
    entries: dict[str, dict], stats: dict[str, list[float]], *, copy_bins: int
) -> dict[str, object]:
    mean_edges = quantile_edges(stats["means"], copy_bins)
    zero_edges = quantile_edges(stats["zeros"], copy_bins)
    for meta in entries.values():
        mean_bin = edge_bin(float(meta["mean_count"]), mean_edges)
        zero_bin = edge_bin(float(meta["zero_fraction"]), zero_edges)
        meta["bin"] = f"m{mean_bin:02d}_z{zero_bin:02d}"
    return {
        "type": "quantile_mean_count_x_zero_fraction",
        "n_bins": max(1, int(copy_bins)),
        "mean_count_edges": mean_edges,
        "zero_fraction_edges": zero_edges,
    }


def load_optional_solver_metadata(path: str | Path | None) -> dict | None:
    if not path:
        return None
    try:
        with Path(path).open(encoding="utf-8") as stream:
            metadata = json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read solver metadata {path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"Solver metadata {path} must contain a JSON object")
    return metadata


def feature_matrix_paths_for_args(
    args: argparse.Namespace,
) -> tuple[str | None, str | None]:
    feature_matrix = getattr(args, "feature_matrix", None)
    feature_metadata = getattr(args, "feature_metadata", None)
    meta = load_optional_solver_metadata(getattr(args, "solver_meta", None))
    if meta is not None:
        feature_matrix = feature_matrix or meta.get("feature_matrix")
        feature_metadata = feature_metadata or meta.get("feature_metadata")
    return feature_matrix, feature_metadata


def select_solver_null_orthogroups_from_meta(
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

    bins = _stratified_global_meta_bins(meta)
    selected = _quota_sample_bins(bins, n_select=n_select, seed=seed)
    return sorted(set(selected))


def select_solver_null_orthogroups(
    predictor_map: dict[str, object],
    candidate_ids: set[str],
    n_select: int,
    seed: int,
    *,
    mode_responses_for_predictor_fn=mode_responses_for_predictor,
) -> list[str]:
    meta = solver_null_orthogroup_meta(
        predictor_map,
        candidate_ids,
        mode_responses_for_predictor_fn=mode_responses_for_predictor_fn,
    )
    return select_solver_null_orthogroups_from_meta(meta, n_select, seed)


def solver_null_orthogroup_meta(
    predictor_map: dict[str, object],
    candidate_ids: set[str],
    *,
    mode_responses_for_predictor_fn=mode_responses_for_predictor,
) -> list[dict[str, object]]:
    meta = []
    for og_id, predictor in predictor_map.items():
        if og_id not in candidate_ids:
            continue
        responses = mode_responses_for_predictor_fn(og_id, predictor)
        first_response = next(iter(responses.values()))[0]
        n_present = int(np.sum(np.asarray(first_response) > 0))
        if n_present <= 0:
            continue
        prevalence = float(np.mean(np.asarray(first_response) > 0))
        meta.append({"og_id": og_id, "n_present": n_present, "prevalence": prevalence})
    return meta


def _stratified_global_meta_bins(
    meta: list[dict[str, object]],
) -> dict[tuple[int, int], list[str]]:
    p_vals = np.array([float(m["prevalence"]) for m in meta], dtype=float)
    n_vals = np.array([float(m["n_present"]) for m in meta], dtype=float)
    p_edges = np.quantile(p_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    n_edges = np.quantile(n_vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    bins: dict[tuple[int, int], list[str]] = {}
    for item in meta:
        key = (
            _small_edge_bin(float(item["prevalence"]), p_edges),
            _small_edge_bin(float(item["n_present"]), n_edges),
        )
        bins.setdefault(key, []).append(str(item["og_id"]))
    return bins


def _small_edge_bin(value: float, edges: np.ndarray) -> int:
    for i in range(len(edges) - 1):
        if value <= edges[i + 1] or i == len(edges) - 2:
            return i
    return len(edges) - 2


def _quota_sample_bins(
    bins: dict[tuple[int, int], list[str]], *, n_select: int, seed: int
) -> list[str]:
    rng = np.random.default_rng(seed)
    non_empty = [k for k, v in bins.items() if v]
    base = n_select // len(non_empty)
    rem = n_select % len(non_empty)
    selected: list[str] = []
    for idx, key in enumerate(sorted(non_empty)):
        pool = bins[key][:]
        rng.shuffle(pool)
        quota = base + (1 if idx < rem else 0)
        selected.extend(pool[: min(len(pool), quota)])
    return selected


def attach_solver_raw_p_metadata(
    mode_meta: dict[str, dict[str, dict]],
    df: pd.DataFrame,
) -> None:
    p_col = _first_raw_p_column(df)
    if p_col is None or "orthogroup_id" not in df.columns:
        return

    tmp = df.copy()
    tmp["_solver_mode"] = tmp.get(
        "test_mode", pd.Series("presence_absence", index=tmp.index)
    ).map(_canonical_mode_name)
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


def _first_raw_p_column(df: pd.DataFrame) -> str | None:
    for candidate in ("p_value_raw", "wald_p", "p_value", "p_val"):
        if candidate in df.columns:
            return candidate
    return None


def _canonical_mode_name(value: object) -> str:
    mode_alias = {
        "presence": "presence_absence",
        "presence_absence": "presence_absence",
        "copy": "copy_number",
        "copynumber": "copy_number",
        "copy_number": "copy_number",
    }
    return mode_alias.get(str(value), str(value))


def select_representatives_by_bin(
    mode_meta: dict[str, dict],
    *,
    n_select: int,
    reps_per_bin: int,
    seed: int,
    min_raw_p: float = 0.0,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    pools = _representative_pools(mode_meta, threshold=max(0.0, float(min_raw_p)), rng=rng)
    reps_per_bin = max(1, int(reps_per_bin))
    cap = (
        int(n_select)
        if int(n_select) > 0
        else sum(min(len(v), reps_per_bin) for v in pools.values())
    )
    return _round_robin_take(pools, cap=cap, reps_per_bin=reps_per_bin)


def _representative_pools(
    mode_meta: dict[str, dict], *, threshold: float, rng: np.random.Generator
) -> dict[str, list[str]]:
    if threshold <= 0.0:
        return _shuffled_valid_representative_pools(mode_meta, rng)
    return _neutral_first_representative_pools(mode_meta, threshold=threshold, rng=rng)


def _shuffled_valid_representative_pools(
    mode_meta: dict[str, dict], rng: np.random.Generator
) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = {}
    for og_id, meta in mode_meta.items():
        if meta.get("valid_representative", False):
            pools.setdefault(str(meta["bin"]), []).append(str(og_id))
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def _neutral_first_representative_pools(
    mode_meta: dict[str, dict], *, threshold: float, rng: np.random.Generator
) -> dict[str, list[str]]:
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
    return _merge_neutral_and_fallback_pools(neutral, fallback, rng)


def _merge_neutral_and_fallback_pools(
    neutral: dict[str, list[str]],
    fallback: dict[str, list[tuple[float, str]]],
    rng: np.random.Generator,
) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = {}
    for bin_id in sorted(set(neutral) | set(fallback)):
        pool = neutral.get(bin_id, [])[:]
        rng.shuffle(pool)
        fallback_pool = [
            og_id for _, og_id in sorted(fallback.get(bin_id, []), reverse=True)
        ]
        pools[bin_id] = pool + [og_id for og_id in fallback_pool if og_id not in set(pool)]
    return pools


def _round_robin_take(
    pools: dict[str, list[str]], *, cap: int, reps_per_bin: int
) -> dict[str, list[str]]:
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
