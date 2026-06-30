"""Predictor loading and streaming helpers for calibration workflows."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import warnings

import dendropy
import numpy as np

from orthoglmm.calibrate_solver_metadata import (
    bin_payload_for_mode_metadata,
    build_solver_bin_metadata,
    feature_matrix_paths_for_args,
    presence_mode_metadata,
)
from orthoglmm.feature_matrix import (
    is_presence_mode,
    iter_feature_matrix_rows,
    load_feature_bundle,
    mode_specs_for_feature,
)
from orthoglmm.matrix_store import MatrixStore
from orthoglmm.pipeline_io import load_count_matrix, matrix_to_predictors
from orthoglmm.predictors import generate_predictors_from_tree


def stream_feature_solver_metadata(
    args: argparse.Namespace,
    species_list: list[str],
    candidate_ids: set[str],
    *,
    presence_bins: int,
    copy_bins: int,
) -> tuple[dict[str, dict[str, dict]], dict[str, object], list[dict[str, object]]]:
    """Summarize feature predictors for null representative selection."""

    feature_matrix, feature_metadata = feature_matrix_paths_for_args(args)
    if not feature_matrix:
        raise ValueError("No feature matrix is available for streaming metadata")

    mode_meta: dict[str, dict[str, dict]] = {}
    count_stats: dict[str, dict[str, list[float]]] = {}
    global_meta: list[dict[str, object]] = []
    seen_global: set[str] = set()
    metadata_by_id: dict[str, dict] = {}

    for feature in _iter_feature_rows(args, species_list, candidate_ids):
        feature_id = getattr(feature, "feature_id", None)
        if feature_id is None:
            feature_id = feature.row_id
        og_id = str(feature_id)
        metadata = feature.metadata
        counts = np.asarray(feature.counts, float)
        metadata_by_id[og_id] = metadata
        _record_feature_mode_metadata(
            mode_meta=mode_meta,
            count_stats=count_stats,
            global_meta=global_meta,
            seen_global=seen_global,
            og_id=og_id,
            counts=counts,
            feature_type=str(metadata.get("feature_type", "orthogroup")),
            presence_bins=presence_bins,
        )

    args._feature_metadata_by_id = metadata_by_id
    bin_payload = bin_payload_for_mode_metadata(
        mode_meta, count_stats, presence_bins=presence_bins, copy_bins=copy_bins
    )
    return mode_meta, bin_payload, global_meta


def _iter_feature_rows(
    args: argparse.Namespace, species_list: list[str], candidate_ids: set[str]
):
    feature_matrix, feature_metadata = feature_matrix_paths_for_args(args)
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
        yield from store.iter_rows(row_ids=candidate_ids)
        return

    yield from iter_feature_matrix_rows(
        feature_matrix,
        species_list,
        metadata_path=feature_metadata,
        sep=getattr(args, "feature_matrix_sep", "\t"),
        chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
        feature_ids=candidate_ids,
    )


def _record_feature_mode_metadata(
    *,
    mode_meta: dict[str, dict[str, dict]],
    count_stats: dict[str, dict[str, list[float]]],
    global_meta: list[dict[str, object]],
    seen_global: set[str],
    og_id: str,
    counts: np.ndarray,
    feature_type: str,
    presence_bins: int,
) -> None:
    for mode_name, response, _family in mode_specs_for_feature(counts, feature_type):
        values = np.asarray(response, dtype=float)
        _record_global_meta_once(
            global_meta=global_meta,
            seen_global=seen_global,
            og_id=og_id,
            values=values,
        )
        mode_meta.setdefault(mode_name, {})
        if is_presence_mode(mode_name):
            mode_meta[mode_name][og_id] = presence_mode_metadata(
                values, presence_bins
            )
        else:
            _record_count_mode_metadata(
                mode_meta=mode_meta,
                count_stats=count_stats,
                mode_name=mode_name,
                og_id=og_id,
                values=values,
            )


def _record_global_meta_once(
    *,
    global_meta: list[dict[str, object]],
    seen_global: set[str],
    og_id: str,
    values: np.ndarray,
) -> None:
    if og_id in seen_global:
        return
    n = max(int(values.size), 1)
    n_present = int(np.sum(values > 0))
    if n_present > 0:
        global_meta.append(
            {
                "og_id": og_id,
                "n_present": n_present,
                "prevalence": float(n_present / n),
            }
        )
    seen_global.add(og_id)


def _record_count_mode_metadata(
    *,
    mode_meta: dict[str, dict[str, dict]],
    count_stats: dict[str, dict[str, list[float]]],
    mode_name: str,
    og_id: str,
    values: np.ndarray,
) -> None:
    mean_count = float(np.nanmean(values)) if values.size else float("nan")
    zero_fraction = float(np.mean(values <= 0)) if values.size else float("nan")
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


def stream_count_solver_metadata(
    args: argparse.Namespace,
    species_list: list[str],
    candidate_ids: set[str],
    *,
    presence_bins: int,
    copy_bins: int,
) -> tuple[dict[str, dict[str, dict]], dict[str, object], list[dict[str, object]]]:
    """Summarize count-matrix predictors without materializing the matrix."""

    predictor_map: dict[str, object] = {}
    for row in _iter_count_rows(args, species_list, candidate_ids):
        predictor_map[str(row.row_id)] = tuple(
            np.asarray(x, float) for x in matrix_to_predictors(row.counts)
        )
    return build_solver_bin_metadata(
        predictor_map,
        candidate_ids,
        presence_bins=presence_bins,
        copy_bins=copy_bins,
        args=args,
    ) + (global_meta_for_predictor_map(predictor_map),)


def global_meta_for_predictor_map(predictor_map: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "og_id": og_id,
            "n_present": int(np.sum(pred[0] > 0)),
            "prevalence": float(np.mean(pred[0] > 0)),
        }
        for og_id, pred in predictor_map.items()
        if int(np.sum(pred[0] > 0)) > 0
    ]


def _iter_count_rows(
    args: argparse.Namespace, species_list: list[str], row_ids: set[str]
):
    store = MatrixStore(
        matrix_path=getattr(args, "count_matrix", None),
        cache_path=getattr(args, "matrix_cache", None),
        species_list=species_list,
        sep=getattr(args, "count_matrix_sep", None),
        chunksize=getattr(args, "matrix_read_batch_size", 20000),
        default_feature_type="orthogroup",
    )
    yield from store.iter_rows(row_ids=row_ids)


def load_predictor_map(
    args: argparse.Namespace,
    species_list: list[str],
    feature_id_subset: set[str] | list[str] | None = None,
) -> dict[str, object]:
    predictors: dict[str, object] = {}
    feature_matrix, feature_metadata = feature_matrix_paths_for_args(args)
    if feature_matrix:
        return _load_feature_predictor_map(
            args=args,
            species_list=species_list,
            feature_matrix=feature_matrix,
            feature_metadata=feature_metadata,
            feature_id_subset=feature_id_subset,
        )
    if getattr(args, "count_matrix", None):
        return _load_count_predictor_map(
            args=args,
            species_list=species_list,
            feature_id_subset=feature_id_subset,
        )
    return _load_gene_tree_predictor_map(args, species_list, predictors)


def _load_feature_predictor_map(
    *,
    args: argparse.Namespace,
    species_list: list[str],
    feature_matrix: str,
    feature_metadata: str | None,
    feature_id_subset: set[str] | list[str] | None,
) -> dict[str, object]:
    requested = (
        None if feature_id_subset is None else {str(x) for x in feature_id_subset}
    )
    if getattr(args, "matrix_cache", None):
        return _load_feature_cache_predictor_map(
            args=args,
            species_list=species_list,
            feature_metadata=feature_metadata,
            requested=requested,
        )
    if requested is not None:
        return _load_feature_subset_predictor_map(
            args=args,
            species_list=species_list,
            feature_matrix=feature_matrix,
            feature_metadata=feature_metadata,
            requested=requested,
        )
    feature_ids, counts, metadata = load_feature_bundle(
        feature_matrix,
        species_list,
        metadata_path=feature_metadata,
        sep=getattr(args, "feature_matrix_sep", "\t"),
    )
    args._feature_metadata_by_id = metadata
    return {
        str(feature_id): np.asarray(row, float)
        for feature_id, row in zip(feature_ids, counts)
    }


def _load_feature_cache_predictor_map(
    *,
    args: argparse.Namespace,
    species_list: list[str],
    feature_metadata: str | None,
    requested: set[str] | None,
) -> dict[str, object]:
    store = MatrixStore(
        matrix_path=None,
        cache_path=getattr(args, "matrix_cache", None),
        species_list=species_list,
        metadata_path=feature_metadata,
        sep=getattr(args, "feature_matrix_sep", "\t"),
        chunksize=getattr(args, "matrix_read_batch_size", 20000),
        default_feature_type=getattr(args, "feature_type", "orthogroup"),
    )
    predictors: dict[str, object] = {}
    metadata = {}
    for row in store.iter_rows(row_ids=requested):
        predictors[str(row.row_id)] = np.asarray(row.counts, float)
        metadata[str(row.row_id)] = row.metadata
    args._feature_metadata_by_id = metadata
    return predictors


def _load_feature_subset_predictor_map(
    *,
    args: argparse.Namespace,
    species_list: list[str],
    feature_matrix: str,
    feature_metadata: str | None,
    requested: set[str],
) -> dict[str, object]:
    predictors: dict[str, object] = {}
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


def _load_count_predictor_map(
    *,
    args: argparse.Namespace,
    species_list: list[str],
    feature_id_subset: set[str] | list[str] | None,
) -> dict[str, object]:
    requested = (
        None if feature_id_subset is None else {str(x) for x in feature_id_subset}
    )
    if requested is not None or getattr(args, "matrix_cache", None):
        predictors: dict[str, object] = {}
        store = MatrixStore(
            matrix_path=(
                args.count_matrix if not getattr(args, "matrix_cache", None) else None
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
    return {
        str(fam_id): tuple(np.asarray(x, float) for x in matrix_to_predictors(row))
        for fam_id, row in zip(family_ids, counts)
    }


def _load_gene_tree_predictor_map(
    args: argparse.Namespace, species_list: list[str], predictors: dict[str, object]
) -> dict[str, object]:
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


def iter_predictor_batches(
    args: argparse.Namespace,
    species_list: list[str],
    feature_ids: set[str],
    *,
    batch_size: int,
):
    """Yield predictor batches without forcing large matrices fully into memory."""

    feature_matrix, feature_metadata = feature_matrix_paths_for_args(args)
    requested = {str(x) for x in feature_ids}
    batch: list[tuple[str, object]] = []

    if feature_matrix:
        yield from _iter_feature_predictor_batches(
            args=args,
            species_list=species_list,
            feature_matrix=feature_matrix,
            feature_metadata=feature_metadata,
            requested=requested,
            batch=batch,
            batch_size=batch_size,
        )
    elif getattr(args, "count_matrix", None) or getattr(args, "matrix_cache", None):
        yield from _iter_count_predictor_batches(
            args=args,
            species_list=species_list,
            requested=requested,
            batch=batch,
            batch_size=batch_size,
        )
    else:
        predictor_map = load_predictor_map(args, species_list, requested)
        for item in predictor_map.items():
            emitted = _emit_batch_item(batch, item, batch_size=batch_size)
            if emitted is not None:
                yield emitted
    if batch:
        yield batch


def _emit_batch_item(
    batch: list[tuple[str, object]], item: tuple[str, object], *, batch_size: int
) -> list[tuple[str, object]] | None:
    batch.append(item)
    if len(batch) >= max(1, int(batch_size)):
        out = batch[:]
        batch.clear()
        return out
    return None


def _iter_feature_predictor_batches(
    *,
    args: argparse.Namespace,
    species_list: list[str],
    feature_matrix: str,
    feature_metadata: str | None,
    requested: set[str],
    batch: list[tuple[str, object]],
    batch_size: int,
):
    metadata = {}
    if getattr(args, "matrix_cache", None):
        rows = _feature_cache_rows(args, species_list, feature_metadata, requested)
    else:
        rows = iter_feature_matrix_rows(
            feature_matrix,
            species_list,
            metadata_path=feature_metadata,
            sep=getattr(args, "feature_matrix_sep", "\t"),
            chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
            feature_ids=requested,
        )
    for feature in rows:
        row_id = str(
            feature.feature_id if hasattr(feature, "feature_id") else feature.row_id
        )
        metadata[row_id] = feature.metadata
        emitted = _emit_batch_item(
            batch, (row_id, np.asarray(feature.counts, float)), batch_size=batch_size
        )
        if emitted is not None:
            args._feature_metadata_by_id = metadata
            yield emitted
    args._feature_metadata_by_id = metadata


def _feature_cache_rows(
    args: argparse.Namespace,
    species_list: list[str],
    feature_metadata: str | None,
    requested: set[str],
):
    store = MatrixStore(
        matrix_path=None,
        cache_path=getattr(args, "matrix_cache", None),
        species_list=species_list,
        metadata_path=feature_metadata,
        sep=getattr(args, "feature_matrix_sep", "\t"),
        chunksize=getattr(args, "matrix_read_batch_size", 20000),
        default_feature_type=getattr(args, "feature_type", "orthogroup"),
    )
    yield from store.iter_rows(row_ids=requested)


def _iter_count_predictor_batches(
    *,
    args: argparse.Namespace,
    species_list: list[str],
    requested: set[str],
    batch: list[tuple[str, object]],
    batch_size: int,
):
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
        emitted = _emit_batch_item(
            batch,
            (
                str(row.row_id),
                tuple(np.asarray(x, float) for x in matrix_to_predictors(row.counts)),
            ),
            batch_size=batch_size,
        )
        if emitted is not None:
            yield emitted
