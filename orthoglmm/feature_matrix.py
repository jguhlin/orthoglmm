"""Normalized feature matrices for OG, HOG, duplication, and xenolog scans."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from orthoglmm.pipeline_io import align_count_matrix_dataframe, matrix_to_predictors


STANDARD_FEATURE_TYPES = {"orthogroup", "hog"}
DUPLICATION_FEATURE_TYPES = {"duplication_event", "duplication_orthogroup"}
XENOLOG_FEATURE_TYPES = {"xenolog_orthogroup"}
META_FAMILY_PRESENCE_TYPES = {"meta_family_presence"}
META_FAMILY_COUNT_TYPES = {"meta_family_copy_burden", "meta_family_diversity"}


@dataclass(frozen=True)
class FeatureMatrixBundle:
    """A species-aligned feature matrix plus row metadata."""

    counts: pd.DataFrame
    metadata: pd.DataFrame
    species_list: list[str]


@dataclass(frozen=True)
class FeatureMatrixRow:
    """One species-aligned feature matrix row plus normalized metadata."""

    feature_id: str
    counts: np.ndarray
    metadata: dict
    row_index: int


def _normalise_feature_metadata(
    feature_ids: Iterable[str], metadata: pd.DataFrame | None = None
) -> pd.DataFrame:
    ids = [str(x) for x in feature_ids]
    if metadata is None or metadata.empty:
        meta = pd.DataFrame({"feature_id": ids})
    else:
        meta = metadata.copy()
        if "feature_id" not in meta.columns:
            first = meta.columns[0]
            meta = meta.rename(columns={first: "feature_id"})
        meta["feature_id"] = meta["feature_id"].astype(str)

    meta = meta.drop_duplicates("feature_id", keep="first")
    meta = pd.DataFrame({"feature_id": ids}).merge(meta, on="feature_id", how="left")
    if "feature_type" not in meta.columns:
        meta["feature_type"] = "orthogroup"
    meta["feature_type"] = meta["feature_type"].fillna("orthogroup").astype(str)
    if "parent_orthogroup_id" not in meta.columns:
        meta["parent_orthogroup_id"] = meta["feature_id"]
    meta["parent_orthogroup_id"] = meta["parent_orthogroup_id"].fillna(
        meta["feature_id"]
    )
    return meta


def bundle_from_count_dataframe(
    df: pd.DataFrame,
    species_list: list[str],
    *,
    metadata: pd.DataFrame | None = None,
) -> FeatureMatrixBundle:
    """Align a count dataframe to species and attach normalized metadata."""

    feature_ids, counts = align_count_matrix_dataframe(df, species_list)
    count_df = pd.DataFrame(counts, columns=species_list)
    count_df.insert(0, "feature_id", [str(x) for x in feature_ids])
    meta = _normalise_feature_metadata(feature_ids, metadata)
    return FeatureMatrixBundle(
        counts=count_df, metadata=meta, species_list=species_list
    )


def write_feature_bundle(
    bundle: FeatureMatrixBundle,
    output_dir: str | Path,
    *,
    prefix: str = "features",
    source: dict | None = None,
) -> dict[str, str]:
    """Write normalized feature matrix, metadata, and manifest files."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = out_dir / f"{prefix}_matrix.tsv"
    metadata_path = out_dir / f"{prefix}_metadata.tsv"
    manifest_path = out_dir / f"{prefix}_manifest.json"
    bundle.counts.to_csv(matrix_path, sep="\t", index=False)
    bundle.metadata.to_csv(metadata_path, sep="\t", index=False)
    manifest = {
        "feature_matrix": str(matrix_path),
        "feature_metadata": str(metadata_path),
        "species": list(bundle.species_list),
        "n_features": int(bundle.counts.shape[0]),
        "source": source or {},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {
        "feature_matrix": str(matrix_path),
        "feature_metadata": str(metadata_path),
        "feature_manifest": str(manifest_path),
    }


def load_feature_bundle(
    matrix_path: str | Path,
    species_list: list[str],
    *,
    metadata_path: str | Path | None = None,
    sep: str | None = "\t",
) -> tuple[list[str], np.ndarray, dict[str, dict]]:
    """Load a normalized feature matrix aligned to the prep species order."""

    df = pd.read_csv(matrix_path, sep=sep, engine="python")
    feature_ids, counts = align_count_matrix_dataframe(df, species_list)
    if not np.isfinite(counts).all():
        raise ValueError("feature matrix contains NaN or infinite values")
    if np.any(counts < 0):
        raise ValueError("feature matrix contains negative values")
    meta_df = None
    if metadata_path:
        meta_df = pd.read_csv(metadata_path, sep="\t", engine="python")
    meta = _normalise_feature_metadata(feature_ids, meta_df)
    return feature_ids, counts, meta.set_index("feature_id").to_dict("index")


def count_feature_matrix_rows(matrix_path: str | Path) -> int:
    """Count feature rows in a matrix file without materializing the table."""

    with open(matrix_path, "r", encoding="utf-8") as fh:
        try:
            next(fh)
        except StopIteration:
            return 0
        return sum(1 for _line in fh)


def feature_chunk_bounds(
    n_features: int, chunk_index: int, n_chunks: int
) -> tuple[int, int]:
    """Return contiguous chunk bounds matching ``slice_family_chunk`` semantics."""

    n_features = int(n_features)
    n_chunks = int(n_chunks)
    chunk_index = int(chunk_index)
    if n_chunks <= 1:
        return 0, n_features
    chunk_size = (n_features + n_chunks - 1) // n_chunks
    start = chunk_index * chunk_size
    end = min(start + chunk_size, n_features)
    return start, end


def _metadata_subset_by_id(
    metadata_path: str | Path | None,
    feature_ids: Iterable[str],
    *,
    chunksize: int,
    default_feature_type: str = "orthogroup",
) -> dict[str, dict]:
    ids = [str(x) for x in feature_ids]
    if not ids:
        return {}
    if metadata_path is None:
        meta = _normalise_feature_metadata(ids, None)
        meta["feature_type"] = meta["feature_type"].fillna(default_feature_type)
        return meta.set_index("feature_id").to_dict("index")

    wanted = set(ids)
    chunksize = max(1, int(chunksize))
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        metadata_path, sep="\t", engine="python", chunksize=chunksize
    ):
        if "feature_id" not in chunk.columns:
            first = chunk.columns[0]
            chunk = chunk.rename(columns={first: "feature_id"})
        mask = chunk["feature_id"].astype(str).isin(wanted)
        if mask.any():
            pieces.append(chunk.loc[mask].copy())
    meta_df = pd.concat(pieces, ignore_index=True) if pieces else None
    meta = _normalise_feature_metadata(ids, meta_df)
    meta["feature_type"] = meta["feature_type"].fillna(default_feature_type)
    return meta.set_index("feature_id").to_dict("index")


def load_feature_metadata_subset(
    metadata_path: str | Path | None,
    feature_ids: Iterable[str],
    *,
    chunksize: int = 20000,
    default_feature_type: str = "orthogroup",
) -> dict[str, dict]:
    """Load normalized metadata for a requested feature-id subset."""

    return _metadata_subset_by_id(
        metadata_path,
        feature_ids,
        chunksize=chunksize,
        default_feature_type=default_feature_type,
    )


def iter_feature_matrix_rows(
    matrix_path: str | Path,
    species_list: list[str],
    *,
    metadata_path: str | Path | None = None,
    sep: str | None = "\t",
    chunksize: int = 20000,
    row_start: int = 0,
    row_end: int | None = None,
    feature_ids: Iterable[str] | None = None,
) -> Iterator[FeatureMatrixRow]:
    """Yield species-aligned feature rows without loading the whole matrix.

    Missing species columns are zero-filled identically to eager loading.
    Metadata is normalized for the selected rows only.
    """

    chunksize = max(1, int(chunksize))
    row_start = max(0, int(row_start))
    wanted_ids = None if feature_ids is None else {str(x) for x in feature_ids}
    chunk_start = 0
    for chunk in pd.read_csv(
        matrix_path, sep=sep, engine="python", chunksize=chunksize
    ):
        chunk_len = int(len(chunk))
        chunk_stop = chunk_start + chunk_len
        if row_end is not None and chunk_start >= int(row_end):
            break
        if chunk_stop <= row_start:
            chunk_start = chunk_stop
            continue

        local_start = max(0, row_start - chunk_start)
        local_end = (
            chunk_len if row_end is None else min(chunk_len, int(row_end) - chunk_start)
        )
        sub = chunk.iloc[local_start:local_end].copy()
        if sub.empty:
            chunk_start = chunk_stop
            continue
        first_col = sub.columns[0]
        sub_ids = sub[first_col].astype(str)
        if wanted_ids is not None:
            sub = sub.loc[sub_ids.isin(wanted_ids)].copy()
            if sub.empty:
                chunk_start = chunk_stop
                continue

        feature_id_list, counts = align_count_matrix_dataframe(sub, species_list)
        if not np.isfinite(counts).all():
            raise ValueError("feature matrix contains NaN or infinite values")
        if np.any(counts < 0):
            raise ValueError("feature matrix contains negative values")
        metadata = _metadata_subset_by_id(
            metadata_path, feature_id_list, chunksize=chunksize
        )
        for absolute_index, feature_id, row in zip(
            sub.index.to_numpy(dtype=int), feature_id_list, counts
        ):
            yield FeatureMatrixRow(
                feature_id=str(feature_id),
                counts=np.asarray(row, float),
                metadata=metadata.get(str(feature_id), {}),
                row_index=chunk_start + int(absolute_index - chunk.index[0]),
            )
        chunk_start = chunk_stop


def mode_specs_for_feature(
    counts_row: np.ndarray, feature_type: str
) -> list[tuple[str, np.ndarray, str]]:
    """Return solver modes for one feature row."""

    presence, counts = matrix_to_predictors(counts_row)
    feature_type = str(feature_type)
    if feature_type in DUPLICATION_FEATURE_TYPES:
        return [
            ("duplication_presence", presence, "bernoulli"),
            ("duplication_count", counts, "poisson"),
        ]
    if feature_type in XENOLOG_FEATURE_TYPES:
        return [
            ("xenolog_presence", presence, "bernoulli"),
            ("xenolog_count", counts, "poisson"),
        ]
    if feature_type in META_FAMILY_PRESENCE_TYPES:
        return [("meta_family_presence", presence, "bernoulli")]
    if feature_type in META_FAMILY_COUNT_TYPES:
        return [(feature_type, counts, "poisson")]
    return [
        ("presence_absence", presence, "bernoulli"),
        ("copy_number", counts, "poisson"),
    ]


def mode_family(mode_name: str) -> str:
    """Return the solver response family for a test mode."""

    mode = str(mode_name)
    if mode.endswith("_presence") or mode == "presence_absence":
        return "bernoulli"
    if (
        mode.endswith("_count")
        or mode == "copy_number"
        or mode in META_FAMILY_COUNT_TYPES
    ):
        return "poisson"
    raise ValueError(f"Unsupported test mode: {mode_name}")


def mode_response_from_counts(mode_name: str, counts_row: np.ndarray) -> np.ndarray:
    """Build the response vector for ``mode_name`` from a count row."""

    presence, counts = matrix_to_predictors(counts_row)
    mode = str(mode_name)
    if mode.endswith("_presence") or mode == "presence_absence":
        return np.asarray(presence, float)
    if (
        mode.endswith("_count")
        or mode == "copy_number"
        or mode in META_FAMILY_COUNT_TYPES
    ):
        return np.asarray(counts, float)
    raise ValueError(f"Unsupported test mode: {mode_name}")


def is_presence_mode(mode_name: str) -> bool:
    mode = str(mode_name)
    return mode == "presence_absence" or mode.endswith("_presence")
