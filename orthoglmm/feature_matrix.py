"""Normalized feature matrices for OG, HOG, duplication, and xenolog scans."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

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
