"""Streaming and cached matrix access for genome-by-feature scans."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from orthoglmm.feature_matrix import (
    _normalise_feature_metadata,
    feature_chunk_bounds,
)
from orthoglmm.pipeline_io import align_count_matrix_dataframe


@dataclass(frozen=True)
class MatrixRow:
    """One species-aligned matrix row."""

    row_id: str
    counts: np.ndarray
    metadata: dict
    row_index: int


def count_text_matrix_rows(matrix_path: str | Path) -> int:
    """Count data rows in a delimited matrix without materializing it."""

    with open(matrix_path, "r", encoding="utf-8") as fh:
        try:
            next(fh)
        except StopIteration:
            return 0
        return sum(1 for _line in fh)


def _metadata_subset_by_id(
    metadata_path: str | Path | None,
    row_ids: Iterable[str],
    *,
    chunksize: int,
    default_feature_type: str = "orthogroup",
) -> dict[str, dict]:
    ids = [str(x) for x in row_ids]
    if not ids:
        return {}
    if metadata_path is None:
        meta = _normalise_feature_metadata(ids, None)
        meta["feature_type"] = meta["feature_type"].fillna(default_feature_type)
        return meta.set_index("feature_id").to_dict("index")

    wanted = set(ids)
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        metadata_path, sep="\t", engine="python", chunksize=max(1, int(chunksize))
    ):
        if "feature_id" not in chunk.columns:
            chunk = chunk.rename(columns={chunk.columns[0]: "feature_id"})
        mask = chunk["feature_id"].astype(str).isin(wanted)
        if mask.any():
            pieces.append(chunk.loc[mask].copy())
    meta_df = pd.concat(pieces, ignore_index=True) if pieces else None
    meta = _normalise_feature_metadata(ids, meta_df)
    meta["feature_type"] = meta["feature_type"].fillna(default_feature_type)
    return meta.set_index("feature_id").to_dict("index")


def iter_text_matrix_rows(
    matrix_path: str | Path,
    species_list: list[str],
    *,
    metadata_path: str | Path | None = None,
    sep: str | None = "\t",
    chunksize: int = 20000,
    row_start: int = 0,
    row_end: int | None = None,
    row_ids: Iterable[str] | None = None,
    default_feature_type: str = "orthogroup",
) -> Iterator[MatrixRow]:
    """Yield species-aligned rows from a TSV/CSV matrix."""

    chunksize = max(1, int(chunksize))
    row_start = max(0, int(row_start))
    wanted_ids = None if row_ids is None else {str(x) for x in row_ids}
    chunk_start = 0
    for chunk in pd.read_csv(
        matrix_path, sep=sep, engine="python", chunksize=chunksize
    ):
        chunk_stop = chunk_start + int(len(chunk))
        if row_end is not None and chunk_start >= int(row_end):
            break
        if chunk_stop <= row_start:
            chunk_start = chunk_stop
            continue

        sub = _slice_matrix_chunk(
            chunk, chunk_start=chunk_start, row_start=row_start, row_end=row_end
        )
        if sub.empty:
            chunk_start = chunk_stop
            continue
        sub = _filter_chunk_row_ids(sub, wanted_ids)
        if sub.empty:
            chunk_start = chunk_stop
            continue

        ids, counts = align_count_matrix_dataframe(sub, species_list)
        _validate_count_values(counts)
        metadata = _metadata_subset_by_id(
            metadata_path,
            ids,
            chunksize=chunksize,
            default_feature_type=default_feature_type,
        )
        for absolute_index, row_id, row in zip(
            sub.index.to_numpy(dtype=int), ids, counts
        ):
            yield MatrixRow(
                row_id=str(row_id),
                counts=np.asarray(row, float),
                metadata=metadata.get(str(row_id), {}),
                row_index=chunk_start + int(absolute_index - chunk.index[0]),
            )
        chunk_start = chunk_stop


def _slice_matrix_chunk(
    chunk: pd.DataFrame,
    *,
    chunk_start: int,
    row_start: int,
    row_end: int | None,
) -> pd.DataFrame:
    chunk_len = int(len(chunk))
    local_start = max(0, int(row_start) - int(chunk_start))
    local_end = (
        chunk_len
        if row_end is None
        else min(chunk_len, int(row_end) - int(chunk_start))
    )
    return chunk.iloc[local_start:local_end].copy()


def _filter_chunk_row_ids(
    chunk: pd.DataFrame, wanted_ids: set[str] | None
) -> pd.DataFrame:
    if wanted_ids is None:
        return chunk
    id_col = chunk.columns[0]
    return chunk.loc[chunk[id_col].astype(str).isin(wanted_ids)].copy()


def _validate_count_values(counts: np.ndarray) -> None:
    if not np.isfinite(counts).all():
        raise ValueError("matrix contains NaN or infinite values")
    if np.any(counts < 0):
        raise ValueError("matrix contains negative values")


class MatrixStore:
    """Matrix row reader for text matrices and Parquet caches."""

    def __init__(
        self,
        *,
        matrix_path: str | Path | None = None,
        cache_path: str | Path | None = None,
        species_list: list[str],
        metadata_path: str | Path | None = None,
        sep: str | None = "\t",
        chunksize: int = 20000,
        default_feature_type: str = "orthogroup",
    ) -> None:
        if matrix_path is None and cache_path is None:
            raise ValueError("MatrixStore requires matrix_path or cache_path")
        self.matrix_path = Path(matrix_path) if matrix_path is not None else None
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.species_list = [str(x) for x in species_list]
        self.metadata_path = Path(metadata_path) if metadata_path is not None else None
        self.sep = sep
        self.chunksize = max(1, int(chunksize))
        self.default_feature_type = str(default_feature_type)
        self._manifest: dict | None = None
        self._row_index: pd.DataFrame | None = None
        self._part_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._part_cache_size = 4
        if self.cache_path is not None:
            self._manifest = json.loads((self.cache_path / "manifest.json").read_text())

    @property
    def n_rows(self) -> int:
        if self._manifest is not None:
            return int(self._manifest["n_rows"])
        assert self.matrix_path is not None
        return count_text_matrix_rows(self.matrix_path)

    def iter_rows(
        self,
        *,
        row_start: int = 0,
        row_end: int | None = None,
        row_ids: Iterable[str] | None = None,
    ) -> Iterator[MatrixRow]:
        if self.cache_path is not None:
            yield from self._iter_cache_rows(
                row_start=row_start, row_end=row_end, row_ids=row_ids
            )
            return
        assert self.matrix_path is not None
        yield from iter_text_matrix_rows(
            self.matrix_path,
            self.species_list,
            metadata_path=self.metadata_path,
            sep=self.sep,
            chunksize=self.chunksize,
            row_start=row_start,
            row_end=row_end,
            row_ids=row_ids,
            default_feature_type=self.default_feature_type,
        )

    def get_row(self, row_id: str) -> MatrixRow | None:
        """Return one row by id, or ``None`` if it is absent."""

        rows = self.get_rows([row_id])
        return rows.get(str(row_id))

    def get_rows(self, row_ids: Iterable[str]) -> dict[str, MatrixRow]:
        """Return selected rows keyed by row id without materializing the matrix."""

        wanted = [str(row_id) for row_id in row_ids]
        if not wanted:
            return {}
        if self.cache_path is None:
            return {row.row_id: row for row in self.iter_rows(row_ids=wanted)}
        index = self._load_cache_index()
        if index is None:
            return {row.row_id: row for row in self.iter_rows(row_ids=wanted)}
        wanted_set = set(wanted)
        sub = index.loc[index["feature_id"].astype(str).isin(wanted_set)]
        out: dict[str, MatrixRow] = {}
        for part_name, part_rows in sub.groupby("part", sort=False):
            part = self._load_cache_part(str(part_name))
            for rec in part_rows.itertuples(index=False):
                row = part.iloc[int(rec.part_row)]
                matrix_row = self._matrix_row_from_cache_record(row)
                out[matrix_row.row_id] = matrix_row
        return out

    def chunk_bounds(self, chunk_index: int, n_chunks: int) -> tuple[int, int]:
        return feature_chunk_bounds(self.n_rows, chunk_index, n_chunks)

    def _load_cache_index(self) -> pd.DataFrame | None:
        if self._row_index is not None:
            return self._row_index
        assert self.cache_path is not None
        path = self.cache_path / "index.parquet"
        if not path.exists():
            return None
        self._row_index = pd.read_parquet(path)
        return self._row_index

    def _load_cache_part(self, part_name: str) -> pd.DataFrame:
        assert self.cache_path is not None
        if part_name in self._part_cache:
            part = self._part_cache.pop(part_name)
            self._part_cache[part_name] = part
            return part
        part = pd.read_parquet(self.cache_path / "parts" / part_name)
        self._part_cache[part_name] = part
        while len(self._part_cache) > self._part_cache_size:
            self._part_cache.popitem(last=False)
        return part

    def _cache_counts_from_record(self, rec: pd.Series | dict) -> np.ndarray:
        if (
            self._manifest is not None
            and self._manifest.get("layout") == "sparse_parquet"
        ):
            return self._sparse_cache_counts_from_record(rec)
        manifest_species = list(self._manifest.get("species", []))  # type: ignore[union-attr]
        manifest_species_set = set(manifest_species)
        values = []
        for species in self.species_list:
            if species in rec:
                values.append(float(rec[species]))
            elif species in manifest_species_set:
                values.append(float(rec[species]))
            else:
                values.append(0.0)
        return np.asarray(values, dtype=float)

    def _matrix_row_from_cache_record(self, rec: pd.Series | dict) -> MatrixRow:
        metadata_cols = list(self._manifest.get("metadata_columns", []))  # type: ignore[union-attr]
        meta = {col: rec[col] for col in metadata_cols if col in rec}
        meta.setdefault("feature_id", str(rec["feature_id"]))
        meta.setdefault("feature_type", self.default_feature_type)
        meta.setdefault("parent_orthogroup_id", str(rec["feature_id"]))
        return MatrixRow(
            row_id=str(rec["feature_id"]),
            counts=self._cache_counts_from_record(rec),
            metadata=meta,
            row_index=int(rec["row_index"]),
        )

    def _sparse_cache_counts_from_record(self, rec: pd.Series | dict) -> np.ndarray:
        manifest_species = [str(x) for x in self._manifest.get("species", [])]  # type: ignore[union-attr]
        source = np.zeros(len(manifest_species), dtype=float)
        idxs = rec.get("species_indices", [])
        vals = rec.get("values", [])
        if idxs is None:
            idxs = []
        if vals is None:
            vals = []
        for idx, value in zip(idxs, vals):
            source[int(idx)] = float(value)
        source_by_species = dict(zip(manifest_species, source))
        return np.asarray(
            [
                float(source_by_species.get(species, 0.0))
                for species in self.species_list
            ],
            dtype=float,
        )

    def _iter_cache_rows(
        self,
        *,
        row_start: int = 0,
        row_end: int | None = None,
        row_ids: Iterable[str] | None = None,
    ) -> Iterator[MatrixRow]:
        assert self.cache_path is not None
        wanted_ids = None if row_ids is None else {str(x) for x in row_ids}
        parts = sorted((self.cache_path / "parts").glob("part-*.parquet"))
        for part in parts:
            df = pd.read_parquet(part)
            if row_end is not None:
                df = df.loc[df["row_index"] < int(row_end)]
            df = df.loc[df["row_index"] >= int(row_start)]
            if wanted_ids is not None:
                df = df.loc[df["feature_id"].astype(str).isin(wanted_ids)]
            if df.empty:
                continue
            for rec in df.to_dict("records"):
                yield self._matrix_row_from_cache_record(rec)


def _prepare_cache_dir(cache_path: str | Path) -> tuple[Path, Path]:
    cache = Path(cache_path)
    parts_dir = cache / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for old in parts_dir.glob("part-*.parquet"):
        old.unlink()
    index_path = cache / "index.parquet"
    if index_path.exists():
        index_path.unlink()
    return cache, parts_dir


def _sparse_cache_frame(
    ids: list[str], counts: np.ndarray, row_indices: np.ndarray
) -> pd.DataFrame:
    sparse_rows: list[dict[str, object]] = []
    for row_index, row_id, row_counts in zip(row_indices, ids, counts):
        nz = np.flatnonzero(row_counts)
        sparse_rows.append(
            {
                "row_index": int(row_index),
                "feature_id": str(row_id),
                "species_indices": [int(i) for i in nz],
                "values": [float(row_counts[i]) for i in nz],
            }
        )
    return pd.DataFrame(sparse_rows)


def _dense_cache_frame(
    ids: list[str], counts: np.ndarray, row_indices: np.ndarray, species_list: list[str]
) -> pd.DataFrame:
    out = pd.DataFrame(counts, columns=species_list)
    out.insert(0, "feature_id", [str(x) for x in ids])
    out.insert(0, "row_index", row_indices)
    return out


def _cache_frame_for_layout(
    *,
    ids: list[str],
    counts: np.ndarray,
    row_indices: np.ndarray,
    species_list: list[str],
    layout: str,
) -> pd.DataFrame:
    if layout == "sparse":
        return _sparse_cache_frame(ids, counts, row_indices)
    return _dense_cache_frame(ids, counts, row_indices, species_list)


def _attach_metadata_columns(
    out: pd.DataFrame,
    ids: list[str],
    metadata: dict[str, dict],
    metadata_columns: list[str],
) -> None:
    meta_df = pd.DataFrame([metadata.get(str(row_id), {}) for row_id in ids])
    if meta_df.empty:
        return
    seen_metadata_columns = set(metadata_columns)
    for col in meta_df.columns:
        if col == "feature_id":
            continue
        out[col] = meta_df[col].to_numpy()
        if col not in seen_metadata_columns:
            metadata_columns.append(str(col))
            seen_metadata_columns.add(str(col))


def _index_rows_for_part(
    ids: list[str], *, part_name: str, chunk_start: int
) -> list[dict[str, object]]:
    return [
        {
            "feature_id": str(row_id),
            "part": part_name,
            "part_row": int(part_row),
            "row_index": int(chunk_start + part_row),
        }
        for part_row, row_id in enumerate(ids)
    ]


def _matrix_cache_manifest(
    *,
    matrix_path: str | Path,
    metadata_path: str | Path | None,
    species_list: list[str],
    n_rows: int,
    part_index: int,
    metadata_columns: list[str],
    default_feature_type: str,
    matrix_kind: str,
    layout: str,
) -> dict:
    return {
        "format": "orthoglmm.matrix_cache.v1",
        "matrix_kind": str(matrix_kind),
        "source_matrix": str(matrix_path),
        "source_metadata": str(metadata_path) if metadata_path else None,
        "species": [str(x) for x in species_list],
        "n_rows": int(n_rows),
        "parts": int(part_index),
        "metadata_columns": metadata_columns,
        "default_feature_type": str(default_feature_type),
        "layout": f"{layout}_parquet",
    }


def build_matrix_cache(
    matrix_path: str | Path,
    cache_path: str | Path,
    species_list: list[str],
    *,
    metadata_path: str | Path | None = None,
    sep: str | None = "\t",
    chunksize: int = 20000,
    default_feature_type: str = "orthogroup",
    matrix_kind: str = "feature",
    layout: str = "dense",
) -> dict:
    """Build a Parquet row cache from a text count/feature matrix."""

    layout = str(layout).lower()
    if layout not in {"dense", "sparse"}:
        raise ValueError("matrix cache layout must be 'dense' or 'sparse'")
    cache, parts_dir = _prepare_cache_dir(cache_path)
    index_path = cache / "index.parquet"

    n_rows = 0
    metadata_columns: list[str] = []
    index_rows: list[dict[str, object]] = []
    part_index = 0
    chunk_start = 0
    for chunk in pd.read_csv(
        matrix_path, sep=sep, engine="python", chunksize=max(1, int(chunksize))
    ):
        ids, counts = align_count_matrix_dataframe(chunk, species_list)
        _validate_count_values(counts)
        metadata = _metadata_subset_by_id(
            metadata_path,
            ids,
            chunksize=chunksize,
            default_feature_type=default_feature_type,
        )
        row_indices = np.arange(chunk_start, chunk_start + len(ids))
        out = _cache_frame_for_layout(
            ids=ids,
            counts=counts,
            row_indices=row_indices,
            species_list=species_list,
            layout=layout,
        )
        _attach_metadata_columns(out, ids, metadata, metadata_columns)
        part_name = f"part-{part_index:05d}.parquet"
        out.to_parquet(parts_dir / part_name, index=False)
        index_rows.extend(
            _index_rows_for_part(ids, part_name=part_name, chunk_start=chunk_start)
        )
        part_index += 1
        n_rows += len(ids)
        chunk_start += len(ids)

    pd.DataFrame(
        index_rows, columns=["feature_id", "part", "part_row", "row_index"]
    ).to_parquet(index_path, index=False)

    manifest = _matrix_cache_manifest(
        matrix_path=matrix_path,
        metadata_path=metadata_path,
        species_list=species_list,
        n_rows=n_rows,
        part_index=part_index,
        metadata_columns=metadata_columns,
        default_feature_type=default_feature_type,
        matrix_kind=matrix_kind,
        layout=layout,
    )
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
