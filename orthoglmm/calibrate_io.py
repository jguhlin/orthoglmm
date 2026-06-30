"""File, shard, and chunk helpers for calibration workflows."""

from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pandas as pd


SOLVER_NULL_COLUMNS = [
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


def expand_paths(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in _candidate_paths_for_pattern(pattern):
            _append_existing_unique_file(out, seen, path)
    return sorted(out)


def _candidate_paths_for_pattern(pattern: str) -> list[Path]:
    matches = [Path(p) for p in glob.glob(pattern)]
    return matches or [Path(pattern)]


def _append_existing_unique_file(out: list[Path], seen: set[Path], path: Path) -> None:
    if not path.exists() or not path.is_file():
        return
    key = path.resolve()
    if key in seen:
        return
    seen.add(key)
    out.append(path)


def validate_solver_null_chunk(chunk_index: int, n_chunks: int) -> None:
    if chunk_index < 0 or chunk_index >= n_chunks:
        raise ValueError(
            "--solver-null-chunk-index must be in [0, --solver-null-n-chunks)"
        )


def _parse_solver_null_chunk_index(part: str) -> int:
    try:
        value = int(part)
    except ValueError as exc:
        raise ValueError(f"Invalid --solver-null-chunk-indices item: {part!r}") from exc
    if value < 0:
        raise ValueError(f"Invalid --solver-null-chunk-indices item: {part!r}")
    return value


def _parse_solver_null_chunk_range(part: str) -> range:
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
    return range(start, end + 1)


def _solver_null_chunk_values(part: str) -> range | list[int]:
    if not part:
        raise ValueError("--solver-null-chunk-indices contains an empty item")
    if "-" in part:
        return _parse_solver_null_chunk_range(part)
    return [_parse_solver_null_chunk_index(part)]


def parse_solver_null_chunk_indices(spec: str) -> list[int]:
    """Parse comma/range chunk specs like ``0,1,5-9``."""

    if spec is None or str(spec).strip() == "":
        raise ValueError("--solver-null-chunk-indices must not be empty")
    indices: list[int] = []
    seen: set[int] = set()
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        for value in _solver_null_chunk_values(part):
            if value not in seen:
                seen.add(value)
                indices.append(int(value))
    return indices


def resolve_solver_null_chunk_indices(args) -> list[int]:
    n_chunks = max(1, int(args.solver_null_n_chunks))
    spec = getattr(args, "solver_null_chunk_indices", None)
    indices = (
        parse_solver_null_chunk_indices(spec)
        if spec is not None
        else [int(args.solver_null_chunk_index)]
    )
    for idx in indices:
        validate_solver_null_chunk(idx, n_chunks)
    return indices


def solver_null_chunk_task_count(
    total_task_count: int, n_chunks: int, chunk_index: int
) -> int:
    validate_solver_null_chunk(chunk_index, n_chunks)
    if chunk_index >= total_task_count:
        return 0
    return ((total_task_count - 1 - chunk_index) // n_chunks) + 1


def task_belongs_to_solver_null_chunk(
    task_index: int, n_chunks: int, chunk_index: int
) -> bool:
    validate_solver_null_chunk(chunk_index, n_chunks)
    return int(task_index) % int(n_chunks) == int(chunk_index)


def solver_null_output_path(args, chunk_index: int) -> Path:
    output_dir = getattr(args, "solver_null_output_dir", None)
    if output_dir:
        return Path(output_dir) / f"chunk{int(chunk_index)}.parquet"
    return Path(
        args.solver_null_output or f"{args.out_prefix}_null_chunk{chunk_index}.parquet"
    )


def write_solver_null_rows(
    rows: list[dict], output: Path, *, atomic: bool = False
) -> pd.DataFrame:
    output.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows, columns=SOLVER_NULL_COLUMNS)
    tmp_path, write_path = _solver_null_write_paths(output, atomic=atomic)
    try:
        _write_solver_null_dataframe(out_df, output, write_path)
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


def _solver_null_write_paths(output: Path, *, atomic: bool) -> tuple[Path | None, Path]:
    if not atomic:
        return None, output
    suffix = output.suffix or ".parquet"
    fd, raw_tmp = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=f"{suffix}.tmp", dir=str(output.parent)
    )
    os.close(fd)
    tmp_path = Path(raw_tmp)
    return tmp_path, tmp_path


def _write_solver_null_dataframe(
    out_df: pd.DataFrame, output: Path, write_path: Path
) -> None:
    if output.suffix.lower() == ".csv":
        out_df.to_csv(write_path, index=False)
        return
    out_df.to_parquet(write_path, index=False)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, object]) -> Path:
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


def _solver_null_metadata_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".json")


def write_solver_null_fit_metadata(
    output: Path, metadata: dict[str, object], *, atomic: bool = False
) -> Path:
    meta_path = _solver_null_metadata_path(output)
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


def read_solver_null_fit_metadata(output: Path) -> dict[str, object] | None:
    meta_path = _solver_null_metadata_path(output)
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid solver-null metadata JSON: {meta_path}") from exc


def read_solver_null_shard(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _string_set(values: str | set[str] | list[str]) -> set[str]:
    if isinstance(values, str):
        return {str(values)}
    return {str(x) for x in values}


def _unique_string_values(series: pd.Series) -> set[str]:
    return {str(x) for x in series.dropna().unique()}


def validate_solver_null_shard(
    shard: pd.DataFrame,
    path: Path,
    expected_hash: str | set[str] | list[str],
    expected_compatibility_hash: str | set[str] | list[str] | None = None,
) -> None:
    required = {"settings_hash", "mode", "bin_id", "z"}
    missing = sorted(required.difference(shard.columns))
    if missing:
        raise ValueError(f"Null shard lacks required columns {missing}: {path}")
    expected_hashes = _string_set(expected_hash)
    hashes = _unique_string_values(shard["settings_hash"])
    if hashes and hashes.issubset(expected_hashes):
        return
    if expected_compatibility_hash is not None and "compatibility_hash" in shard:
        expected_compat = _string_set(expected_compatibility_hash)
        compat_hashes = _unique_string_values(shard["compatibility_hash"])
        if compat_hashes and compat_hashes.issubset(expected_compat):
            return
    raise ValueError(
        f"Null shard settings hash mismatch for {path}: {hashes} not in {expected_hashes}"
    )


def _validate_solver_null_fit_metadata(
    *,
    metadata: dict[str, object],
    output: Path,
    state: dict,
    n_chunks: int,
    chunk_index: int,
) -> str:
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
    return expected_hash


def _validate_solver_null_output_hash(
    output: Path, metadata: dict[str, object]
) -> None:
    expected_output_hash = metadata.get("output_hash_sha256")
    if not expected_output_hash:
        return
    observed_output_hash = file_sha256(output)
    if str(expected_output_hash) != observed_output_hash:
        raise ValueError(f"Existing solver-null chunk output hash mismatch: {output}")


def validate_completed_solver_null_chunk(
    *,
    output: Path,
    state: dict,
    n_chunks: int,
    chunk_index: int,
) -> bool:
    """Return True only when a completed shard is valid for resume."""

    if not output.exists():
        return False
    metadata = read_solver_null_fit_metadata(output)
    if metadata is None:
        return False
    expected_hash = _validate_solver_null_fit_metadata(
        metadata=metadata,
        output=output,
        state=state,
        n_chunks=n_chunks,
        chunk_index=chunk_index,
    )
    shard = read_solver_null_shard(output)
    validate_solver_null_shard(shard, output, expected_hash)
    _validate_solver_null_output_hash(output, metadata)
    return True
